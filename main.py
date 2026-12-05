# Undervisited Radar: rank the games under 25,000 visits most likely to pass
# 100,000 visits within 30 days of the snapshot (make.fun program/v1).
#
# For each case the program reads /input/<id>.in (one JSON snapshot) and
# writes /output/<id>.out holding {"ranked": [...]} with at most 10 game
# ids, likeliest first, or an empty list when no game looks like a breakout.
#
# Model: a logistic regression fitted offline on the kit's 12 public
# practice snapshots (2,325 eligible games, 68 breakouts). Features are
# snapshot-only: a spike-robust recent level, Theil-Sen growth slopes, the
# margin between observed growth and the constant growth a game needs to
# reach 100,000 in 30 days, 30-day projections under two growth durations,
# favorites share and session length (staying power), a single-day-spike
# penalty, launch age, and the platform drift read from established games
# (the week kind). Picks are the games whose breakout probability clears a
# threshold; in a week drifting down hard the threshold rises, so a week
# where nothing breaks out answers with an empty list.
#
# The run is deterministic: no clock, no randomness, no network; ties break
# by game id. Python 3.13 standard library only.

import json
import math
import os
import statistics
import sys

# Fitted coefficients (standardized logistic regression, L2 lambda=2):
# feature -> (weight, mean, sd). Bias first.
BIAS = -6.398470304694184
COEF = {
    "margin": (0.6170169478762925, -0.16719448070431572, 0.11096829514797062),
    "logpr": (0.6638631444480753, -3.2884468282984702, 1.837625182377003),
    "logpr2": (0.5631316231880437, -3.280772428797566, 1.8540793200939938),
    "logL": (0.5169793529540446, 4.616164109971697, 1.5588487503335293),
    "fav": (0.30352843042064054, 0.052467210006016916, 0.029846974926636672),
    "logsess": (0.4528933007644421, 2.557691832527364, 0.557380543369241),
    "spiker": (-1.1362931627778976, 0.4567585343482459, 0.6570027147126909),
    "up": (0.1865254419631669, 0.46686514441353133, 0.18132223579582005),
    "new": (0.13194121562335576, 0.14365591397849461, 0.35074049147124814),
    "drift": (0.8434945781678823, -0.0010972887236727867, 0.01805000415406716),
    "logv": (-0.07134117956588254, 8.059431624644303, 1.3163214084674832),
    "g": (0.5878883888467801, 0.011752595492691668, 0.06881221082276144),
    "gr": (-0.4937719263401604, 0.02006130550504194, 0.155725694999193),
    "decl": (0.019875394437336314, 0.45445557770372524, 3.3206768633437855),
    "oldflat": (0.12226017608601333, 0.20043010752688173, 0.40032221962270165),
    "favnew": (0.1546051959106124, 0.07530336388102465, 0.21821008098649095),
    "actf": (0.31385076702034714, 0.8522580645161282, 0.2876971381497669),
}
ORDER = ["margin", "logpr", "logpr2", "logL", "fav", "logsess", "spiker",
         "up", "new", "drift", "logv", "g", "gr", "decl", "oldflat",
         "favnew", "actf"]

TAU = 0.12          # probability a pick must clear
DRIFT_GATE = -0.016  # platform drift of a week where nothing breaks out
GATE_TAU = 0.4       # pick threshold in such a week


def ols_slope(a):
    """Least-squares slope of log(daily + 5); 0 for fewer than 3 points."""
    if len(a) < 3:
        return 0.0
    ys = [math.log(x + 5) for x in a]
    mx = (len(a) - 1) / 2
    my = statistics.fmean(ys)
    den = sum((i - mx) ** 2 for i in range(len(a)))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def ts_slope(a):
    """Theil-Sen slope of log(daily + 5): median pairwise slope, spike-robust."""
    if len(a) < 3:
        return 0.0
    ys = [math.log(x + 5) for x in a]
    slopes = [(ys[j] - ys[i]) / (j - i)
              for i in range(len(a)) for j in range(i + 1, len(a))]
    return statistics.median(slopes)


def r_needed(level, need):
    """Constant daily growth r with sum_{t=1..30} level*(1+r)^t == need."""
    if level <= 0:
        return 2.0
    lo, hi = (-0.5, 0.0) if level * 30 >= need else (0.0, 2.0)
    for _ in range(50):
        mid = (lo + hi) / 2
        total = level * sum((1 + mid) ** t for t in range(1, 31))
        if total < need:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def proj30(level, g, days_growing):
    """Visits over 30 days: grow at g for days_growing days, then flat."""
    total = 0.0
    lvl = level
    for t in range(1, 31):
        if t <= days_growing:
            lvl *= math.exp(g)
        total += lvl
    return total


def num(value, fallback=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def features(game, drift):
    daily = game.get("daily_visits") or []
    daily = [max(0.0, num(x)) for x in daily]
    visits = num(game.get("visits"))
    age = int(num(game.get("days_since_release"), len(daily)))
    n = len(daily)
    act = max(1, min(age, n)) if n else 0
    a = daily[n - act:] if act else [0.0]
    fav = num(game.get("favorites")) / visits if visits > 0 else 0.0
    sess = num(game.get("avg_session_min"))
    need = 100000 - visits

    last5 = a[-5:]
    if len(last5) >= 4:
        level = statistics.fmean(sorted(last5)[:-1])  # drop the spike day
    else:
        level = statistics.fmean(last5)
    level = max(level, 1.0)

    w = min(1.0, act / 10.0)
    g_slope = (0.5 * ts_slope(a) + 0.5 * ts_slope(a[-7:])) * w + 0.03 * (1 - w)
    g = max(-0.08, min(0.35, g_slope))

    if len(a) >= 8:
        gr = math.log((statistics.fmean(a[-4:]) + 5) /
                      (statistics.fmean(a[-8:-4]) + 5)) / 4.0
    elif len(a) >= 4:
        h = len(a) // 2
        gr = math.log((statistics.fmean(a[h:]) + 5) /
                      (statistics.fmean(a[:h]) + 5)) / max(1, len(a) - h)
    else:
        gr = g

    margin = g - r_needed(level, need)
    logpr = math.log((proj30(level, g, 12) + 1) / (need + 1))
    stay = (fav - 0.05) * 6 + (math.log(sess + 1) - 2.55)
    days_growing = max(4, min(24, 12 + 8 * stay))
    logpr2 = math.log((proj30(level, g, days_growing) + 1) / (need + 1))

    med7 = statistics.median(a[-7:])
    spiker = math.log((max(a[-7:]) + 5) / (med7 + 5))
    if len(a) > 1:
        up = sum(1 for i in range(1, len(a)) if a[i] > a[i - 1]) / (len(a) - 1)
    else:
        up = 0.5
    new = 1.0 if age <= 5 else 0.0
    decl = (a[-1] - a[-3]) / (a[-3] + 5) if len(a) >= 3 else 0.0
    oldflat = 1.0 if (age > 45 and abs(g) < 0.02) else 0.0

    return {
        "margin": margin, "logpr": logpr, "logpr2": logpr2,
        "logL": math.log(level), "fav": fav, "logsess": math.log(sess + 1),
        "spiker": spiker, "up": up, "new": new, "drift": drift,
        "logv": math.log(max(visits, 1.0)), "g": g, "gr": gr,
        "decl": decl, "oldflat": oldflat, "favnew": fav * new * 10,
        "actf": min(act, 14) / 14.0,
    }


def breakout_probability(feat):
    z = BIAS
    for name in ORDER:
        weight, mean, sd = COEF[name]
        z += weight * (feat[name] - mean) / sd
    z = max(-30.0, min(30.0, z))
    return 1 / (1 + math.exp(-z))


def ranked_picks(snapshot):
    games = snapshot.get("games") or []
    established = [ols_slope([max(0.0, num(x)) for x in (g.get("daily_visits") or [])])
                   for g in games if num(g.get("visits")) >= 25000]
    drift = statistics.median(established) if established else 0.0

    scored = []
    for game in games:
        if num(game.get("visits")) >= 25000:
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        scored.append((breakout_probability(features(game, drift)), gid))
    scored.sort(key=lambda item: (-item[0], item[1]))

    tau = GATE_TAU if drift < DRIFT_GATE else TAU
    return [gid for prob, gid in scored if prob >= tau][:10]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(name for name in os.listdir(in_dir) if name.endswith(".in"))
    except OSError:
        names = []
    if not names:
        sys.stderr.write(f"undervisited radar: no .in case in {in_dir}\n")
        return 2
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), "rb") as fh:
            snapshot = json.loads(fh.read().decode("utf-8-sig"))
        answer = json.dumps({"ranked": ranked_picks(snapshot)},
                            separators=(",", ":")) + "\n"
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(answer)
        os.chmod(out_path, 0o644)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Rebuilt under sealed recording for the strict-transcripts submission (2026-12-05, all author files).
