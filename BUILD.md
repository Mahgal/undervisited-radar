# Build notes: Undervisited Radar

Competition: `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500, deadline 2026-12-06T20:00:00Z). Entrypoint `main.py` (Python 3.13,
standard library only) reads `/input/<id>.in` and writes
`/output/<id>.out` as `{"ranked":[...]}` (at most 10 ids, empty allowed).

## Model

Logistic regression fitted offline on the kit's 12 public practice
snapshots (2,325 eligible games, 68 breakouts), L2 lambda=2, standardized
features; coefficients are baked into `main.py`. Leave-one-snapshot-out
estimate: about 74/100 hidden points (quiet/normal/viral weighted 6/3/6
tests at bars 0.2/0.4/0.6, plus 2 empty-week tests). Picks are games with
breakout probability at least 0.12, likeliest first, at most 10; when the
platform drift is below -0.016 (a week where nothing breaks out) the
threshold rises to 0.4, which emptied all three practice empty weeks.

## Fields used

Only snapshot fields: `visits` (eligibility under 25,000 and the gap to
100,000), `daily_visits` (spike-robust level from the trimmed mean of the
last 5 active days, Theil-Sen growth slopes, 30-day projections, growth
margin against the constant rate needed to reach 100,000, single-day
spike ratio, up-day share), `favorites`/`visits` and `avg_session_min`
(staying power, also sets the growth duration in one projection),
`days_since_release` (active window, launch flag, old-and-flat flag).
Platform drift is the median log-slope of established games
(visits at least 25,000): viral weeks read about +0.025, normal 0.000,
quiet -0.010, empty -0.023 in the practice set. `name`, `creator`, `id`
ordering and `snapshot_date` carry no signal and are unused (id only
breaks ties). No network, no randomness.

## Determinism evidence

Two full local runs over the 13 public examples (one case mounted at a
time, as the grader runs) produced byte-identical outputs; sha256 of
run 1 (run 2 identical): ex1 `0c2c9395...`, p01 `50c2a5cc...`,
p02 `154f2272...`, p03 `9d4deee8...`, p04 `63d9ff8e...`,
p05 `b9fc45a9...`, p06 `5326a6b9...`, p07 `10ac2948...`,
p08 `e020736a...`, p09 `b005ba7a...`, p10-p12 `743772b1...` (empty list).
Slowest case 0.41 s including interpreter start (cap 2 s).

Official checker (`examples/reference/checker/pack/main.ts`) scores:
ex1 1.0000 pass; p01 0.2140, p02 0.2816 (below the 0.4 dev bar);
p03 0.7654, p04 0.6448, p05 0.4852, p06 0.4944, p07 0.6582, p08 0.8701,
p09 0.6749, p10-p12 1.0000 (empty list) — 11 of 13 dev cases pass.

## Kit check

`node cli/makefun.mjs check --kit . --repo <repo>`: 5 passed, 0 failed,
16 skipped (transcript gate is site-side for this competition; no
transcript upload), 5 checked at submission (repo public/owner/created
after open/commit pushed/duplicate snapshot). Repository
https://github.com/Mahgal/undervisited-radar created
2026-12-05T01:24:50Z, after the 2026-12-04T02:38:26Z opening; MIT
license; `.makefun/owner.json` carries the entry wallet.

## Bundle handoff

Submission and bundling are the parent agent's step (not done here). This
competition takes no transcript upload: the site builds transcripts from
sealed `makefun record` recordings, so the parent should follow the
kit's record/submit flow with a current kit (the kit copy used here
reported level 120 against the site's 121). Submit before
2026-12-06T20:00:00Z; at most 5 submissions a day, last one counts.

Rebuilt under sealed recording, 2026-12-05.
