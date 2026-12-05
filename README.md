# Undervisited Radar

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". The program reads one JSON snapshot of game records from
`/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`: at
most 10 game ids under 25,000 visits, likeliest first to pass 100,000
visits within 30 days, or an empty list when no game looks like a breakout.

`main.py` (Python 3.13, standard library only) scores each eligible game
with a logistic regression fitted on the kit's 12 public practice
snapshots. Features: spike-robust recent level, Theil-Sen growth slopes,
growth margin against the rate needed to reach 100,000 in 30 days, 30-day
projections, favorites share, session length, single-day-spike penalty,
launch age, and platform drift from established games. Picks clear a
probability threshold that rises in a week drifting down hard, so a week
where nothing breaks out gets an empty list. Deterministic, no network.

Rebuilt under sealed recording, 2026-12-05.
