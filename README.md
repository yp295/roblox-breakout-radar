[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yp295/roblox-breakout-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yp295/roblox-breakout-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Roblox Breakout Radar

Rank the Roblox games under 25,000 total visits most likely to pass 100,000
visits within the next 30 days. One snapshot in, one ranked shortlist out.

## Run

```sh
python3 main.py /input/<id>.in /output/<id>.out
```

With no arguments it reads the single `*.in` file under `/input` and writes
`/output/<id>.out`. Python 3.13, standard library only, deterministic
(byte-identical across runs), ~0.2 s per snapshot on 1 CPU.

## How it works

The program reads one snapshot (240–340 games, each with total visits,
favorites, average session length, days since release and 14 daily visit
counts) and writes `{"ranked": [...]}` — at most 10 eligible game ids
(under 25,000 visits), most likely first, or an empty list.

1. **Week classification from platform drift.** The median log-slope of the
   established games (≥25,000 visits) reveals the kind of week: viral
   (drift above +0.015), normal, quiet, or no-breakout (drift below −0.018).
   The list length follows it: 10 / 6 / 4 / empty. An empty list is the only
   answer that scores on a no-breakout week (any pick scores 0 there), and
   a short list is what survives a quiet week, where extra wrong picks dilute
   the score.
2. **Duration projection.** Each game grows at its robust (Theil–Sen)
   log-slope for D days, where D — its staying power — grows with its
   favorites share and session length, then flattens. A spike (last day far
   above the recent median) is penalised: spikes fade, trends persist.
   Brand-new games are discounted hard: most launches fizzle.
3. **Logistic P(breakout).** A logistic model on current level, early slope,
   favorites share, session length and youth, fitted on the 12 public
   practice snapshots.
4. **Ensemble.** The final ranking averages the rank percentiles of (2)
   and (3).

## Validation (12 public practice snapshots + brief example)

| case | score | | case | score |
| ---- | ----- | | ---- | ----- |
| ex1  | 1.00  | | p07  | 0.35  |
| p01  | 0.20  | | p08  | 0.70  |
| p02  | 0.49  | | p09  | 0.58  |
| p03  | 0.64  | | p10  | 1.00  |
| p04  | 0.42  | | p11  | 1.00  |
| p05  | 0.49  | | p12  | 1.00  |
| p06  | 0.51  | | **total** | **7.39 / 12** |

Leave-one-case-out (re-tuning and re-fitting on 11 cases, testing the held
one) gives 7.17 / 12, and walk-forward (train on p01–p06, test p07–p12)
holds up — the model is not overfit to the practice set. The top pick is a
breakout in 7 of 9 breakout weeks.

Honest limits: about a quarter of breakouts are "late risers" — flat at the
snapshot and only starting to rise inside the 30 days after it — which
nothing in the snapshot shows; and one-day-old games are lottery tickets.
Those are the misses this model accepts.

## Files

- `main.py` — the entry, self-contained (model weights embedded).
- `README.md` — this file.
- `LICENSE` — MIT.
- `.makefun/owner.json` — payout wallet claim.
