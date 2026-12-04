# Roblox Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Berthold-tech/roblox-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Berthold-tech/roblox-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 USDC, sponsor Janzen Madsen).

## What it does

`main.ts` (Node 22, standard library only) reads one snapshot of Roblox game
records from `/input/<id>.in` and writes a ranked shortlist of at most 10 game
ids to `/output/<id>.out` — the games under 25,000 total visits it expects to
pass 100,000 visits within the 30 days after the snapshot, likeliest first.

## How it picks

The snapshots are simulated, so the signal is in the shape of each game's
14-day history, not its level:

- **Sustained growth, not spikes.** True breakouts grow smoothly day over day;
  the traps are one-day spikes that fade within days and high-level games that
  are flat or declining. The ranker uses median-based growth ratios and a
  log-linear trend with a consistency weight, so a single spike day cannot
  carry a game.
- **New launches ramp.** Games a few days old with only a few nonzero days are
  scored on the slope across their nonzero days.
- **Staying power.** Favorites share and average session length nudge the
  score, as the rules say they show staying power, noisily.
- **Old games never break out.** No game older than 60 days broke out in the
  practice data, so games older than 60 days are left out entirely.
- **Know when to say nothing.** When no candidate clears the bar, the program
  writes an empty list — the only answer that scores on a week where nothing
  breaks out.

The scoring weights were fitted on the kit's 12 public practice snapshots
(68 breakouts among 2,325 eligible games) and validated by leave-one-snapshot-out
cross-validation with the official checker.

## Run it

```sh
node main.ts
```

It reads the single `.in` file in `$MAKEFUN_INPUT_DIR` (default `/input`) and
writes `<id>.out` into `$MAKEFUN_OUTPUT_DIR` (default `/output`). Deterministic:
two runs on the same input write identical bytes. Runs in well under the
2-second per-case cap.
