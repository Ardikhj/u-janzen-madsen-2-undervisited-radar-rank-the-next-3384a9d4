# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Ardikhj/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Ardikhj/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A deterministic, stdlib-only Python forecaster built for make.fun's
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
bounty ($500 USDC, top 15 paid).

The program reads one snapshot of Roblox game records and writes a ranked
shortlist (at most 10 game ids) of the games under 25,000 total visits most
likely to pass 100,000 visits within the 30 days after the snapshot.

## How it works

`main.py` scores every eligible game with a logistic regression over 26
features, fitted on the kit's 12 public practice snapshots:

- **Trend**: log-linear slope of daily visits over the full 14 days, the
  first week, the second week, and the last 3 days, plus the curvature
  between the two halves — steady growers beat one-day spikes.
- **Spike shape**: the biggest single day against the recent 3-day mean,
  the fit residuals, and the coefficient of variation — a spike that fades
  within days is penalised.
- **Staying power**: the favorites/visits ratio and the average session
  length, the two signals the simulation ties to growth duration.
- **Level vs need**: the recent daily rate against the daily rate the game
  still needs to reach 100,000 visits in 30 days, and the growth of the
  recent level over the first week.

Two week-level decisions sit on top of the ranking:

- **Dead-week gate**: the median trend of the established games (25,000+
  visits) measures the platform drift. In weeks where nothing breaks out
  that drift is deeply negative; the program then answers with an empty
  list, the only answer that scores on such a week.
- **Shortlist length**: the number of picks maximises the expected
  NDCG-style score for the week's estimated breakout count (viral weeks
  take 10 picks, quiet weeks only a few), because every extra wrong pick
  dilutes the score.

## Run

```sh
python3 main.py <snapshot.in> <answer.out>
```

With no arguments it reads the single `*.in` file from `/input` and writes
the answer to `/output/<id>.out`, as the grader mounts it. It runs in
~0.1 s per snapshot, far inside the 2 s cap, with no network and no
randomness: two runs write identical bytes.

## Local check

On the kit's 13 public examples the entry scores 7.98 in total and passes
11 of 13 at the dev bar (the brief's example at a perfect 1.00, all three
no-breakout weeks at 1.00 with an empty list, and 7 of the 9 breakout weeks
at or above 0.4). Leave-one-snapshot-out validation of the same model gives
6.93 over the 12 practice snapshots with 10 passed — the hidden weeks will
differ, so treat these as provisional, never as the final result.

## License

MIT — see [LICENSE](LICENSE).
