# Undervisited Radar

A spike-resistant momentum forecaster for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty. It reads one snapshot of Roblox game records from `/input/<id>.in` and writes a ranked shortlist of at most 10 game ids to `/output/<id>.out`: the games under 25,000 total visits most likely to pass 100,000 visits within the next 30 days.

![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg?ref=gr3weejb)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bintangputra777/undervisited-radar/rank.svg?ref=gr3weejb)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bintangputra777/undervisited-radar/reward.svg?ref=gr3weejb)

Bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?ref=gr3weejb

## How it works

Each eligible game is scored by a logistic model over features built from its 14 daily visit counts, favorites, session length, and age:

- **Damped momentum projection** — a log-linear fit of the daily series, shrunk by fit quality (R²) and history length, projected 30 days forward with a decaying growth rate; the log margin between the projected total and 100,000 is the core signal.
- **Spike resistance** — a recent surge (last-7-days slope far above the full-window slope), a dominant single day, or a falling final day all cut the score hard: in the practice snapshots, surge games never broke out.
- **Staying power** — favorites-per-visit and average session length, the snapshot's noisy readings of how long growth persists, including their interaction and a separate term for flat games that may rise late.
- **Launch handling** — games only a few days old are judged on launch volume and staying power, not on a two-point slope.
- **Week context** — the platform-wide drift of established games shifts every game's odds, so viral weeks rank more games and dead weeks rank none.

The shortlist length is chosen to maximize the expected contest score under a Poisson estimate of how many breakouts the week holds: strong weeks fill the list, quiet weeks stay short, and a week with no credible candidate gets an empty list. Ties break deterministically by game id, and the program is a pure function of its input, so repeated runs write identical bytes.

## Run

Node.js 22 runs `main.ts` directly. It reads every `/input/*.in` file present and writes the matching `/output/*.out`. No network, no dependencies.
