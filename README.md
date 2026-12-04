# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/qaz19qpl/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/qaz19qpl/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for make.fun's **Undervisited Radar: Rank the Next Roblox Breakout** bounty ($500 in USDC). It reads one snapshot of Roblox game records from `/input/<id>.in` and writes a ranked shortlist of the under-25,000-visit games most likely to pass 100,000 visits within the next 30 days to `/output/<id>.out`.

## How it works

`main.py` (pure Python 3.13 standard library, deterministic, no network, no randomness) scores every eligible game with a logistic regression fitted on the 12 public practice snapshots (3 quiet, 3 normal, 3 viral, 3 no-breakout weeks):

- **Robust growth fit.** Each game's 14 daily visit counts are fit with a log-linear trend, dropping spike days iteratively (a day more than 2.5× its fitted value — a one-day burst that fades — is removed, so a spike inflates neither the game's level nor its slope). The fitted level at the snapshot day and the fitted daily growth slope (shrunk toward 0 for short histories, capped at +20%/day) are the main signals, with the favorites share, average session length, total visits, days since release and history length alongside.
- **Week type from the data.** The median daily-growth slope of the established games (≥25,000 visits) separates the four kinds of week: no-breakout weeks sit near −0.023, quiet near −0.008, normal near 0.000, viral near +0.027. The output policy follows it: a no-breakout-like week outputs an empty list; a quiet week keeps the list short (3 picks, strict threshold); a normal week takes the top 4; a viral week takes the top 10 and fills spare slots with first-day games, which cost nothing there because the score denominator is already maxed out by the many breakouts.

## Local results (practice snapshots, pass bar 0.4)

| case | week | score | | case | week | score |
| --- | --- | --- | --- | --- | --- | --- |
| p01 | quiet | 0.235 | | p07 | viral | 0.783 |
| p02 | normal | 0.613 | | p08 | viral | 0.936 |
| p03 | quiet | 0.765 | | p09 | viral | 0.770 |
| p04 | normal | 0.509 | | p10 | none | 1.000 |
| p05 | normal | 0.637 | | p11 | none | 1.000 |
| p06 | normal | 0.448 | | p12 | none | 1.000 |

11 of 12 practice snapshots pass the 0.4 bar (p01 misses: one of its two breakouts is a new game whose daily visits were *falling* at the snapshot — nothing in the data predicts it). Leave-one-week-out refitting gives the same 11/12, so the model is not tuned to a single week. The brief's example (`ex1`) scores 1.0.

## Run it

```sh
mkdir -p /tmp/in /tmp/out
cp <snapshot>.in /tmp/in/
# the program reads /input/<id>.in and writes /output/<id>.out;
# mount or copy your snapshot dirs to /input and /output, then:
python3 main.py
```

<sub>Entered on [make.fun](https://make.fun/?ref=mq95vk6b&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards. Referral code: `mq95vk6b`.</sub>
