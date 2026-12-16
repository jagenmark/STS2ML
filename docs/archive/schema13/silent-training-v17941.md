# Training exposure and Silent performance

Count each published generation once. Through v17941 Schema 13 contributed 246,669,312 decisions. Of these 228,630,549 were fresh, 15,324,701 came from replayed seeds and 2,714,062 came from isolated encounters. From v17719 to v17941 the encounter share was 63,755 of 5,455,872 decisions (1.17%). The probability at episode start does not equal decision share.

For the later RL-01 baseline, average encounter_decision_fraction across equal-size updates v20275–20786 (1.165%). In AlphaDefect’s public Silent log, subtract cumulative run_steps from total_steps after deduplicating versions to estimate 48.88% practice. Window boundaries can move observations. Their v0.111.0 greedy raw policy and our v0.114.0 sampled EMA are different evaluation protocols. This is a training exposure comparison, not a strength ranking.

## Repeated 192-seed panels

| Sampled EMA | Schema decisions (M) | Including prior schemas (M) | Act 1 clear | Act 2 clear | Act 3 boss 1 clear | Wins |
|---|---:|---:|---:|---:|---:|---:|
| S11 v167700 | 515.2 | 515.2 | 163 | 81 | 15 | 1 |
| S12 v9119 | 28.0 | 543.4 | 160 | 89 | 15 | 2 |
| S13 v13674 | 168.0 | 712.1 | 148 | 96 | 42 | 12 |
| S13 v16265 | 205.5 | 749.6 | 152 | 110 | 48 | 18 |
| S13 v16916 | 221.5 | 765.6 | 146 | 93 | 45 | 16 |
| S13 v17304 | 231.0 | 775.1 | 156 | 100 | 53 | 22 |

## AlphaDefect windows around training milestones

| AlphaDefect Silent | Estimated full-run decisions | Training wins | Routine evaluation | Test runs |
|---|---:|---:|---:|---:|
| 250 million | 128.7 M | 0.58 % | 2.34 % | 4 992 |
| 400 million | 205.6 M | 7.86 % | 13.91 % | 4 608 |
| 450 million | 231.2 M | 10.76 % | 18.56 % | 4 224 |
| 775 million | 397.2 M | 38.62 % | 51.35 % | 4 224 |
| 1 300 million | 664.7 M | 53.46 % | 65.42 % | 3 840 |

## Evidence and related work

- [silent-training-v17941.json](../../evidence/silent-training-v17941.json)
- [github.com / data](https://github.com/hmty-CHEN/AlphaDefect-Public/tree/main/data)
- [arxiv.org / 2611.31076#page=9](https://arxiv.org/pdf/2611.31076#page=9)
- [github.com / AlphaDefect-Public#results](https://github.com/hmty-CHEN/AlphaDefect-Public#results)
- [github.com / train.py#L1298-L1310](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/main/game-v0.111.0/python/sts2rl/train.py#L1298-L1310)
- [silent_training_audit.py](../../../scripts/archive/schema13/silent_training_audit.py)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
py -3.14 -B scripts/silent_training_audit.py --download --out artifacts/silent-training-v17941.json
```

For the full original lab notes, use `git show 27c805f1e846:docs/silent-training-v17941.md`.
