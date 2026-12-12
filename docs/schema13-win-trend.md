# Investigating the decline in fresh wins

The first study ended at v20569 and excluded seed replay and practice. Adjacent windows overlap across window sizes. The independent next 256 generations through v20825 fell a further 0.72 percentage points (32-generation blocks, 95% interval −1.10 to −0.32). The decline was already present before v20787. Distinguish reaching a room from surviving long enough to act.

The v19903 EMA produced the same outcomes, floors and decision counts in all 192 games on fast14 and fast17. One probability sum differed. Keep the same binding Smith rule. Use two raw checkpoint pairs on disjoint seed ranges to separate training noise from policy quality.

The two EMA policies differed in their first choice on 80 of 774 offers. Replacing only the newer player's card-reward choices changed skips from 1,024/2,576 to 788/2,575. Six losses became wins and five wins became losses. The net gain was 0.52 points (paired 95% interval −2.60 to +4.17). This is insufficient to attribute the decline to drafting. Historical commands below show the first 128-seed block. Alternate model order across eight blocks per pair.

## Window sensitivity

| Generations per period | Earlier | Later | Change (pp) | 95% interval, blocks of 32 |
|---:|---:|---:|---:|---:|
| 256 | 9.10 % | 7.37 % | −1.74 | −2.85 to −0.60 |
| 512 | 9.38 % | 8.21 % | −1.17 | −2.15 to −0.09 |
| 1 024 | 9.47 % | 8.78 % | −0.69 | −1.29 to −0.09 |

## Fresh runs only

| Updates | Fresh wins / runs | Rate | Floors per fresh run | Decisions per fresh run | Reward per update |
|---|---:|---:|---:|---:|---:|
| v20058–20313 | 1 000 / 10 985 | 9.10 % | 35.13 | 530.6 | 83.61 |
| v20314–20569 | 859 / 11 663 | 7.37 % | 34.02 | 501.0 | 80.06 |
| v20570–20825 | 777 / 11 695 | 6.64 % | 33.36 | 496.1 | 77.30 |

## Starting map

| Map | v20058–20313 | v20314–20569 |
|---|---:|---:|
| Overgrowth | 514 / 5 423 | 441 / 5 844 |
| Underdocks | 486 / 5 562 | 418 / 5 819 |

## Stage contributions

| Stage | Previous 256 | Latest 256 | Win contribution (pp) |
|---|---:|---:|---:|
| Clear Act 1 | 8 468 / 10 985 | 8 813 / 11 663 | −0.16 |
| Clear Act 2 | 5 687 / 8 468 | 5 645 / 8 813 | −0.39 |
| Reach first Act 3 boss | 4 568 / 5 687 | 4 295 / 5 645 | −0.44 |
| Reach second boss | 2 861 / 4 568 | 2 574 / 4 295 | −0.36 |
| Win from there | 1 000 / 2 861 | 859 / 2 574 | −0.38 |

## Frozen checkpoints

| Earlier weights | Later weights | TIME1129_EVAL indices |
|---|---|---|
| v20096 | v20352 | 91000–92023 |
| v20224 | v20480 | 92024–93047 |

## Matched card offers

| Matched offers | Menus | EMA v19903 skips | EMA v20630 skips |
|---|---:|---:|---:|
| Act 1 | 261 | 23.0 % | 32.9 % |
| Act 2 | 261 | 36.5 % | 42.4 % |
| Act 3 | 252 | 38.7 % | 47.6 % |
| Total | 774 | 32.7 % | 40.9 % |

## Sampled EMA intervention on 192 seeds

| Player | Act 1 clear | Act 2 clear | Reach boss 1 | Reach boss 2 | Wins |
|---|---:|---:|---:|---:|---:|
| EMA v19903 | 145 | 88 | 74 | 51 | 23 |
| EMA v20630 | 140 | 86 | 62 | 38 | 15 |
| EMA v20630 with card choices by v19903 | 140 | 89 | 58 | 36 | 16 |

## Evidence and related work

- [decision-win-trend-v20570.json](evidence/decision-win-trend-v20570.json)
- [decision-win-trend-v20826.json](evidence/decision-win-trend-v20826.json)
- [ppo_learner.py](../experiments/silent_online/public_ppo/ppo_learner.py)
- [frozen_win_audit.py](../experiments/silent_online/public_ppo/frozen_win_audit.py)
- [draft_shift.py](../experiments/silent_online/public_ppo/draft_shift.py)
- [draft_trial.py](../experiments/silent_online/public_ppo/draft_trial.py)
- [decision-draft-shift-v20630.json](evidence/decision-draft-shift-v20630.json)
- [decision-matched-ema-v20630.json](evidence/decision-matched-ema-v20630.json)
- [win_trend.py](../experiments/silent_online/public_ppo/win_trend.py)
- [decision_panel.py](../experiments/silent_online/public_ppo/decision_panel.py)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots/run-trend-v205xx'
$env:OPENBLAS_NUM_THREADS = '1'
py -3.14 -B "$p/win_trend.py" "$lab/recheck-v20570.json" --stop 20570 --dashboard "$lab/screen.json"
py -3.14 -B "$p/win_trend.py" "$lab/recheck-v20826.json" --start 19926 --stop 20826 --widths 256
py -3.14 -B -m pytest "$p/test_win_trend.py" -q
```

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots/run-trend-v205xx'
$src = 'artifacts/schema13-pilots/matched-v20570-src'
$rt = 'artifacts/public-ppo-schema13-v114-fast17'
$dll = 'artifacts/public-ppo-schema13-fp32/schema13_tokens7.dll'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_COMMIT_SMITH = '1'
$env:PUBLIC_ACTOR_LANES = '2'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path $rt).Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path $dll).Path
$env:PYTHONPATH = (Resolve-Path $src).Path
$env:DOTNET_TieredCompilation = '0'
foreach ($name in 'draft_shift.py','draft_trial.py') {
    if (-not (Test-Path "$lab/$name")) {
        Copy-Item -LiteralPath "$p/$name" -Destination "$lab/$name"
    }
}
py -3.14 -B "$lab/draft_shift.py" "$lab/recheck-draft.json" "$lab/checkpoints"
py -3.14 -B "$lab/draft_trial.py" "$lab/draft-20630" "$lab/checkpoints/v20630.npz" "$lab/checkpoints/v19903.npz" --runtime $rt --dll $dll
```

```powershell
py -3.14 -B "$src/decision_panel.py" "$lab/motor-v19903" "$lab/checkpoints/v19903.npz" --runtime $rt --dll $dll --weights ema --first 0 --seeds 192 --block 8 --modes sample
py -3.14 -B "$src/decision_panel.py" "$lab/pair-20096-91000" "$lab/checkpoints/v20096.npz" --runtime $rt --dll $dll --weights raw --first 91000 --seeds 128 --block 16 --modes sample
py -3.14 -B "$p/frozen_win_audit.py" "$lab/recheck-matched.json" "$lab"
```

For the full original lab notes, use `git show 27c805f1e846:docs/schema13-win-trend.md`.
