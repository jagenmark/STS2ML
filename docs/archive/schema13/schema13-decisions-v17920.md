# Sampling, greedy play and menu loops at v17920

Use the same 192 seeds (60000–60191), EMA, fast5 and tokens2 without search. Consume one random draw per decision even for greedy choices. Caps at 3,000 count as losses. Full greedy gained 22 wins and lost 11 relative to sampling. The paired test gave p = 0.080. Treat these comparisons as exploratory.

The second experiment committed both selected upgrades and paid card removals. This differs from the later Smith-only production rule.

## Two-by-two decision panel

| Combat | Macro | Act 1 clear | Act 2 clear | Reached boss 1 in Act 3 | Reached boss 2 | Wins | Caps |
|---|---|---:|---:|---:|---:|---:|---:|
| Sampling | Sampling | 144 | 101 | 90 | 60 | 18 | 0 |
| Greedy | Sampling | 165 | 122 | 101 | 67 | 24 | 1 |
| Sampling | Greedy | 159 | 113 | 89 | 58 | 18 | 13 |
| Greedy | Greedy | 162 | 119 | 95 | 66 | 29 | 13 |

## Greedy with committed services

| Greedy v17920 | Wins | Campfire caps | Shop caps | Decisions per run |
|---|---:|---:|---:|---:|
| Original menus | 29 | 8 | 5 | 729.9 |
| Finish chosen service | 32 | 0 | 0 | 569.2 |

## Evidence and related work

- [decision-panel-v17920.json](../../evidence/decision-panel-v17920.json)
- [decision-menu-v17920.json](../../evidence/decision-menu-v17920.json)
- [test_direct_smith.py](../../../experiments/silent_online/public_ppo/test_direct_smith.py)
- [test_shop_removal.py](../../../experiments/silent_online/public_ppo/test_shop_removal.py)
- [direct_smith.md](../../../experiments/silent_online/public_ppo/direct_smith.md)
- [decision_panel.py](../../../experiments/silent_online/public_ppo/decision_panel.py)
- [decision_report.py](../../../experiments/silent_online/public_ppo/decision_report.py)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$p = 'experiments/silent_online/public_ppo'
$base = 'artifacts/schema13-pilots/recheck-17920'
$ck = 'artifacts/public-ppo-schema13-v114-main/train/v17920.npz'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_COMMIT_SMITH = '0'
$env:PUBLIC_COMMIT_REMOVAL = '0'
py -3.14 -B "$p/decision_panel.py" "$base/standard" $ck
py -3.14 -B "$p/decision_report.py" "$base/standard"
$env:PUBLIC_COMMIT_SMITH = '1'
$env:PUBLIC_COMMIT_REMOVAL = '1'
py -3.14 -B "$p/decision_panel.py" "$base/menu" $ck --modes greedy
py -3.14 -B "$p/decision_report.py" "$base/menu" --compare "$base/standard"
Remove-Item Env:PUBLIC_COMMIT_SMITH, Env:PUBLIC_COMMIT_REMOVAL
```

For the full original lab notes, use `git show 27c805f1e846:docs/schema13-decisions-v17920.md`.
