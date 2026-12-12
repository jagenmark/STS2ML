# Which combat roots justify search?

Compare paired games on the same seeds. Separate reaching the selected encounter, running a search, changing a decision and winning the run. The old v16265 sample is small and the two encounter types have different reach rates. Net wins per 100 roots is a screening statistic. For promotion use equal wall-clock budgets and fresh seeds. Set the frozen EMA and runtime paths before using the examples.

## First selected encounter at v16265

| First selected fight | Seed pairs | Reached | Searched | Changed move | Wins without / with search | Gained / lost | Roots | Net wins per 100 roots |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Act 1, elite | 62 | 50 | 50 | 30 | 6 / 9 | 4 / 1 | 199 | +1.51 |
| Act 3, first boss | 112 | 50 | 49 | 41 | 11 / 12 | 2 / 1 | 193 | +0.52 |

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
py -3.14 -B experiments/silent_online/public_ppo/pimc_search_yield.py artifacts/pimc-fight-probe-v16265
py -3.14 -B -m pytest experiments/silent_online/public_ppo/test_pimc_search_yield.py -q
```

```powershell
$p = "experiments/silent_online/public_ppo"
$env:PUBLIC_COMMIT_SMITH = "1"
Remove-Item -LiteralPath Env:PUBLIC_COMMIT_SMITH_FROM -ErrorAction SilentlyContinue
py -3.14 -B "$p/pimc_fight_probe.py" $out $ema --targets elite --pairs 4 --seeds 5 `
    --lanes 2 --lane-processes 2 --share-unchanged
py -3.14 -B "$p/pimc_search_yield.py" $out
```

For the full original lab notes, use `git show 27c805f1e846:experiments/silent_online/public_ppo/pimc_search_yield.md`.
