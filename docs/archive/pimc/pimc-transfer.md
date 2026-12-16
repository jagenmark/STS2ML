# Does advice survive a policy change?

Three selected cases illustrate different causes of stale advice. A later policy still opened with Footwork but often drank the potion later. Against Scroll of Biting, different openings converged on the same board. Against Vantom both settings could recommend a harmful move. Follow the fight to completion, compare the current student's preferred move and separate timing from total resource consumption. These are case studies, not a population estimate.

## Survival on paired worlds

| Enemies | EMA | First choice | Old advice | First survived / 128 | Advice survived / 128 | HP difference |
|---|---:|---|---|---:|---:|---:|
| Two Chompers | [v19456](../../evidence/pimc-repeat-power-v19456.json) | Footwork | Power Potion | 87 | 106 | +2.87 |
| Two Chompers | [v19771](../../evidence/pimc-repeat-power-v19771.json) | Footwork | Power Potion | 104 | 107 | +0.37 |
| Four Scrolls of Biting | [v18816](../../evidence/pimc-repeat-scroll-v18816.json) | Assassinate | Snakebite | 96 | 128 | +15.51 |
| Four Scrolls of Biting | [v19771](../../evidence/pimc-repeat-scroll-v19771.json) | Assassinate | Snakebite | 110 | 125 | +9.03 |
| Vantom | [v19328](../../evidence/pimc-repeat-vantom-v19328.json) | Strike | End turn | 128 | 119 | −7.02 |
| Vantom | [v19771](../../evidence/pimc-repeat-vantom-v19771.json) | Strike | End turn | 128 | 116 | −7.09 |

## Repeated recommendations

| Root | Model | 4 × 2 | 6 × 1 |
|---|---:|---|---|
| Chomper | v19456 | Power Potion 29 | Power Potion 25 |
| Chomper | v19771 | Power Potion 3 | Power Potion 2 |
| Scroll of Biting | v18816 | None | Defend 21 |
| Scroll of Biting | v19771 | Assassinate on target 2 once | Survivor 23 |
| Vantom | v19328 | End turn 13 | End turn 14 |
| Vantom | v19771 | End turn 6 | End turn 6 |

## Different opening orders

| Opening | Continuation until end turn | Survived / 128 | Total HP |
|---|---|---:|---:|
| Snakebite@3 | Assassinate@3 → Survivor → discard → Accelerant | 125 | 3 079 |
| Survivor | Discard → Assassinate@3 → Snakebite@3 → Accelerant | 125 | 3 071 |
| Assassinate@3 | Backflip → Accelerant → Survivor → discard → Defend | 110 | 1 923 |

## Evidence and related work

- [pimc-candidates.md](pimc-candidates.md)
- [pimc-sequence-scroll-v19771.json](../../evidence/pimc-sequence-scroll-v19771.json)
- [expert_horizon.py](../../../experiments/silent_online/public_ppo/expert_horizon.py)
- [check_expert_sequence.py](../../../experiments/silent_online/public_ppo/check_expert_sequence.py)
- [pimc-confirmation.md](pimc-confirmation.md)
- [pimc-parity-fast15-v19584.json](../../evidence/pimc-parity-fast15-v19584.json)
- [pimc-parity-fast16-v19584.json](../../evidence/pimc-parity-fast16-v19584.json)
- [expert_service.py](../../../experiments/silent_online/public_ppo/expert_service.py)
- [expert_search.py](../../../experiments/silent_online/public_ppo/expert_search.py)
- [pimc-smith-scroll-v19771.json](../../evidence/pimc-smith-scroll-v19771.json)
- [pimc-smith-sequence-v19771.json](../../evidence/pimc-smith-sequence-v19771.json)
- [pimc-draws-power-v19456.json](../../evidence/pimc-draws-power-v19456.json)
- [pimc-draws-power-v19771.json](../../evidence/pimc-draws-power-v19771.json)
- [pimc-draws-scroll-v18816.json](../../evidence/pimc-draws-scroll-v18816.json)
- [pimc-draws-scroll-v19771.json](../../evidence/pimc-draws-scroll-v19771.json)
- [pimc-draws-vantom-v19328.json](../../evidence/pimc-draws-vantom-v19328.json)
- [pimc-draws-vantom-v19771.json](../../evidence/pimc-draws-vantom-v19771.json)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$lab = 'artifacts/schema13-pilots'
$p = "$lab/check-teacher-fast15-recheck-src"
$env:PYTHONPATH = $p
$src = "$lab/confirm-depth"
$prev = "$lab/variants-v19328"
$new = "$lab/recheck-teacher"
$rt15 = 'artifacts/pimc-restore-fast15-cards'
$follow = "$lab/check-teacher-fast15/v19771.npz"
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:DOTNET_TieredCompilation = '0'
$env:PUBLIC_COMMIT_SMITH = '0'
foreach ($model in 'original', 'v19771') {
  $extra = @('--runtime', $rt15, '--min-gib', '6.4', '--worlds', '128', '--repeat-search', '32')
  if ($model -eq 'v19771') { $extra += @('--continuation', $follow) }
  py -3.14 -B "$p/expert_horizon.py" "$new/power-$model" "$src/trial-19456" "$src/inputs-19456" "$src/v19456.npz" --index 9 @extra
  py -3.14 -B "$p/expert_horizon.py" "$new/scroll-$model" "$lab/feedback-v18816/search" "$lab/feedback-v18816/inputs" "$lab/feedback-v18560/checkpoints/v18816.npz" --index 3 --arm wide @extra
  py -3.14 -B "$p/expert_horizon.py" "$new/vantom-$model" "$prev/new" "$prev/inputs" "$prev/v19328.npz" --index 69 @extra
}
py -3.14 -B "$p/check_expert_sequence.py" "$new/sequence" "$new/scroll-v19771" "$lab/feedback-v18816/search" "$lab/feedback-v18816/inputs" "$follow" --runtime $rt15 --actions 9 4 3 --min-gib 6.4
```

```powershell
$reference = "$src/trial-19584"
foreach ($id in 15,16) {
  $p = "$lab/check-teacher-fast$id-src"
  $env:PYTHONPATH = $p
  $rt = "artifacts/pimc-restore-fast$id-cards"
  $result = "$new/fast$id-19584"
  py -3.14 -B "$p/expert_budget.py" $result "$src/inputs-19584" "$src/v19584.npz" --runtime $rt --worlds 16 --depths --min-gib 6.4
  py -3.14 -B "$p/expert_budget_report.py" $result "$new/parity-fast$id.json" --check-common $reference
  $reference = $result
}
```

```powershell
$p = "$lab/check-teacher-fast16-smith-src"
$env:PYTHONPATH = $p
$env:PUBLIC_COMMIT_SMITH = '1'
$rt16 = 'artifacts/pimc-restore-fast16-cards'
$scroll = "$lab/feedback-v18816"
py -3.14 -B "$p/expert_horizon.py" "$new/smith-scroll" "$scroll/search" "$scroll/inputs" "$lab/feedback-v18560/checkpoints/v18816.npz" --index 3 --arm wide --continuation $follow --runtime $rt16 --worlds 16 --repeat-search 8 --min-gib 6.4
py -3.14 -B "$p/check_expert_sequence.py" "$new/smith-sequence" "$new/smith-scroll" "$scroll/search" "$scroll/inputs" "$follow" --runtime $rt16 --actions 9 4 3 --min-gib 6.4
```

For the full original lab notes, use `git show 27c805f1e846:docs/pimc-transfer.md`.
