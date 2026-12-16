# How long should the teacher confirm advice?

A longer horizon caught a known failure. Across the two fresh panels it cost 31% more and changed no survival outcomes in 1,104 paired continuations. The shorter 6 × 1 proposal used 5,618 simulated steps versus 7,128 for 4 × 2 but saved less HP and spent more potions. This measures search work only. Retain the existing control until full-run evidence supports switching.

Compare the proposal, confirmation and follow-up worlds separately. Only the last set evaluates the advice. Memory pauses and queue expiry matter when training runs concurrently.

## Known cases at v19328

| Proposal | Confirmation | Steps | Advice | Fights gained / lost | Total extra HP | Extra potions |
|---|---|---:|---:|---:|---:|---:|
| 4 × 2 | Two turns | 6 249 | 13 | 0 / 2 | +96 | +17 |
| 6 × 1 | Two turns | 5 895 | 17 | 2 / 2 | +310 | +39 |
| 6 × 1 | Four turns | 7 528 | 12 | 2 / 0 | +316 | −7 |
| 6 × 1 | Both | 7 780 | 11 | 2 / 0 | +322 | −7 |

## Independent panel at v19456

| Proposal | Confirmation | Steps | Advice | Fights gained / lost | Total extra HP | Extra potions |
|---|---|---:|---:|---:|---:|---:|
| 4 × 2 | Two turns | 5 082 | 12 | 3 / 0 | +479 | −34 |
| 6 × 1 | Two turns | 3 896 | 10 | 3 / 0 | +424 | −29 |
| 6 × 1 | Four turns | 5 055 | 7 | 3 / 0 | +456 | −29 |
| 6 × 1 | Both | 5 221 | 7 | 3 / 0 | +456 | −29 |

## Independent panel at v19584

| Proposal | Confirmation | Steps | Advice | Fights gained / lost | Total extra HP | Extra potions |
|---|---|---:|---:|---:|---:|---:|
| 4 × 2 | Two turns | 2 046 | 5 | 0 / 0 | +263 | −5 |
| 6 × 1 | Two turns | 1 722 | 4 | 0 / 0 | +264 | −5 |
| 6 × 1 | Four turns | 2 306 | 3 | 0 / 0 | +201 | −5 |
| 6 × 1 | Both | 2 180 | 2 | 0 / 0 | +216 | −5 |

## Evidence and related work

- [pimc-candidates.md](pimc-candidates.md)
- [expert_budget.py](../../../experiments/silent_online/public_ppo/expert_budget.py)
- [pimc-depth-v19328.json](../../evidence/pimc-depth-v19328.json)
- [pimc-depth-v19456.json](../../evidence/pimc-depth-v19456.json)
- [pimc-depth-v19584.json](../../evidence/pimc-depth-v19584.json)
- [pimc-horizon-v19456-9.json](../../evidence/pimc-horizon-v19456-9.json)
- [pimc-continuation-v19456-9.json](../../evidence/pimc-continuation-v19456-9.json)
- [expert_cadence.py](../../../experiments/silent_online/public_ppo/expert_cadence.py)
- [pimc-cadence-v19456-6x1.json](../../evidence/pimc-cadence-v19456-6x1.json)
- [pimc-cadence-v19456-6x1-snapshots.json](../../evidence/pimc-cadence-v19456-6x1-snapshots.json)
- [expert_service.py](../../../experiments/silent_online/public_ppo/expert_service.py)
- [decision_panel.py](../../../experiments/silent_online/public_ppo/decision_panel.py)
- [expert_stream.py](../../../experiments/silent_online/public_ppo/expert_stream.py)
- [rollout.py](../../../experiments/silent_online/public_ppo/rollout.py)
- [pimc-transfer.md](pimc-transfer.md)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots'
$src = "$lab/confirm-depth"
$prev = "$lab/variants-v19328"
$new = "$lab/recheck-depth"
$rt = 'artifacts/pimc-restore-fast12-cards'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:DOTNET_TieredCompilation = '0'
py -3.14 -B "$p/expert_budget.py" "$new/trial-19328" "$prev/inputs" "$prev/v19328.npz" --runtime $rt --worlds 16 --depths
py -3.14 -B "$p/expert_budget_report.py" "$new/trial-19328" "$new/checked-19328.json" --check-first-pass "$prev/new" --check-cadence "$prev/clock-4x2" "$prev/clock-6x1"
foreach ($v in 19456,19584) {
  py -3.14 -B "$p/expert_budget.py" "$new/trial-$v" "$src/inputs-$v" "$src/v$v.npz" --runtime $rt --worlds 16 --depths
  py -3.14 -B "$p/expert_budget_report.py" "$new/trial-$v" "$new/depth-$v.json"
}
py -3.14 -B "$p/expert_horizon.py" "$new/horizon-9" "$new/trial-19456" "$src/inputs-19456" "$src/v19456.npz" --runtime $rt --index 9 --worlds 128
py -3.14 -B "$p/expert_continuation.py" "$new/full-9" "$new/trial-19456" "$src/inputs-19456" "$src/v19456.npz" --runtime $rt --index 9
py -3.14 -B "$p/expert_cadence.py" "$new/clock" "$src/inputs-19456" "$src/v19456.npz" "$src/clock-19376-19386.jsonl" --generations 11 --runtime $rt --proposal 6x1 --save-fixtures
py -3.14 -B "$p/expert_budget_report.py" "$new/trial-19456" "$new/checked-19456.json" --check-cadence "$new/clock"
```

For the full original lab notes, use `git show 27c805f1e846:docs/pimc-confirmation.md`.
