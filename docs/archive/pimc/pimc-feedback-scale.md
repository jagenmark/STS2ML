# Can advice influence a complete PPO update?

Compare a frozen batch with and without the advice term. With 24,576 decisions and 48 Adam steps, both recommendations gained relative to control. Their absolute probabilities fell and neither became the first choice. This shows a gradient effect. Full-game transfer is unresolved.

The teacher proposes, confirms on fresh worlds and then evaluates independent continuations. Count distinct recommendations separately from repeated exposures. Cost includes confirmation where indicated. Track potion expenditure alongside HP and wins.

## Proposal and confirmation costs

| Proposal | Steps incl. confirmation | Accepted | Changes vs 4 × 2 | Fights gained / lost | HP per root | Extra potions |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 2 | 18 195 | 23 | 0 | 1 / 0 | +0.350 | −21 |
| 4 × 1 | 11 639 | 23 | 1 | 1 / 0 | +0.328 | −5 |
| 8 × 1 | 18 815 | 28 | 18 | 2 / 1 | +0.260 | +33 |
| 8 × 1 → 4 × 1 → 2 × 2 | 34 609 | 30 | 16 | 2 / 1 | +0.357 | +14 |

## Guarded proposals

| Proposal | Steps | Advice | Changes vs 4 × 2 | Gained / lost vs model | Extra HP per root | Extra potions |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 2 | 7 856 | 14 | 0 | 0 / 0 | +0.438 | +55 |
| 4 × 1 | 4 674 | 14 | 1 | 0 / 0 | +0.602 | +71 |
| [4 × 1 guarded](../../evidence/pimc-guard-v18816.json) | 4 988 | 14 | 1 | 0 / 0 | +0.602 | +71 |
| 8 × 1 | 8 428 | 21 | 12 | 7 / 0 | +0.915 | +117 |
| 8 × 1 → 4 × 1 → 2 × 2 | 15 126 | 23 | 13 | 7 / 0 | +0.876 | +122 |

## One full update at v18583

| Root | Advice | Before | PPO | PPO + advice | Logit gap change vs control |
|---|---|---:|---:|---:|---:|
| 97, Thieving Hopper | Strength Potion over Deadly Poison | 3.640 % | 2.517 % | 2.740 % | +0.086 |
| 177, three slimes | Strike on Leaf Slime (S) instead of Twig Slime (S) | 0.177 % | 0.133 % | 0.175 % | +0.284 |

## Continuation sensitivity

| Root and first action | Wins / 16 | Caps |
|---|---:|---:|
| [v18816, root 5](../../evidence/pimc-continuation-v18816-5.json), Strike | 13 | 0 |
| Same root, end turn | 14 | 0 |
| Same root, Regen Potion | 10 | 0 |
| [v18583, root 97](../../evidence/pimc-continuation-v18583-97.json), Deadly Poison | 0 | 3 |
| Same root, Strength Potion | 1 | 2 |

## Evidence and related work

- [pimc-feedback-v17920.md](pimc-feedback-v17920.md)
- [expert_budget.py](../../../experiments/silent_online/public_ppo/expert_budget.py)
- [expert_budget_report.py](../../../experiments/silent_online/public_ppo/expert_budget_report.py)
- [pimc-proposals-v18583.json](../../evidence/pimc-proposals-v18583.json)
- [pimc-guard-v18583.json](../../evidence/pimc-guard-v18583.json)
- [pimc-proposals-v18816.json](../../evidence/pimc-proposals-v18816.json)
- [pimc-candidates.md](pimc-candidates.md)
- [expert_cadence.py](../../../experiments/silent_online/public_ppo/expert_cadence.py)
- [pimc-cadence-v18583.json](../../evidence/pimc-cadence-v18583.json)
- [pimc-update-v18583.json](../../evidence/pimc-update-v18583.json)
- [expert_continuation.py](../../../experiments/silent_online/public_ppo/expert_continuation.py)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$p = 'experiments/silent_online/public_ppo'
$train = 'artifacts/public-ppo-schema13-v114-main/train'
$clock = (Get-ChildItem "$train/metrics-18702-*.jsonl").FullName
$lab = 'artifacts/schema13-pilots'
$old = "$lab/feedback-v18560"
$new = "$lab/feedback-v18816"
$ck = "$old/checkpoints"
$out = "$lab/recheck-search-18583"
$host9 = 'artifacts/pimc-restore-fast9-cards'
$host10 = 'artifacts/pimc-restore-fast10-cards'
$env:OPENBLAS_NUM_THREADS = '1'
py -3.14 -B "$p/expert_budget.py" "$out/base" "$old/inputs2" "$ck/v18583.npz" --runtime $host9 --worlds 16 --min-gib 6.4
py -3.14 -B "$p/expert_budget_report.py" "$out/base" "$out/base.json"
py -3.14 -B "$p/expert_guard.py" "$out/base" "$old/inputs2" "$out/guard.json"
py -3.14 -B "$p/expert_budget.py" "$out/new" "$new/inputs" "$ck/v18816.npz" --runtime $host10 --worlds 16 --min-gib 6.4
py -3.14 -B "$p/expert_budget_report.py" "$out/new" "$out/new.json"
py -3.14 -B "$p/expert_guard.py" "$out/new" "$new/inputs" "$out/guard-new.json" --exclude "$out/base" "$old/inputs2"
py -3.14 -B "$p/expert_continuation.py" "$out/regen" "$out/new" "$new/inputs" "$ck/v18816.npz" --runtime $host10 --index 5
py -3.14 -B "$p/expert_continuation.py" "$out/strength" "$out/base" "$old/inputs2" "$ck/v18583.npz" --runtime $host10 --index 97
py -3.14 -B "$p/expert_cadence.py" "$out/clock" "$old/inputs2" "$ck/v18583.npz" $clock --runtime $host9 --generations 43 --save-fixtures
py -3.14 -B "$p/expert_update.py" capture "$out/update" --checkpoints $ck
foreach ($arm in 'control','treatment') {
  .venv/cpu/Scripts/python.exe -B "$p/expert_update.py" $arm "$out/update" --checkpoints $ck --cadence "$out/clock"
}
py -3.14 -B "$p/expert_update.py" report "$out/update" --cadence "$out/clock"
```

For the full original lab notes, use `git show 27c805f1e846:docs/pimc-feedback-scale.md`.
