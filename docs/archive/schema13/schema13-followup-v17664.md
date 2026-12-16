# Routes, priors and forecasts at v17664

Every arm trained for only 8,192 decisions. On 64 fresh paired games the earlier apparent advantage of removing type offsets reversed. The route encoder distinguished 71 constructed map pairs that previously collided and changed five first choices. These examples target missing information. They do not measure prevalence or route quality. An interrupted route arm was rerun from scratch. Weight hashes diverged from generation five despite identical minibatch order. Only the complete run was scored.

Damage checks improved from 100 to 109 correct out of 112. Final HP after playing a card improved from 672 to 684 out of 693 on tuning cases. The second table covers separate restored boards. Coverage matters because some outcomes cannot be predicted.

## Paired pilot

| Variant | Act 1 | Act 2 | Wins | Gained / lost | Exact paired p |
|---|---:|---:|---:|---:|---:|
| Control | 40 | 27 | 8 | – | – |
| No type priors | 41 | 23 | 6 | 4 / 6 | 0.754 |
| Route combinations | 45 | 26 | 2 | 1 / 7 | 0.070 |

## Independent engine checks

| Action | Forecasts / choices | Exact final HP / comparable | Exact saved HP / comparable |
|---|---:|---:|---:|
| End turn | 113/113 | 99/107 | baseline |
| Card | 661/746 | 583/635 | 603/635 |
| Potion | 54/137 | 48/50 | 50/50 |

## Evidence and related work

- [schema13-followup-v17664.json](../../evidence/schema13-followup-v17664.json)
- [direct_smith.md](../../../experiments/silent_online/public_ppo/direct_smith.md)
- [schema13-pilot-v17408.md](schema13-pilot-v17408.md)
- [pimc_expert_iteration.md](../pimc/pimc_expert_iteration.md)
- [pimc-heldout-v8727.md](../pimc/pimc-heldout-v8727.md)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$p = 'experiments/silent_online/public_ppo'
$run = 'artifacts/schema13-pilots/v17664-repeat'
py -3.14 "$p/policy_pilot.py" $run --version 17664 --generations 16 --seeds 64 --followup
py -3.14 "$p/policy_shift.py" $run
py -3.14 "$p/policy_shift.py" $run --post
py -3.14 "$p/check_route_sensitivity.py" $run
py -3.14 "$p/check_commit_smith.py" $run
$env:PYTHONPATH = "$p;$p/patch-v0114"
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path artifacts/public-ppo-schema13-v114-fast3).Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path artifacts/public-ppo-schema13-fp32/schema13_tokens2.dll).Path
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:DOTNET_TieredCompilation = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
py -3.14 "$p/check_combat_branches.py" 17664 17536 17535 17408 17331 17719
py -3.14 "$p/check_fairy_restore.py"
$env:PUBLIC_COMMIT_SMITH = '1'
py -3.14 "$p/check_commit_smith.py"
Remove-Item Env:PUBLIC_COMMIT_SMITH
```

For the full original lab notes, use `git show 27c805f1e846:docs/schema13-followup-v17664.md`.
