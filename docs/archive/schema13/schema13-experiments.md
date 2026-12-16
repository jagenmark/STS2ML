# How to run isolated Schema 13 trials

Start with the [register](../../experiments/README.md). Use a new directory per arm. Set options before process start and keep them fixed through evaluation. Match raw weights, EMA and Adam. Actor completion order can change replay queues, so identical starts do not ensure identical data. For an update-only comparison reuse the same saved shards. For training effects replicate forks and use fresh paired games.

## Optional features

- `PUBLIC_MAP_CONTEXT` supplies route context. `PUBLIC_ROUTE_OPTIONS` also requires that flag and exposes reachable shop and campfire combinations.
- `PUBLIC_UNORDERED_REWARDS` removes visible ordering, history index and position penalty from reward options while preserving engine indices. `PUBLIC_NO_POSITION_PRIOR` and `PUBLIC_NO_TYPE_PRIOR` isolate logit offsets.
- `PUBLIC_HAND_DAMAGE` estimates damage per enemy. `PUBLIC_END_TURN_PROJECTION` marks uncertain forecasts separately from zero HP.
- `PUBLIC_EXTENDED_DECK` requires a matching native build. `PUBLIC_POTION_CHOICES` requires a separate host. `PUBLIC_DIRECT_SMITH` changes the first menu. Keep all of these isolated.

## Advice and practice

A background teacher confirms a challenger on fresh worlds. Shadow mode measures cost without gradients. For training trials check drift, exposure and independent outcomes. Isolated normal and elite fights lack valid long-term labels. Mask them rather than treating truncation as death. Boss practice retains observed boss outcomes. Compare the same rules using the [evaluation protocol](../../evaluation.md).

## Evidence and related work

- [schema13-pilot-v17408.md](schema13-pilot-v17408.md)
- [schema13-followup-v17664.md](schema13-followup-v17664.md)
- [silent-training-v17941.md](silent-training-v17941.md)
- [pimc-feedback-v17920.md](../pimc/pimc-feedback-v17920.md)
- [pimc-feedback-scale.md](../pimc/pimc-feedback-scale.md)
- [pimc-candidates.md](../pimc/pimc-candidates.md)
- [pimc-confirmation.md](../pimc/pimc-confirmation.md)
- [pimc-transfer.md](../pimc/pimc-transfer.md)
- [encounter_replay.py](../../../experiments/silent_online/public_ppo/encounter_replay.py)
- [expert_update.py](../../../experiments/silent_online/public_ppo/expert_update.py)
- [schema13-decisions-v17920.md](schema13-decisions-v17920.md)
- [schema13-campfire.md](schema13-campfire.md)
- [schema13-combat-stall.md](schema13-combat-stall.md)
- [schema12_aux.py](../../../experiments/silent_online/public_ppo/schema12_aux.py)
- [schema13-evaluation.md](schema13-evaluation.md)
- [check_hand_damage_host.md](../../../experiments/silent_online/public_ppo/check_hand_damage_host.md)
- [end_turn_projection.md](../../../experiments/silent_online/public_ppo/end_turn_projection.md)
- [potion_choices.md](../../../experiments/silent_online/public_ppo/potion_choices.md)
- [schema13-policy-audit.md](schema13-policy-audit.md)
- [map_context.md](../../../experiments/silent_online/public_ppo/map_context.md)
- [pimc_search_yield.md](../../../experiments/silent_online/public_ppo/pimc_search_yield.md)
- [pimc-heldout-v8727.md](../pimc/pimc-heldout-v8727.md)
- [github.com / spirenet](https://github.com/YuuLuo/spirenet)
- [github.com / AlphaDefect-Public](https://github.com/hmty-CHEN/AlphaDefect-Public)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$p = 'experiments/silent_online/public_ppo'
$env:PYTHONPATH = $p
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path artifacts/public-ppo-schema13-v114-fast).Path
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path artifacts/public-ppo-schema13-fp32/schema13_tokens.dll).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PUBLIC_UNORDERED_REWARDS = '1'
py -3.14 "$p/check_policy_options.py" offers
py -3.14 "$p/check_policy_options.py" routes

$dll = 'artifacts/public-ppo-schema13-policy-lab/schema13_deck8.dll'
if (-not (Test-Path -LiteralPath $dll)) {
    & "$p/build-schema10-actor.ps1" -Schema 13 -Target SKYLAKEX -Prepack -TokenPanels -ReuseOpenBLAS -Output $dll
}
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path $dll).Path
$env:PUBLIC_MAP_CONTEXT = '1'
$env:PUBLIC_ROUTE_OPTIONS = '1'
$env:PUBLIC_HAND_DAMAGE = '1'
$env:PUBLIC_END_TURN_PROJECTION = '1'
$env:PUBLIC_EXTENDED_DECK = '1'
$env:PUBLIC_NO_TYPE_PRIOR = '1'
$env:PUBLIC_NO_POSITION_PRIOR = '1'
.venv/cpu/Scripts/python.exe "$p/check_policy_options.py" parity
```

For the full original lab notes, use `git show 27c805f1e846:docs/schema13-experiments.md`.
