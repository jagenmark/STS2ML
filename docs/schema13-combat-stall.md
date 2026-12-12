# A combat stall after ending the turn

Replay the saved prefix and check every legal continuation against the restored public state. With v20122 a single opening changed the result from a cap to a six-decision win. An older model could still stall after the same opener. The diagnostic preserved all 33 training arrays byte for byte.

Inspect action probabilities, enemy HP and repeated sequences before changing legal moves. A short teacher horizon may value an opening whose continuation reaches the cap. This case does not explain the overall win-rate decline.

The [REG-04 replays](schema13-ppo-start.md#five-capped-games) independently located five more caps in the same Act 3 elite encounter. All five ended with Spectral Knight alone.

## Traces at the cap

| Version | Floor | Source | Final repeated sequence | Repeats |
|---|---:|---|---|---:|
| v20163 | 43 | Fresh run | Play card, end turn | 770 |
| v20168 | 45 | Seed-replay | No short sequence found | – |
| v20170 | 42 | Fresh run | No short sequence found | – |
| v20197 | 46 | Fresh run | End turn, play card | 389 |
| v20209 | 43 | Fresh run | Play card | 1 357 |
| v20275 | 40 | Fresh run | No short sequence found | – |
| v20309 | 42 | Fresh run | End turn, play card | 552 |

## Alternative first moves

| Opening | EMA v18816 | EMA v20122 |
|---|---|---|
| End turn | Cap after 2 374 decisions, enemy at 16 HP | Cap after 2 374 decisions, enemy at 16 HP |
| Neutralize+ | Cap after 2 374 decisions, enemy at 8 HP | Win after 6 decisions without potion |
| Mazaleth’s Gift | Cap after 2 374 decisions, enemy at 16 HP | Win after 7 decisions with one potion |

## End-turn preference

| EMA | End turn probability on turn 11 | Value after end turn |
|---|---:|---:|
| v18816 | 47.61 % | +4.851 |
| v19072 | 21.49 % | +4.835 |
| v19771 | 2.40 % | +3.734 |
| v20122 | 1.35 % | +4.316 |

## Evidence and related work

- [schema13-campfire.md](schema13-campfire.md)
- [decision-training-v20122-v20318.json](evidence/decision-training-v20122-v20318.json)
- [decision-stall-receipts.json](evidence/decision-stall-receipts.json)
- [check_combat_stall.py](../experiments/silent_online/public_ppo/check_combat_stall.py)
- [decision-stall-v18816.json](evidence/decision-stall-v18816.json)
- [decision-stall-v20122.json](evidence/decision-stall-v20122.json)
- [check_stall_search.py](../experiments/silent_online/public_ppo/check_stall_search.py)
- [pimc-stall-v18816.json](evidence/pimc-stall-v18816.json)
- [pimc-stall-v20122.json](evidence/pimc-stall-v20122.json)
- [ppo_actor.py](../experiments/silent_online/public_ppo/ppo_actor.py)
- [decision-step-limit-combat-smoke.json](evidence/decision-step-limit-combat-smoke.json)
- [check_step_limit_receipt.py](../experiments/silent_online/public_ppo/check_step_limit_receipt.py)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots'
$out = "$lab/stall-recheck"
New-Item -ItemType Directory -Path $out -ErrorAction Stop
$i = "$lab/variants-v19072/inputs"
$f = (Get-ChildItem -LiteralPath $i -Filter 'root-18884-entry-c2da*.z').FullName
$g = (Get-ChildItem -LiteralPath $i -Filter 'root-18884-current-a55f7*.z').FullName
$old = "$lab/feedback-v18560/checkpoints/v18816.npz"
$ck = "$lab/cap-combat-v20122/v20122.npz"

$env:PUBLIC_MODEL_SCHEMA = '13'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_COMMIT_SMITH = '1'
$env:PUBLIC_PREFIGHT_HEAD = '1'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_ACTOR_LANES = '4'
$env:DOTNET_TieredCompilation = '0'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast16').Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path 'artifacts/public-ppo-schema13-fp32/schema13_tokens7.dll').Path

py -3.14 -B "$p/decision_training.py" "$out/period.json" 20122 20318
py -3.14 -B "$p/check_step_limit_receipt.py" "$out/smoke.json" $ck
py -3.14 -B "$p/check_combat_stall.py" "$out/stall-v18816.json" $f $g $old --decision 53 --line 0 1 1 --all-first --question
py -3.14 -B "$p/check_combat_stall.py" "$out/stall-v20122.json" $f $g $ck --decision 53 --line 0 1 1 --all-first --question --compare $old "$lab/variants-v19072/v19072.npz" "$lab/check-teacher-fast15/v19771.npz"

$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/pimc-restore-fast16-cards').Path
Remove-Item Env:PUBLIC_SCHEMA13_DLL -ErrorAction SilentlyContinue
py -3.14 -B "$p/check_stall_search.py" "$out/search-v18816.json" "$out/stall-v18816.json" $old --runtime $env:PUBLIC_PATCH_RUNTIME
py -3.14 -B "$p/check_stall_search.py" "$out/search-v20122.json" "$out/stall-v20122.json" $ck --runtime $env:PUBLIC_PATCH_RUNTIME
```

For the full original lab notes, use `git show 27c805f1e846:docs/schema13-combat-stall.md`.
