# First Schema 13 pilots at v17408

The screen involved 14 variants and 264 evaluation games across the study. A follow-up used 48 fresh seeds after selecting the no-type-prior arm. Two discordant pairs favored that variant (exact p = 0.50). The initial screen used 12 seeds per row. Compare potion options with their own host control. No result justified a production change. See the [subsequent reversal](schema13-followup-v17664.md).

## Selected follow-up

| Variant | Act 1 clear | Act 2 clear | Wins | Mean floor |
|---|---:|---:|---:|---:|
| Control | 34 | 26 | 1 | 35.25 |
| No type priors | 33 | 22 | 3 | 32.69 |

## Initial screen

| Change | Act 1 clear | Act 2 clear | Wins | Mean floor |
|---|---:|---:|---:|---:|
| Control | 10 | 9 | 2 | 40.58 |
| Map information | 10 | 7 | 1 | 35.83 |
| Map and routes | 11 | 7 | 1 | 38.00 |
| Hand damage | 12 | 8 | 1 | 41.58 |
| Dedicated HP tokens | 9 | 5 | 0 | 31.58 |
| Unordered card rewards | 10 | 8 | 1 | 38.83 |
| No position penalty | 10 | 9 | 1 | 39.25 |
| No type priors | 11 | 9 | 3 | 42.42 |
| Potion host control | 10 | 9 | 2 | 40.58 |
| Extended potion choices | 10 | 8 | 2 | 38.50 |
| Direct upgrade menu | 9 | 5 | 0 | 32.00 |
| Extended deck read | 11 | 9 | 0 | 42.08 |
| Compact HP forecast | 11 | 9 | 0 | 41.92 |
| Binding upgrade on second menu | 10 | 9 | 2 | 40.58 |

## Evidence and related work

- [schema13-pilot-v17408.json](../../evidence/schema13-pilot-v17408.json)
- [pimc-heldout-v8727.md](../pimc/pimc-heldout-v8727.md)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$p = 'experiments/silent_online/public_ppo'
$run = 'artifacts/schema13-pilots/v17408-b'
py -3.14 "$p/policy_pilot.py" $run --version 17408
py -3.14 "$p/policy_pilot.py" $run --arms fraction commit
py -3.14 "$p/policy_pilot.py" $run --confirm
py -3.14 "$p/policy_pilot.py" $run --report
py -3.14 "$p/policy_shift.py" $run
py -3.14 "$p/policy_shift.py" $run --post
.venv/cpu/Scripts/python.exe scripts/pimc_transfer_pilot.py
```

For the full original lab notes, use `git show 27c805f1e846:docs/schema13-pilot-v17408.md`.
