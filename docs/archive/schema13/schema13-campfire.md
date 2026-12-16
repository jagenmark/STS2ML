# Completing a selected Smith action

The old policy could open Smith, cancel and repeat until the cap. From v19926 the first menu stays intact. If Smith requests one card and a legal upgrade exists, select one. The host can still grant additional actions with Miniature Tent. Keep historical policies reproducible. The one-time migration flags in old commands must never be applied to a current restart.

On the matched v19903 panel, cancellations fell from 1,903 to zero. A change from 19 to 23 wins does not establish a strength gain. Earlier panels show why the sign can change with weights and sampling. The fix addresses loops. Monitor independent shop and combat caps separately. Pin the cosmetic Trial number when comparing traces.

## Saved training loops

| Training seed | Prior repeats | Original decisions | Binding decisions |
|---|---:|---:|---:|
| 0703129 | 917 | Still open after 128 | 1 |
| 0704213 | 824 | Still open after 128 | 2 |
| 0701951 | 60 | 36 | 1 |
| 0706220 | 458 | 41 | 1 |

## v19903 matched EMA panel

| Menu | Wins | Act 1 clear | Act 2 clear | Caps | Rests | Cancellations | Decisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 19 | 146 | 92 | 1 | 679 | 1 903 | 104 753 |
| Binding smith | 23 | 145 | 88 | 0 | 655 | 0 | 99 459 |

## Training windows near migration

| Window | Finished runs | Caps | Over 1,500 decisions | Macro share | Decisions/s | Combat/s |
|---|---:|---:|---:|---:|---:|---:|
| v19771–19902 | 5 757 | 3 | 7 | 16.0 % | 2 845 | 2 388 |
| v19903–19925 | 894 | 5 | 14 | 21.7 % | 2 450 | 1 919 |
| v19926–20057 | 5 622 | 3 | 4 | 14.6 % | 2 834 | 2 419 |

## Recorded Smith menus

| EMA | Campfires | Smith choices | Cards selected | Cancel offered | Cancelled | At cap |
|---|---:|---:|---:|---:|---:|---:|
| [v18583](../../evidence/decision-smith-menus-v18583.json) | 1 411 | 7 058 | 710 | 7 057 | 6 347 | 1 |
| [v19903](../../evidence/decision-smith-menus-v19903.json) | 1 360 | 2 583 | 679 | 2 582 | 1 903 | 1 |
| [v20630](../../evidence/decision-smith-menus-v20630.json) | 1 264 | 555 | 555 | 0 | 0 | 0 |
| [v21293](../../evidence/decision-smith-menus-v21293.json) | 1 293 | 671 | 671 | 0 | 0 | 0 |

The v21293 audit checked 10,582 card options on fast18b. Every Smith choice led to a legal upgrade. This panel did not include a campfire with both healing and smithing. The separate Miniature Tent engine checks still cover that case.

## Fresh training outcomes

| Versions | Fresh runs | Caps | Over 1,500 decisions | Macro decisions |
|---|---:|---:|---:|---:|
| 17719–17940 | 9 770 | 3 | 5 | 15.4 % |
| 17941–18062 | 5 181 | 2 | 4 | 15.7 % |
| 18063–18353 | 12 544 | 7 | 13 | 15.9 % |
| 18354–18481 | 4 838 | 40 | 124 | 26.5 % |
| 18482–18582 | 3 792 | 33 | 124 | 26.7 % |
| 18583–18701 | 4 859 | 22 | 63 | 20.4 % |
| 18702–18883 | 7 566 | 9 | 23 | 16.7 % |
| 18884–19141 | 11 185 | 9 | 13 | 15.6 % |
| 19142–19373 | 10 189 | 4 | 9 | 15.5 % |
| 19374–19393 | 861 | 0 | 1 | 16.4 % |

## Cancellations and immediate reopens

| EMA | Runs with cancellations / 192 | Cancellations | Immediate reopens | Two decisions per reopen / all |
|---|---:|---:|---:|---:|
| v16916 | 22 | 549 | 541 | 1 082 / 96 016 |
| v17304 | 7 | 15 | 11 | 22 / 101 754 |
| v18583 | 85 | 6 347 | 6 275 | 12 550 / 114 328 |

## Independent v18304 panel

| Rule | Wins | Reached final boss | Camp / shop caps | Decisions per run |
|---|---:|---:|---:|---:|
| Sampling, original | 27 | 59 | 0 / 0 | 541.3 |
| Sampling, binding | 24 | 53 | 0 / 0 | 522.4 |
| Greedy, original | 12 | 30 | 82 / 1 | 1 589.8 |
| Greedy, binding | 28 | 70 | 0 / 1 | 587.2 |

## Alternative menus at v18583

| Menu | Wins | Final boss | Caps | Rests | Upgrades opened | Cancelled | Decisions per run |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 26 | 64 | 2 | 698 | 7 058 | 6 347 | 595.5 |
| [Binding smith](../../evidence/decision-smith-v18583.json) | 19 | 64 | 0 | 646 | 772 | 0 | 529.6 |
| [One cancellation](../../evidence/decision-retry-v18583.json) | 17 | 62 | 0 | 672 | 898 | 157 | 539.4 |

## Evidence and related work

- [AGENTS.md](../../../AGENTS.md)
- [ppo_long.py](../../../experiments/silent_online/public_ppo/ppo_long.py)
- [rollout.py](../../../experiments/silent_online/public_ppo/rollout.py)
- [test_direct_smith.py](../../../experiments/silent_online/public_ppo/test_direct_smith.py)
- [decision-training-smith-v19926.json](../../evidence/decision-training-smith-v19926.json)
- [decision-training-v19926.json](../../evidence/decision-training-v19926.json)
- [decision-panel-v19903.json](../../evidence/decision-panel-v19903.json)
- [decision-smith-v19903.json](../../evidence/decision-smith-v19903.json)
- [ppo_actor.py](../../../experiments/silent_online/public_ppo/ppo_actor.py)
- [decision-step-limit-smoke.json](../../evidence/decision-step-limit-smoke.json)
- [decision-training-v19926-v20122.json](../../evidence/decision-training-v19926-v20122.json)
- [policy_options.py](../../../experiments/silent_online/public_ppo/policy_options.py)
- [test_act1_elite_bonus.py](../../../experiments/silent_online/public_ppo/test_act1_elite_bonus.py)
- [test_followup_checks.py](../../../experiments/silent_online/public_ppo/test_followup_checks.py)
- [schema13-combat-stall.md](schema13-combat-stall.md)
- [check_smith_ema.py](../../../experiments/silent_online/public_ppo/check_smith_ema.py)
- [decision-training-v18482.json](../../evidence/decision-training-v18482.json)
- [decision-training-v18702.json](../../evidence/decision-training-v18702.json)
- [decision-training-v18884.json](../../evidence/decision-training-v18884.json)
- [decision-training-v19142.json](../../evidence/decision-training-v19142.json)
- [decision-training-v19374.json](../../evidence/decision-training-v19374.json)
- [decision-training-v19374-steady.json](../../evidence/decision-training-v19374-steady.json)
- [decision-training-smith-v18482.json](../../evidence/decision-training-smith-v18482.json)
- [decision-panel-v18304.json](../../evidence/decision-panel-v18304.json)
- [decision-smith-v18304.json](../../evidence/decision-smith-v18304.json)
- [schema13-decisions-v17920.md](schema13-decisions-v17920.md)
- [decision-panel-v18583.json](../../evidence/decision-panel-v18583.json)
- [campfire_cycle.py](../../../experiments/silent_online/public_ppo/campfire_cycle.py)
- [decision-cycle-v18583.json](../../evidence/decision-cycle-v18583.json)
- [decision-trial-v18583.json](../../evidence/decision-trial-v18583.json)
- [stage-throughput.ps1](../../../experiments/silent_online/public_ppo/patch-v0114/stage-throughput.ps1)
- [decision-trial-control-v18583.json](../../evidence/decision-trial-control-v18583.json)
- [decision-trial-cycle-v18583.json](../../evidence/decision-trial-cycle-v18583.json)
- [check_smith_boundary.py](../../../experiments/silent_online/public_ppo/check_smith_boundary.py)
- [decision_training.py](../../../experiments/silent_online/public_ppo/decision_training.py)
- [decision_panel.py](../../../experiments/silent_online/public_ppo/decision_panel.py)
- [decision_report.py](../../../experiments/silent_online/public_ppo/decision_report.py)
- [check_trial_number.py](../../../experiments/silent_online/public_ppo/check_trial_number.py)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$p = 'experiments/silent_online/public_ppo'
$run = 'artifacts/public-ppo-schema13-v114-main'
$v = 20630
$lab = 'artifacts/schema13-pilots/recheck-menus'
py -3.14 -B "$p/check_smith_ema.py" "$lab/smith-ema-v$v.json" "$run/ema-eval/v$v" --checkpoint "$run/train/v$v.npz"
```

```powershell
$p = 'experiments/silent_online/public_ppo'
$run = 'artifacts/public-ppo-schema13-v114-main'
$lab = 'artifacts/schema13-pilots/recheck-19926'
$ck = "$run/train/v19903.npz"
$rt = 'artifacts/public-ppo-schema13-v114-fast14'
$dll = 'artifacts/public-ppo-schema13-fp32/schema13_tokens7.dll'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path $rt).Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path $dll).Path
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:DOTNET_TieredCompilation = '0'
foreach ($arm in 'control','smith') {
  $env:PUBLIC_COMMIT_SMITH = [int]($arm -eq 'smith')
  py -3.14 -B "$p/decision_panel.py" "$lab/$arm" $ck --runtime $rt --dll $dll --first 0 --seeds 192 --block 8 --modes sample
}
py -3.14 -B "$p/decision_report.py" "$lab/control" --verify-ema "$run/ema-eval/v19903" --evidence "$lab/control.json"
py -3.14 -B "$p/decision_report.py" "$lab/smith" --compare "$lab/control" --evidence "$lab/smith.json"
py -3.14 -B "$p/check_smith_boundary.py" "$lab/snapshots.json" 19903 19926 19968 --limit 128
py -3.14 -B "$p/decision_training.py" "$lab/training.json" 19771 19903 19926 20058 --snapshots "$lab/snapshots.json" --tail 23 --ema 19903
```

```powershell
$p = 'experiments/silent_online/public_ppo'
py -3.14 -B "$p/decision_training.py" docs/evidence/decision-training-v18482.json 17719 17941 18063 18354 18482 18514 --snapshots docs/evidence/decision-training-smith-v18482.json --ema 16916 17304 18583
py -3.14 -B "$p/decision_training.py" docs/evidence/decision-training-v18702.json 18482 18583 18702 18722 --ema 18583
py -3.14 -B "$p/decision_training.py" docs/evidence/decision-training-v18884.json 18884 18904
py -3.14 -B "$p/decision_training.py" docs/evidence/decision-training-v19142.json 18702 18884 19142 19162
py -3.14 -B "$p/decision_training.py" docs/evidence/decision-training-v19374.json 19142 19374 19394
$metrics = (Get-ChildItem 'artifacts/public-ppo-schema13-v114-main/train' -Filter 'metrics-19374-*.jsonl').FullName
py -3.14 -B "$p/ppo_throughput.py" $metrics --intervals 18 --episodes
```

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots/recheck-18583'
$ck = 'artifacts/schema13-pilots/feedback-v18560/checkpoints/v18583.npz'
$rt = 'artifacts/public-ppo-schema13-v114-fast7'
$dll = 'artifacts/public-ppo-schema13-fp32/schema13_tokens4.dll'
foreach ($arm in 'control','smith','retry') {
  $env:PUBLIC_COMMIT_SMITH = [int]($arm -eq 'smith')
  $env:PUBLIC_RETRY_SMITH = [int]($arm -eq 'retry')
  py -3.14 -B "$p/decision_panel.py" "$lab/$arm" $ck --first 0 --seeds 192 --block 8 --modes sample --runtime $rt --dll $dll
}
$env:PUBLIC_RETRY_SMITH = '0'
foreach ($arm in 'smith','retry') {
  py -3.14 -B "$p/decision_report.py" "$lab/$arm" --compare "$lab/control"
}
py -3.14 -B "$p/campfire_cycle.py" "$lab/cycle" "$lab/control" $ck --runtime $rt --dll $dll
```

```powershell
pwsh -NoProfile -File "$p/patch-v0114/stage-throughput.ps1" -Mode Training -Name s13-trial-recheck -SettleMapEntry -SeedTrial
$rt = 'artifacts/s13-trial-recheck'
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path $rt).Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path $dll).Path
py -3.14 -B -m pytest "$p/test_seeded_trial.py" -q
py -3.14 -B "$p/check_trial_number.py" $ck "$lab/trial.json" --runtime $rt --dll $dll --index 70 --numbers 152 153
py -3.14 -B "$p/decision_panel.py" "$lab/trial-control" $ck --first 0 --seeds 192 --block 8 --modes sample --runtime $rt --dll $dll
py -3.14 -B "$p/decision_report.py" "$lab/trial-control" --evidence "$lab/trial-control.json"
py -3.14 -B "$p/campfire_cycle.py" "$lab/trial-cycle" "$lab/trial-control" $ck --runtime $rt --dll $dll
```

For the full original lab notes, use `git show 27c805f1e846:docs/schema13-campfire.md`.
