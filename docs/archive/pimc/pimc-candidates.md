# Which moves should the teacher test?

A move binds a card to a target. Several targets for one card can exhaust a small shortlist. Compare standard selection with distinct variants on the same saved roots. The notation 6 × 1 means six candidates on one proposal world. Confirmation uses fresh worlds. The student may prefer a third move over either teacher candidate. Check the margin against that action before training.

The wider shortlist sometimes helped, sometimes consumed more potions and sometimes repeated harmful advice. Separate delivery, agreement and survival. Extra HP and extra potions used are totals or per-root deltas as labeled. These are isolated diagnostics.

## Candidate breadth at v19072

| Proposal | Steps | Advice | Changes vs 4 × 2 | HP per root, delta | Extra potions |
|---|---:|---:|---:|---:|---:|
| 4 × 2 | 7 441 | 15 | 0 | +0.371 | +73 |
| 4 × 1 | 4 751 | 14 | 4 | +0.376 | +59 |
| 4 × 1, distinct variants | 4 825 | 14 | 6 | +0.467 | +53 |
| 6 × 1 | 6 633 | 18 | 9 | +0.510 | +81 |
| 6 × 1, distinct variants | 6 655 | 20 | 10 | +0.464 | +89 |
| 8 × 1 | 7 912 | 17 | 8 | +0.424 | +71 |
| 8 × 1, distinct variants | 7 806 | 19 | 10 | +0.378 | +79 |

## Candidate breadth at v19328

| Proposal | Steps | Advice | Changes vs 4 × 2 | Fights gained / lost | HP per root, delta | Extra potions |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 2 | 6 278 | 13 | 0 | 0 / 2 | +0.079 | +17 |
| 4 × 1 | 4 069 | 12 | 1 | 0 / 2 | +0.041 | +17 |
| 4 × 1, distinct variants | 4 450 | 14 | 3 | 0 / 2 | +0.026 | +28 |
| 6 × 1 | 5 920 | 18 | 7 | 2 / 2 | +0.249 | +34 |
| 6 × 1, distinct variants | 6 083 | 20 | 10 | 2 / 3 | +0.273 | +65 |
| 8 × 1 | 7 500 | 21 | 11 | 2 / 3 | +0.335 | +79 |
| 8 × 1, distinct variants | 7 558 | 24 | 14 | 3 / 5 | +0.214 | +122 |

## Advice delivery at v19328

| Proposal | Requests | Replaced | Distinct advice | Uses | Checks with advice | Max age |
|---|---:|---:|---:|---:|---:|---:|
| [4 × 2](../../evidence/pimc-cadence-v19328-4x2.json) | 95 | 4 | 10 | 37 | 16 / 16 | 6 generations |
| [6 × 1](../../evidence/pimc-cadence-v19328-6x1.json) | 96 | 1 | 16 | 54 | 16 / 16 | 7 generations |

## Advice delivery at v20492

These are frozen-policy simulations of the fast17 training cadence. One pair may be used more than once. The wider proposal missed six checks and encountered memory pressure. Verify age and policy drift again with changing weights.

| Proposal | Requests | Replaced | Distinct advice | Uses | Checks with advice | Max age |
|---|---:|---:|---:|---:|---:|---:|
| [4 × 2](../../evidence/pimc-cadence-v20492-4x2.json) | 96 | 3 | 13 | 42 | 16 / 16 | 7 generations |
| [6 × 1](../../evidence/pimc-cadence-v20492-6x1.json) | 88 | 20 | 12 | 35 | 10 / 16 | 6 generations |

## Opening against Scroll of Biting

| Continuation | Snakebite survivors | Assassinate survivors | HP gain per pair | P(Snakebite on target 3) |
|---|---:|---:|---:|---:|
| EMA v18816 | 128 | 96 | +15.51 | 0.0094 % |
| EMA v19200 | 128 | 126 | +11.75 | 0.0015 % |

## Selected continuations at v19328

| Root | Advice | Model | Survivors out of 128, advice / model | Mean HP delta | Total potion use delta |
|---|---|---|---:|---:|---:|
| [12, two Myte](../../evidence/pimc-horizon-v19328-12.json) | Noxious Fumes | Backstab on target 1 | 128 / 122 | +7.27 | −68 |
| [51, Globe Head](../../evidence/pimc-horizon-v19328-51.json) | Duplicator | Leg Sweep | 128 / 126 | +7.23 | +92 |
| [69, Vantom](../../evidence/pimc-horizon-v19328-69.json) | End turn | Strike | 119 / 128 | −7.02 | 0 |
| [58, Knowledge Demon, turn 1](../../evidence/pimc-horizon-v19328-58.json) | Attack Potion | Deadly Poison | 113 / 113 | −0.10 | +112 |
| [8, Knowledge Demon, turn 4](../../evidence/pimc-horizon-v19328-8.json) | Attack Potion | Slice | 124 / 119 | +2.05 | +118 |

## Does the teacher beat the student’s preferred move?

| Teacher | Advice | Student prefers EMA | Already prefers advice | Third move | Confirmed vs third move |
|---|---:|---:|---:|---:|---:|
| [v18583](../../evidence/pimc-student-v18583.json) | 23 | 16 | 2 | 5 | 3 av 5 |
| [v18816](../../evidence/pimc-student-v18816.json) | 14 | 13 | 0 | 1 | 0 av 1 |
| [v19072](../../evidence/pimc-student-v19072.json) | 15 | 13 | 0 | 2 | 2 av 2 |

## Does the target still produce a gradient?

| Source | Confirmed | Positive logit gap target | Initially active gradient | Active despite negative target |
|---|---:|---:|---:|---:|
| v18583 | 23 | 5 | 20 | 15 |
| v18816 | 14 | 5 | 14 | 9 |
| v19072 | 15 | 3 | 13 | 10 |
| Total | 52 | 13 | 47 | 34 |

## Evidence and related work

- [pimc-feedback-scale.md](pimc-feedback-scale.md)
- [expert_budget.py](../../../experiments/silent_online/public_ppo/expert_budget.py)
- [pimc-variants-v18816.json](../../evidence/pimc-variants-v18816.json)
- [pimc-variants-v19072.json](../../evidence/pimc-variants-v19072.json)
- [pimc-variants-v19328.json](../../evidence/pimc-variants-v19328.json)
- [expert_service.py](../../../experiments/silent_online/public_ppo/expert_service.py)
- [pimc-confirmation.md](pimc-confirmation.md)
- [pimc-cadence-verified-v20492.json](../../evidence/pimc-cadence-verified-v20492.json)
- [pimc-depth-v19328.json](../../evidence/pimc-depth-v19328.json)
- [expert_horizon.py](../../../experiments/silent_online/public_ppo/expert_horizon.py)
- [pimc-horizon-v19072-0.json](../../evidence/pimc-horizon-v19072-0.json)
- [pimc-horizon-v18583-97.json](../../evidence/pimc-horizon-v18583-97.json)
- [pimc-horizon-v18816-3.json](../../evidence/pimc-horizon-v18816-3.json)
- [pimc-continuation-v18816-3.json](../../evidence/pimc-continuation-v18816-3.json)
- [pimc-horizon-v18816-3-at-v19200.json](../../evidence/pimc-horizon-v18816-3-at-v19200.json)
- [pimc-horizon-v18816-3-six.json](../../evidence/pimc-horizon-v18816-3-six.json)
- [pimc-horizon-v18816-73.json](../../evidence/pimc-horizon-v18816-73.json)
- [pimc-horizon-v18816-73-at-v19200.json](../../evidence/pimc-horizon-v18816-73-at-v19200.json)
- [pimc-continuation-v18816-73.json](../../evidence/pimc-continuation-v18816-73.json)
- [pimc-horizon-v18583-177.json](../../evidence/pimc-horizon-v18583-177.json)
- [expert_student.py](../../../experiments/silent_online/public_ppo/expert_student.py)
- [expert_learning.py](../../../experiments/silent_online/public_ppo/expert_learning.py)
- [pimc-objective-v18583.json](../../evidence/pimc-objective-v18583.json)
- [expert_objective.py](../../../experiments/silent_online/public_ppo/expert_objective.py)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots'
$here = "$lab/variants-v19328"
$out = "$lab/recheck-clock-v20492"
$clock = (Get-ChildItem 'artifacts/public-ppo-schema13-v114-main/train' -Filter 'metrics-20492-*.jsonl').FullName
$rt = 'artifacts/pimc-restore-fast16-cards'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_COMMIT_SMITH = '1'
foreach ($mode in '4x2','6x1') {
  py -3.14 -B "$p/expert_cadence.py" "$out/clock-$mode" "$here/inputs" "$here/v19328.npz" $clock --runtime $rt --save-fixtures --generations 16 --proposal $mode
}
py -3.14 -B "$p/expert_budget_report.py" "$lab/confirm-depth/trial-19328" "$out/check.json" --check-cadence "$out/clock-4x2" "$out/clock-6x1" --cadence-runtime $rt
```

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots'
$src = "$lab/variants-v19072"
$old = "$lab/feedback-v18560"
$prior = "$lab/feedback-v18816"
$ck = "$old/checkpoints"
$run = "$lab/recheck-variants-19072"
$rt = 'artifacts/pimc-restore-fast11-cards'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast10').Path
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path 'artifacts/public-ppo-schema13-fp32/schema13_tokens5.dll').Path
$env:DOTNET_TieredCompilation = '0'
py -3.14 -B "$p/check_expert_stream.py" "$run/inputs" 18884 18944 19072 --boundaries $src
py -3.14 -B "$p/expert_budget.py" "$run/new" "$run/inputs" "$src/v19072.npz" --runtime $rt --worlds 16 --variants
py -3.14 -B "$p/expert_budget_report.py" "$run/new" "$run/new.json"
py -3.14 -B "$p/expert_budget.py" "$run/base" "$prior/inputs" "$ck/v18816.npz" --runtime $rt --worlds 16 --variants
py -3.14 -B "$p/expert_budget_report.py" "$run/base" "$run/base.json" --check-common "$prior/search"
py -3.14 -B "$p/expert_horizon.py" "$run/soul" "$run/new" "$run/inputs" "$src/v19072.npz" --runtime $rt --index 0 --worlds 256
py -3.14 -B "$p/expert_horizon.py" "$run/hopper" "$old/search-18583-final" "$old/inputs2" "$ck/v18583.npz" --runtime $rt --index 97 --worlds 128
py -3.14 -B "$p/expert_horizon.py" "$run/slimes" "$old/search-18583-final" "$old/inputs2" "$ck/v18583.npz" --runtime $rt --index 177 --worlds 128
foreach ($i in 3,73) {
  py -3.14 -B "$p/expert_horizon.py" "$run/wide-$i" "$prior/search" "$prior/inputs" "$ck/v18816.npz" --runtime $rt --index $i --arm wide --worlds 128
  py -3.14 -B "$p/expert_horizon.py" "$run/follow-$i" "$prior/search" "$prior/inputs" "$ck/v18816.npz" --runtime $rt --index $i --arm wide --worlds 128 --continuation "$src/v19200.npz"
  py -3.14 -B "$p/expert_continuation.py" "$run/end-$i" "$prior/search" "$prior/inputs" "$ck/v18816.npz" --runtime $rt --index $i
}
py -3.14 -B "$p/expert_student.py" "$run/raw-18583" "$old/search-18583-final" "$old/inputs2" "$ck/v18583.npz" --runtime $rt
py -3.14 -B "$p/expert_student.py" "$run/raw-18816" "$prior/search" "$prior/inputs" "$ck/v18816.npz" --runtime $rt
py -3.14 -B "$p/expert_student.py" "$run/raw-19072" "$run/new" "$run/inputs" "$src/v19072.npz" --runtime $rt
$pinned = "$lab/confirm-depth-src"
.venv/cpu/Scripts/python.exe -B "$pinned/expert_objective.py" "$old/update-18583-c" "$run/objective.json" --cadence "$old/cadence-b" --checkpoints $ck
```

```powershell
$here = "$lab/variants-v19328"
$out = "$lab/recheck-variants-19328"
$rt12 = 'artifacts/pimc-restore-fast12-cards'
$clock = (Get-ChildItem 'artifacts/public-ppo-schema13-v114-main/train' -Filter 'metrics-19142-*.jsonl').FullName
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast11').Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path 'artifacts/public-ppo-schema13-fp32/schema13_tokens6.dll').Path
py -3.14 -B "$p/check_expert_stream.py" "$out/inputs" 19142 19200 19328 --boundaries $here
py -3.14 -B "$p/expert_budget.py" "$out/new" "$out/inputs" "$here/v19328.npz" --runtime $rt12 --worlds 16 --variants
foreach ($mode in '4x2','6x1') {
  py -3.14 -B "$p/expert_cadence.py" "$out/clock-$mode" "$out/inputs" "$here/v19328.npz" $clock --runtime $rt12 --save-fixtures --generations 16 --proposal $mode
}
py -3.14 -B "$p/expert_budget_report.py" "$out/new" "$out/new.json" --check-cadence "$out/clock-4x2" "$out/clock-6x1"
$arms = @{ '8' = 'wide'; '12' = 'six'; '51' = 'six'; '58' = 'variants8'; '69' = 'standard' }
foreach ($i in $arms.Keys) {
  py -3.14 -B "$p/expert_horizon.py" "$out/fight-$i" "$out/new" "$out/inputs" "$here/v19328.npz" --runtime $rt12 --index $i --arm $arms[$i] --worlds 128
}
py -3.14 -B "$p/expert_horizon.py" "$out/defend" "$run/base" "$prior/inputs" "$ck/v18816.npz" --runtime $rt12 --index 3 --arm six --worlds 128
```

For the full original lab notes, use `git show 27c805f1e846:docs/pimc-candidates.md`.
