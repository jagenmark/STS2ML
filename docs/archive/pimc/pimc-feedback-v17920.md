# Asynchronous PIMC pilot at v17920

The actor sends selected decisions with enough history to restore the public position. Check observation hashes and action order. Search challenges the EMA choice and confirms its lead on fresh worlds. The learner can proceed without a response. Six recommendations generated 24 exposures in the pilot. Two were later suppressed because the student's distribution had shifted.

Keep advice in an isolated branch. Check that a restart restores optimizer and pre-fight state, and revalidate the age and relevance of pending advice. A different first choice can lead to the same continuation.

## Filtering frozen decisions

| Filter | Count |
|---|---:|
| Frozen combat states | 286 |
| Eligible for search | 205 |
| Challenger led by at least 0.005 on first two worlds | 65 |
| Lead lost on four fresh worlds | 20 |
| Still ahead below threshold | 21 |
| Accepted advice | 24 |
| Positive average on four further worlds | 23 |

## Paired combat outcomes

| Metric | Original | Search |
|---|---:|---:|
| Survived | 356/384 | 359/384 |
| HP left (zero on death) | 36.16 | 37.28 |
| Potions used | 131 | 130 |

## Restart checks

| Generations before + after restart | PPO decisions | Adam steps | Pre-fight predictions | Offered | Accepted |
|---|---:|---:|---:|---:|---:|
| 5 + 4 | 4 608 | 72 | 108 | 9 | 0 |
| 12 + 12 | 12 288 | 192 | 278 | 23 | 0 |

## Choice drift from the initial policy

| Generations since v17920 | Raw | EMA |
|---|---:|---:|
| 0 | 21 | 24 |
| 21 | 19 | 24 |
| 128 | 11 | 18 |
| 384 | 10 | 12 |

## Transfer to later policies

| Continuation | Old advice now first | Third move | Gained / lost vs current | HP vs original | HP vs current | Extra potions |
|---|---:|---:|---:|---:|---:|---:|
| v17920 | 0 | 0 | 6 / 2 | +0.93 | +0.93 | −2 |
| v17941 | 1 | 1 | 7 / 2 | +1.09 | +1.13 | +10 |
| v18304 | 3 | 7 | 9 / 3 | +0.49 | −0.02 | +18 |

## Evidence and related work

- [pimc-feedback-scale.md](pimc-feedback-scale.md)
- [pimc-feedback-v17920.json](../../evidence/pimc-feedback-v17920.json)
- [headless-pimc-map-odds.patch](../../../experiments/silent_online/public_ppo/patch-v0114/headless-pimc-map-odds.patch)
- [pimc_v2.py](../../../experiments/silent_online/public_ppo/pimc_v2.py)
- [expert_report.py](../../../experiments/silent_online/public_ppo/expert_report.py)
- [pimc-confirmation.md](pimc-confirmation.md)
- [pimc-feedback-training-v17920.json](../../evidence/pimc-feedback-training-v17920.json)
- [check_feedback_resume.py](../../../experiments/silent_online/public_ppo/check_feedback_resume.py)
- [pimc-freshness-v17920.json](../../evidence/pimc-freshness-v17920.json)
- [expert_pilot.py](../../../experiments/silent_online/public_ppo/expert_pilot.py)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$p = 'experiments/silent_online/public_ppo'
$base = 'artifacts/schema13-pilots/recheck-17920'
$ck = 'artifacts/public-ppo-schema13-v114-main/train/v17920.npz'
$dll = 'artifacts/public-ppo-schema13-fp32/schema13_tokens3.dll'
$fast = 'artifacts/pimc-restore-fast5'
$map = 'artifacts/pimc-restore-fast5-map'
if (!(Test-Path $map)) {
  & "$p/patch-v0114/stage-throughput.ps1" -Mode Pimc -Name pimc-restore-fast5-map -CompactRestore -TurnWake -RestoreMapOdds -Schema13Actor $dll
}
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast5').Path
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path $dll).Path
$env:DOTNET_TieredCompilation = '0'
py -3.14 -B "$p/check_expert_stream.py" "$base/inputs2" 17920 17792 17719 17664 17536 17535 17408 17331
py -3.14 -B "$p/expert_search.py" "$base/restore-fast5" "$base/inputs2" $ck --restore-only --runtime $fast
py -3.14 -B "$p/expert_search.py" "$base/restore-map" "$base/inputs2" $ck --restore-only --runtime $map
py -3.14 -B "$p/expert_search.py" "$base/tested-map" "$base/inputs2" $ck --verify --runtime $map
py -3.14 -B "$p/expert_search.py" "$base/pruned-map" "$base/inputs2" $ck --verify --prune --runtime $map
py -3.14 -B "$p/expert_outcomes.py" "$base/outcomes16" "$base/tested-map" "$base/inputs2" $ck --runtime $map --worlds 16
py -3.14 -B "$p/expert_report.py" $base "$base/report.json"
```

```powershell
py -3.14 -B -u "$p/expert_pilot.py" "artifacts/schema13-pilots/feedback-check" --version 17920 --generations 32
py -3.14 -B -u "$p/check_feedback_resume.py" "artifacts/schema13-pilots/feedback-resume" --version 17920
py -3.14 -B -u "$p/check_feedback_resume.py" "$base/longer" --version 17920 --segments 12 12
$case = (Get-Content "$base/tested-map/result-0206.json" -Raw | ConvertFrom-Json).source
py -3.14 -B -u "$p/check_feedback_resume.py" "$base/branches" --version 17920 --segments 2 4 --shadow-control --fixture "$base/inputs2/$case"
py -3.14 -B "$p/expert_report.py" "artifacts/schema13-pilots/feedback-check" "$base/training.json" --resume "artifacts/schema13-pilots/feedback-resume" --second-resume "$base/longer" --shadow "$base/branches"
foreach ($v in @(17920,17941,18304)) {
  py -3.14 -B "$p/expert_outcomes.py" "$base/current-$v" "$base/tested-map" "$base/inputs2" "artifacts/public-ppo-schema13-v114-main/train/v$v.npz" --runtime artifacts/pimc-restore-fast7 --worlds 16 --reassess "$base/outcomes16"
}
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast7').Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path 'artifacts/public-ppo-schema13-fp32/schema13_tokens4.dll').Path
py -3.14 -B "$p/expert_freshness.py" $base "$base/freshness.json" 17920 17941 18048 18063 18176 18304 18354 --outcomes 17920 17941 18304
```

For the full original lab notes, use `git show 27c805f1e846:docs/pimc-feedback-v17920.md`.
