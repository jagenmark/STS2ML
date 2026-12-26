# Which checkpoint is worth continuing from?

The [raw comparison](schema13-win-trend.md#frozen-checkpoints) used four even checkpoints from the beginning of the decline. The [Act 3 crossover](schema13-boss-crossover.md) measures two EMA endpoints. Here the question is how much that selection matters for a restart. The player used in evaluation can differ from the raw policy a resumed learner would use.

## Candidate set and timing

Fix the comparison before collecting the five additional arms. The first crossover blocks were already being collected. The shared seeds make these comparisons dependent on the crossover. They provide no independent confirmation of the original EMA difference.

| Version | Selection reason | Raw | EMA | Saved optimizer |
|---|---|---|---|---|
| v18583 | Retained early snapshot with 26 wins on 192 old evaluation seeds. Those earlier runs used different rules. | New | New | Yes |
| v19903 | Retained snapshot before the raw comparison, with the same parity as v18583 | New | Reuse AAA | Yes |
| v21617 | Last odd publication, one update before the pause | New | — | No |
| v21618 | Paused endpoint | New | Reuse BBB | Yes |

Use all 2,048 TIME1129_EVAL indices 130000–132047 for every arm. Fix fast17, tokens7, the two-lane actor, binding Smith, unit-temperature sampling, no search and the usual 3,000-decision limit. Count a cap as a loss. Use fresh games only. The older snapshots therefore answer how the old policies play under the shared evaluation rules. This differs from reproducing their historical training environments. Rerun the first 16 EMA games for each shared arm through the [standard runner](../../../experiments/silent_online/public_ppo/decision_panel.py) and require matching seeds, opening map, outcome, status, steps and floor receipts before pooling. These repeats add no independent seeds.

## Comparisons

The endpoint is a **full win per starting seed**. The [audit](../../../experiments/silent_online/public_ppo/checkpoint_comparison.py) checks publications against training receipts or the [previously verified timeline](schema13-critic-timeline.md), host and actor hashes, source, action selection, fresh seeds and complete blocks. Keep the 14 comparisons together when reading the results.

- Three pairwise changes in EMA wins and six in raw wins. Each change is later minus earlier.
- Three matched EMA minus raw changes at v18583, v19903 and v21618.
- Two differences in those changes from each older checkpoint to v21618. A positive estimate means EMA improved relative to raw.

Resample complete seven-outcome vectors 20,000 times using seed 18583. Report pointwise percentile intervals. For simultaneous intervals use the 95th percentile of the largest absolute centered error across all 14 comparisons. The exact two-sided paired sign tests are unadjusted. Report both counts of games won by only one side. The stage strings store one digit per seed in ascending order, using the [same milestones](schema13-boss-crossover.md#outcomes-and-interpretation) throughout.

Favor a checkpoint with evidence in both raw and EMA play when selecting a candidate for a subsequent training trial. Compare the two final raw snapshots with both earlier odd snapshots. One adjacent pair cannot establish a recurring parity advantage. Differences between snapshots confound training age, policy history and every intervening change. Even an unambiguous lead in frozen games cannot measure future learning speed. Continuing a training branch would require preserving or explicitly resetting its optimizer, momentum, policy lag and EMA. The [manual pause](../../windows-workstation.md#run-settings) remains in force until a separate user decision.

## Technical eligibility

The [independent restore check](schema13-resume-readiness.md) verified the v21618 lagged start. A trial from v18583 or v19903 would need new alignment, replay pool reset and the current upgrade rule. v21617 supplies the previous behavior policy for v21618 and has no separate optimizer among these candidates.

## Results at the pause

**v18583 is the strongest measured checkpoint in this panel by both raw and EMA win rate.** Its lead over v21618 survives simultaneous adjustment across all 14 planned comparisons. This establishes a loss of playing strength on the shared evaluation rules. The estimates leave the difference between v18583 and v19903 uncertain after adjustment.

The [complete report](../../evidence/checkpoint-comparison-v21618.json) covers 14,336 outcomes on 2,048 seeds. The two crossover arms supplied 4,096 of these outcomes. The five additional players supplied 10,240. Both sets of 16 control repeats matched the ordinary evaluator. We checked all 640 new result blocks, all milestone counts, the two full crossover stage strings and both disagreement counts for every simple difference. All games ended normally or at the cap.

| Player | Act 1 clear | Act 2 clear | Boss 1 reached | Boss 2 reached | Wins | Win rate | Caps | Mean floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EMA v18583 | 1,570 | 1,076 | 901 | 544 | 192 | 9.38% | 0 | 35.30 |
| EMA v19903 | 1,498 | 952 | 748 | 470 | 149 | 7.28% | 2 | 33.54 |
| EMA v21618 | 1,633 | 988 | 733 | 422 | 117 | 5.71% | 0 | 34.74 |
| Raw v18583 | 1,549 | 1,073 | 887 | 549 | 174 | 8.50% | 2 | 35.02 |
| Raw v19903 | 1,541 | 989 | 747 | 467 | 162 | 7.91% | 1 | 34.07 |
| Raw v21617 | 1,604 | 1,011 | 779 | 434 | 120 | 5.86% | 2 | 34.70 |
| Raw v21618 | 1,610 | 974 | 711 | 398 | 114 | 5.57% | 2 | 34.35 |

### When the lead changes hands

At v21618 the EMA player cleared Act 1 on **63 more** seeds than EMA v18583. By the end of Act 2 it was **88 behind**. It reached the first Act 3 boss on 168 fewer seeds and the second on 122 fewer, then finished with 75 fewer wins. The corresponding raw differences were +61, −99, −176, −151 and −60. The decline is visible before the final fights.

For a descriptive check, among the 152 seeds won only by the earlier EMA, the later EMA stopped before reaching the first Act 3 boss on 67. Among the 77 seeds won only by the later EMA, the earlier EMA stopped that early on 34. The raw counts were 65 of 140 and 33 of 80. To reconstruct these counts, pair the stage digits, select a 5 in exactly one player and count digits 0–2 for its opponent on that seed. Earlier decisions may also matter on runs that reached either boss. The [boss intervention](schema13-boss-crossover.md#swapping-combat-policies) isolates policies for v19903 and v21618 only. Its result cannot be assumed to apply to v18583.

### All planned differences

Changes and intervals are in percentage points. The two counts identify the seeds won by only one of the two indicated players. The final rows compare two EMA-minus-raw differences and have no corresponding pair of counts. The simultaneous intervals apply to all 14 entries together. They account for the shared evaluation seeds. They do not measure variation between independently trained players.

| First minus second | First only | Second only | Change | Pointwise 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| EMA v19903 − EMA v18583 | 110 | 153 | −2.10 | [−3.61, −0.54] | [−4.39, +0.20] |
| EMA v21618 − EMA v18583 | 77 | 152 | −3.66 | [−5.13, −2.25] | [−5.96, −1.37] |
| EMA v21618 − EMA v19903 | 83 | 115 | −1.56 | [−2.88, −0.20] | [−3.86, +0.73] |
| Raw v19903 − Raw v18583 | 115 | 127 | −0.59 | [−2.05, +0.93] | [−2.88, +1.71] |
| Raw v21617 − Raw v18583 | 77 | 131 | −2.64 | [−4.00, −1.27] | [−4.93, −0.34] |
| Raw v21618 − Raw v18583 | 80 | 140 | −2.93 | [−4.35, −1.51] | [−5.22, −0.63] |
| Raw v21617 − Raw v19903 | 82 | 124 | −2.05 | [−3.42, −0.68] | [−4.35, +0.24] |
| Raw v21618 − Raw v19903 | 83 | 131 | −2.34 | [−3.76, −0.93] | [−4.64, −0.05] |
| Raw v21618 − Raw v21617 | 77 | 83 | −0.29 | [−1.46, +0.93] | [−2.59, +2.00] |
| EMA v18583 − Raw v18583 | 131 | 113 | +0.88 | [−0.63, +2.39] | [−1.42, +3.17] |
| EMA v19903 − Raw v19903 | 105 | 118 | −0.63 | [−2.05, +0.78] | [−2.93, +1.66] |
| EMA v21618 − Raw v21618 | 78 | 75 | +0.15 | [−1.03, +1.32] | [−2.15, +2.44] |
| Change in EMA advantage since v18583 | — | — | −0.73 | [−2.69, +1.22] | [−3.03, +1.56] |
| Change in EMA advantage since v19903 | — | — | +0.78 | [−1.07, +2.64] | [−1.51, +3.08] |

The primary comparison in the [crossover](schema13-boss-crossover.md#results-on-2048-paired-seeds) and its entry here use the same 83 gains and 115 losses. Its pointwise interval excludes zero. Its simultaneous interval includes zero. The wider family also includes the two changes in the EMA gap. The small variations between pointwise bounds follow from the different resampling draws.

Neither changing the last raw publication from v21618 to v21617 nor evaluating the EMA closes the observed gap to v18583. Both raw endpoints trail raw v18583 even with simultaneous intervals. No matched EMA advantage is established at any checkpoint. This panel cannot identify the training change that caused the decline or predict the next hour of training.

## Decision

- **Playing strength.** Keep EMA v18583 as the frozen benchmark and retain raw v18583, EMA and optimizer together as the leading candidate for a separate recovery branch. Test future claims of superiority on untouched seeds. The current panel has already informed selection.
- **First training experiment.** Use v21618 for both arms of the proposed [equal-time PPO comparison](schema13-ppo-cost.md#decision-rule) if approved. Both arms can restore the same v21617 behavior player, replay pool and optimizer. A positive result there would justify replication. It would leave open whether the change also helps v18583.
- **Possible recovery.** The [restore rehearsal](schema13-resume-readiness.md#findings) verified v18583's saved state under current rules. Its original v18582 behavior weights are missing. A separate v18583 branch would need an aligned first rollout, a host change, a seed pool reset and the binding Smith rule. Compare it with a control starting from the same migration. Keep the current main run and pause marker intact.

No training branch was started by this comparison.

## Reproduction on the training workstation

Use the [frozen environment](schema13-win-trend.md#historical-reproduction) through `DOTNET_TieredCompilation` in the second block, the preserved private checkpoint copies and the complete unmodified crossover folders. Keep a single private copy of each required snapshot under `$lab/checkpoints`. Check the digest against the published file. The historical commands assume the private `only_when_paused.py` wrapper that checks the v21618 user pause and available resources before each block. It calls `$src/decision_panel.py` without changing decisions or seeds. Run only outside exclusive measurements. Rotate the model order across groups. The independent folder groups can run concurrently within available headroom.

```powershell
$panel = "$lab/restart-comparison"
$st = "$lab/boss-study"
function Invoke-FrozenSample($arm, $first, $count, $dest) {
    $version = $arm.Substring(3)
    $kind = $arm.Substring(0, 3)
    $model = "$lab/checkpoints/v$version.npz"
    py -3.14 -B "$lab/only_when_paused.py" "$panel/$dest" $model --runtime $rt --dll $dll --lanes 2 --weights $kind --first $first --seeds $count --block 16 --modes sample --min-gib 5.5
    if ($LASTEXITCODE -ne 0 -or @(Get-ChildItem "$panel/$dest/sample-*.json").Count -ne $count/16) { throw "Inspect $dest before resuming" }
}
foreach ($arm in 'ema19903','ema21618') {
    Invoke-FrozenSample $arm 130000 16 "control-$arm"
}
$arms = @('ema18583','raw18583','raw19903','raw21617','raw21618')
foreach ($i in 0..15) {
    $first = 130000 + 128*$i
    $order = if ($i % 2) { 4..0 } else { 0..4 }
    foreach ($j in $order) {
        $arm = $arms[($i+$j) % $arms.Count]
        Invoke-FrozenSample $arm $first 128 "$arm-$first"
    }
}
py -3.14 -B "$p/checkpoint_comparison.py" $st $panel --out "$panel/result.json"
py -3.14 -B -m pytest "$p/test_checkpoint_comparison.py" "$p/test_boss_switch.py" "$p/test_frozen_win_audit.py" "$p/test_paired_progress.py" -q
```

All game receipts remain outside Git. Only compact summaries belong in the repository. A failed host run needs a clean repeat of the affected block with the original manifest.
