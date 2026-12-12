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

Use all 2,048 TIME1129_EVAL indices 130000–132047 for every arm. Fix fast17, tokens7, the two-lane actor, binding Smith, unit-temperature sampling, no search and the usual 3,000-decision limit. Count a cap as a loss. Use fresh games only. The older snapshots therefore answer how the old policies play under the shared evaluation rules. This differs from reproducing their historical training environments. Rerun the first 16 EMA games for each shared arm through the [standard runner](../experiments/silent_online/public_ppo/decision_panel.py) and require matching seeds, opening map, outcome, status, steps and floor receipts before pooling. These repeats add no independent seeds.

## Comparisons

The endpoint is a **full win per starting seed**. The [audit](../experiments/silent_online/public_ppo/checkpoint_comparison.py) checks publications against training receipts or the [previously verified timeline](schema13-critic-timeline.md), host and actor hashes, source, action selection, fresh seeds and complete blocks. Keep the 14 comparisons together when reading the results.

- Three pairwise changes in EMA wins and six in raw wins. Each change is later minus earlier.
- Three matched EMA minus raw changes at v18583, v19903 and v21618.
- Two differences in those changes from each older checkpoint to v21618. A positive estimate means EMA improved relative to raw.

Resample complete seven-outcome vectors 20,000 times using seed 18583. Report pointwise percentile intervals. For simultaneous intervals use the 95th percentile of the largest absolute centered error across all 14 comparisons. The exact two-sided paired sign tests are unadjusted. Report both counts of games won by only one side. The stage strings store one digit per seed in ascending order, using the [same milestones](schema13-boss-crossover.md#outcomes-and-interpretation) throughout.

Favor a checkpoint with evidence in both raw and EMA play when selecting a candidate for a subsequent training trial. Compare the two final raw snapshots with both earlier odd snapshots. One adjacent pair cannot establish a recurring parity advantage. Differences between snapshots confound training age, policy history and every intervening change. Even an unambiguous lead in frozen games cannot measure future learning speed. Continuing a training branch would require preserving or explicitly resetting its optimizer, momentum, policy lag and EMA. The [manual pause](../AGENTS.md#active-main-run) remains in force until a separate user decision.

## Technical eligibility

The [independent restore check](schema13-resume-readiness.md) verified the v21618 lagged start. A trial from v18583 or v19903 would need new alignment, replay pool reset and the current upgrade rule. v21617 supplies the previous behavior policy for v21618 and has no separate optimizer among these candidates.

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
