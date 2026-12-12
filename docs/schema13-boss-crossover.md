# Does the win gap follow the player into the last two fights?

[REG-01](schema13-win-trend.md) found that 1.37 points of a 1.80 percentage point decline in fresh training wins occurred at the two final transitions. A player can lose there because of earlier play, its choices in the fights, or both. This experiment separates those effects for two specific EMA policies.

## Protocol fixed before the new panel

Use the sampled v19903 EMA as A and the sampled v21618 EMA as B. The former predates the decline. The latter is the [paused checkpoint](../AGENTS.md#active-main-run). They are selected endpoints. The comparison cannot identify the average effect across training updates, the benefit of EMA, or which change in training produced the policies.

Run all eight combinations on each of **2,048 new TIME1129_EVAL indices 130000–132047**. Use the same frozen fast17 host, native tokens7 DLL, two game lanes, legal actions, original priors, binding Smith rule, no search and unit temperature in both domains. Preserve one policy draw per decision including forced choices. The two policies may start making different choices at different times. Use complete paired games as the statistical units.

| Letter | Decisions assigned to that policy |
|---|---|
| First | Every decision outside the two Act 3 boss fights, including all earlier combat and menus between the fights |
| Second | Combat decisions on Act 3 floor 15, including prompts marked as combat |
| Third | Combat decisions on Act 3 floor 16, including prompts marked as combat |

The [runner](../experiments/silent_online/public_ppo/boss_switch.py) replays each game from the beginning with a different policy assigned to one boss. If there was no decision for that policy, the new result is exactly the parent's result. This includes death on entering the room. When the game reaches a decision, require matching commands up to the intervention, public model inputs with ordered actions and priors, policy RNG state, enemy, decision phase, HP, deck, relics and potions. This checks observed identity. It does not expose hidden game state to the policy.

Every reported game must terminate normally or hit the 3,000-decision cap. Count a cap as a loss. Reject missing seeds, changed events before an intervention, unpaired cohorts and invalid game receipts. After a host failure, rerun the affected block with the original manifest. Keep a single result per seed and condition. Do not rank speed from this experiment.

### Outcomes and interpretation

The primary result is the paired difference in full wins, BBB minus AAA. Also report disagreements and the exact two-sided paired sign test. Use a fixed sample size irrespective of early results. The two main explanatory contrasts use all seeds, including those that never saw the bosses.

- Earlier play contributes half of `(BAA − AAA) + (BBB − ABB)`.
- The two boss fights together contribute half of `(ABB − AAA) + (BBB − BAA)`.

These two contributions sum to the primary difference. The [report](../experiments/silent_online/public_ppo/boss_report.py) also splits the three roles by averaging each marginal effect across all six substitution orders. This can assign interactions differently from the two-role decomposition. Report conditional effects on identical entries to each playable fight. For the first boss, show both reaching the last room and winning. Compare resources at natural arrivals and when both endpoints faced the same enemy. These resource comparisons condition on survival and are descriptive.

Resample complete eight-outcome vectors 20,000 times with seed 21618. Report pointwise percentile intervals, including for contrasts near zero. The separate paired sign-test summaries use the project's two-arm bootstrap seed 17664. The stage strings encode each seed's last milestone from 0 to 5 in increasing index order. Milestones are start, clear Act 1, clear Act 2, reach the first Act 3 boss, reach the second and win. They allow independent reconstruction of the fixed-denominator estimates. Treat all splits as diagnostic.

### Additional diagnostic comparisons

The direct difference between earlier-play and late-combat effects is `BAA − ABB`. Resample it on paired seeds to avoid inferring that the two effects differ just because one interval excludes zero. For each boss switch, also count changed action paths and paired outcomes by opening enemy. For the first switch the enemy table counts arrivals in the last room. For the second it counts wins.

After switching the first boss, compare HP and potion counts for the subset where both players get a turn against the same second enemy. Resample those within-seed differences together for each resource. This describes the surviving subset. The primary outcome still counts every initial game.

### Identical campfires and card offers

The interim raw comparisons showed a higher share of healing relative to Smith. That can mean a stronger preference for healing or a change in which campfires are reached. Before collecting the new EMA panel, add an observational check on the unswapped AAA and BBB games. Score both EMA policies on the identical public input after the actual choice. Do not draw again, regenerate the offer or alter the selected action. Check the original identity and substitution seeds with the additional readout.

Count a rest menu only if both HEAL and SMITH are legal. Group by act and by the lower, middle and upper thirds of current HP divided by max HP. Assign boundary values to the higher group. Card offers must include both a skip and at least one other action. Record both models' probabilities for each designated action and how often the top choice changes. The two origin cohorts are separate populations of offers. Estimate the mean difference per offer and its approximate pointwise 95% normal interval from the clustered sums of deviations by game, with a finite cluster correction. Omit the interval below 30 distinct games. Treat the results as exploratory. The original eight assignments and win contrasts stay fixed.

### Rest preferences at high HP

The additional analysis was requested after reviewing the first 512 paired seeds. It subdivides the upper third at 90% and at exactly full health and crosses all five health bands with act. Read the already recorded rest menus for each origin separately. Score HEAL and SMITH separately because other legal actions can also have positive probability. Use the same seed-clustered uncertainty calculation as for the original comparisons. Distinct seed counts within cells are not additive. A single run can present more than one campfire and enter multiple bands. The interval for each cell is descriptive and unadjusted for looking at other groups.

Recomputing the first 512 seeds after this change reproduced every previously reported field exactly, including all eight outcomes per seed. No new game or model call was needed. The input rows do not identify which relic or alternative reward could make resting at full HP worthwhile. Do not infer mistakes or a causal change in wins from the difference alone.

## Controls

On indices 0–15, assigning v19903 to both roles reproduced every recorded path and outcome across all eight modes. The implementation played 66 games to establish all 128 results. Both endpoints also matched all 16 earlier fast17 receipts, including decisions and floors. Indices 16–31 exercised real substitutions and matched the before-fight checks. Neither control contributes to the new panel.

Repeating both controls with paired menu scoring reproduced all 256 original records exactly after excluding the newly recorded menu fields. The two control runs played 66 and 52 games. All identity-control menu differences were zero. The [checkpoint comparison](schema13-checkpoint-comparison.md) reuses the two complete EMA players on the main panel and checks their first 16 seeds with the ordinary evaluation runner.

## Reproduction on the training workstation

Use the environment through `DOTNET_TieredCompilation` in the second block of [historical reproduction](schema13-win-trend.md#historical-reproduction). It relies on the private frozen source tree and binary hashes. Use a fresh private destination. The historical commands below require the recorded v21618 user pause and an existing v19903 snapshot. They never remove a stop file. The study also respects a private `STOP` in its output parent at arm boundaries. Hold the CPU workload during exclusive benchmarks. Worker counts can change between disjoint blocks.

```powershell
$main = 'artifacts/public-ppo-schema13-v114-main'
$bf = "$lab/boss-program-menus"
$st = "$lab/boss-study"
New-Item -ItemType Directory -Path $bf,$st | Out-Null
foreach ($name in 'boss_switch.py','draft_trial.py') {
    Copy-Item -LiteralPath "$p/$name" -Destination "$bf/$name"
}
$old = "$lab/checkpoints/v19903.npz"
$new = "$main/train/v21618.npz"
$flags = @('--weights','ema','--runtime',$rt,'--dll',$dll,'--lanes','2','--paused-at','21618','--min-gib','5.5','--compare-menus')
py -3.14 -B "$bf/boss_switch.py" "$st/identity-menus" $old $old --first 0 --seeds 16 --block 8 @flags
py -3.14 -B "$p/boss_report.py" "$st/identity-menus" --first 0 --seeds 16 --identical --out "$st/identity-menus.json"
py -3.14 -B "$bf/boss_switch.py" "$st/pilot-menus" $old $new --first 16 --seeds 16 --block 8 @flags
py -3.14 -B "$p/boss_report.py" "$st/pilot-menus" --first 16 --seeds 16 --out "$st/pilot-menus.json"
$folders = @()
foreach ($i in 0..15) {
    $id = 130000 + 128*$i
    $folder = "$st/panel-$id"
    $folders += $folder
    py -3.14 -B "$bf/boss_switch.py" $folder $old $new --first $id --seeds 128 --block 16 @flags
    if ($LASTEXITCODE -ne 0 -or @(Get-ChildItem "$folder/???-*.json").Count -ne 64) { throw "Inspect $folder before resuming" }
}
py -3.14 -B "$p/boss_report.py" $folders --first 130000 --seeds 2048 --out "$st/final.json"
py -3.14 -B -m pytest "$p/test_boss_switch.py" -q
```
