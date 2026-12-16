# REG-02 · Is the value estimate alternating between updates?

The [fresh win audit](schema13-win-trend.md) motivated a check on the critic. On updates with diagnostics, the learner's mean squared prediction error before fitting a batch rose while the error after fitting it fell. The targets come from generalized advantage estimation (GAE). Both the sampled states and their targets change between batches. These training errors alone cannot establish overfitting.

The [REG-08 follow-up](reg08-policy.md) reuses the 65 archived probability snapshots below and checks the same menus after local refresh.

## What happened on the same inputs?

The [65 consecutive publications](../../evidence/critic-stability-v21228.json) ran from v21164 to v21228. The mean raw estimate reversed direction **63 times in 63 opportunities** in both combat and macro states. Even versions averaged 2.49 in combat and odd versions 1.98. Outside combat the means were 1.98 and 1.53. The units are remaining reward. A half-point gap is comparable to the entire Act 2 clear bonus. It has no direct conversion to win probability.

| Input and estimate | RMS change after one update | After two updates | One update, common shift removed | Two updates, common shift removed |
|---|---:|---:|---:|---:|
| Combat, raw | 0.560 | 0.059 | 0.212 | 0.042 |
| Macro, raw | 0.563 | 0.087 | 0.324 | 0.073 |
| Combat continuation, raw | 0.562 | 0.068 | 0.217 | 0.049 |
| Combat, EMA | 0.010 | 0.015 | 0.005 | 0.009 |
| Macro, EMA | 0.011 | 0.017 | 0.008 | 0.014 |

Common shifts explain part of the effect. A residual remains when comparing relative values. The combination of the fixed inputs, direct reads of the published weights, and checks against the learner log rules out a change in the mix of states as an explanation for this series. It cannot establish when the alternation began. The three-publication check before the v21161 runtime transition already showed the same direction changes.

The policy moved too. On 118 combat menus with multiple choices, the top action changed 5.35% of the time across one update versus 1.67% across two. The corresponding figures on 102 non-combat menus were 2.22% and 1.24%.

## Why test consecutive weights?

The [later checkpoint pairs](schema13-critic-timeline.md) still showed substantial policy mismatch, even for v21617 and v21618 where the value difference was smaller. A smaller gap in predicted value alone does not demonstrate a stable action distribution.

On a rollout with a one-generation lag, update `t` starts with weights `t` and uses data collected by `t-1` to fit `t+1`. The current code computes [the return targets](../../../experiments/silent_online/public_ppo/ppo_learner.py) from the values stored by those actors. [Combat and macro GAE](../../../experiments/silent_online/public_ppo/schema10_credit.py) bootstrap in part from these predictions. Thus the model producing targets and the model published from those targets are **two generations apart**. The actor probabilities remain the behavior probabilities in the PPO ratio.

This creates a possible route for two interleaved sets of estimates to persist. A disturbance can also affect the policy through shared parameters. There are several alternative explanations, including optimizer dynamics and noise in the batches. The endpoint comparison in REG-01 uses four even-numbered checkpoints, so it cannot identify a systematic odd/even effect.

## Measurement

A plumbing check on v21130–21132 found a large first change and a much smaller second difference on a fixed set of states. It motivated a separate 65-publication series. The primary check compares the root mean squared (RMS) change in value over one and two updates, reported separately for combat and macro states. Also report the RMS after subtracting the mean change across states at each step. This separates common changes in the value level from changes in relative estimates.

- Use the first uninterrupted sequence of 65 publications after the throughput benchmark. Abort on a gap, segment boundary, insufficient memory, or main-run maintenance. Retain the incomplete series separately.
- Use the same 128 macro positions from v18583 and 128 combat positions from v16916 for every publication. The held-out states are a diagnostic sample of prior play. They do not represent the current state distribution.
- Verify all 256 archived macro EMA estimates before subsampling. Check the combat fixture digest before deserialization. Read each model into memory with Windows delete sharing enabled, check the publication hash, and score it on CPU. Record both raw and EMA estimates. The EMA is a smoothed reference.
- For menus with a real choice, report the mean total variation distance between action distributions and how often the top choice changes. Include forced menus for value analysis only.
- Check every update against the learner log, including the actual behavior hash two publications earlier. Count reversals of direction across 63 adjacent pairs of changes. Calculate the fraction of variation within states explained by separate means for even and odd publications. Serial correlation makes a test that treats the observations as independent inappropriate.

A high even/odd difference in values would justify a controlled check of the target computation. A causal claim about wins requires separate training forks and fresh matched games. This measurement makes no change to the trainer, actor, reward or evaluation rules.

## Which comparison does the PPO log show?

A learner diagnostic compares the policy used to collect data with the model published after fitting that batch. With a one-generation lag those two models are separated by two updates. If adjacent policies alternate, a small reported divergence can coexist with a much larger mismatch at the **start** of training.

For each triple of publications, use the same earlier action distribution as the reference for the next two. Compute the exact forward KL and the reference probability of actions whose likelihood ratio is outside [0.8, 1.2]. Use all actions within each multi-action menu. The result gives equal weight to each sampled state. The live log uses sampled actions and includes forced choices in the combat denominator. An out-of-range ratio does not imply clipping the gradient for every sign of the advantage.

| Raw policy | KL before | KL after | Outside interval before | Outside interval after |
|---|---:|---:|---:|---:|
| Combat | 0.05452 | 0.00401 | 22.04% | 4.29% |
| Macro | 0.01092 | 0.00251 | 8.15% | 3.00% |

These are exact expectations on **the older fixed menus**. To estimate exposure on live rollouts, collect the same quantities on the actual inputs before the first optimizer step. Existing diagnostics used odd learner updates in 68 of the 72 sampled updates from v20058 to v21081. Any new sampling rule should cover both parities.

## Held-out returns

[critic_outcomes.py](../../../experiments/silent_online/public_ppo/critic_outcomes.py) reproduces the saved EMA predictions at 256 non-combat decisions for each of v17304, v18583, v19903 and v20630. These archives stratify card rewards, route choices and shops across acts. They include repeated visits from some games. Check which of the four have a complete historical evaluation protocol before comparing policies. Each observation has one realized continuation, with the original policy and rules for that game.

Compute the undiscounted return from the remaining floors, act transitions, first boss credit still unpaid, victory and step limit. Verify the first boss clear against the encounter log. Compare these noisy full returns with the value estimates, separately from the learner's bootstrapped target errors. The report also describes raw forecasts against continuations played by other policies. Those forecasts diagnose shifts on the same inputs. They cannot establish on-policy accuracy.

[All 1,024 archived EMA predictions](../../evidence/critic-outcomes-v21082.json) reproduced exactly. The oldest archive predates the saved protocol file. The actual returns are sampled once per decision and share outcomes within the same game.

| EMA | Distinct games | Predicted | Realized | Mean squared error |
|---|---:|---:|---:|---:|
| v17304 | 132 | 1.617 | 1.949 | 3.425 |
| v18583 | 133 | 1.928 | 1.997 | 3.545 |
| v19903 | 130 | 1.693 | 1.899 | 3.771 |
| v20630 | 133 | 1.494 | 1.714 | 3.219 |

These samples do not show a steady deterioration of EMA return estimates. Among live games ending with an even-numbered actor, fresh wins fell from 931/11,601 to 759/11,677 across the two 512-update windows around v20570. For odd actors they fell from 928/11,047 to 797/11,388. A game can span several updates. These counts distinguish game endings only.

## Fixed-trajectory test of the bootstrap

Use the last scheduled save and the last manual checkpoint before the CPU benchmark. The behavior and learner models are v21119 and v21120 in the first test, then v21160 and v21161. This includes both directions of the odd/even comparison. Both tests retain the fast17 host, `schema13_tokens7.dll`, v19926 campfire rule, seeded act list, no elite bonus, gamma 1 and lambda 0.95.

For each pair, [critic_targets.py](../../../experiments/silent_online/public_ppo/critic_targets.py) collects 24,576 fresh decisions from the older policy in a private CPU actor. Two persistent lanes supply twelve blocks each, with 1,024 decisions per block. The experiment uses a separate seed prefix, no replay and no optimizer. It preserves the training horizon and decision count. The two lanes and the fresh-only sample differ from the live mix.

1. Reproduce the behavior scores and action log probabilities. Verify actual successor values across every nonterminal cut. Play through the outcome of every sampled game, including games unfinished in the last block.
2. Keep the trajectories, commands, rewards and behavior probabilities fixed. Recompute the same two GAE clocks using the behavior critic, the learner critic, their midpoint and the learner's EMA. The midpoint averages predictions in value units. It is not a weight average.
3. For each state, let `x` be the behavior prediction minus the learner prediction and `y` the corresponding difference in return targets. Report `sum(x*y) / sum(x*x)` as the primary diagnostic, with a second calculation after removing both means. A coefficient near one indicates that a change in predictions leads to a similar change in targets along that direction. This describes the targets before any fitting.
4. Compare target errors against actual remaining returns. Report how often the standardized advantage changes sign on multi-action menus. Resample whole game seeds 10,000 times for the paired change in target squared error. The same seeds can appear in both tests. Report each pair separately.

Using the learner's own predictions in a target may mechanically reduce the pre-fit discrepancy. Measure the error against actual outcomes as a separate check. This comparison does not update a network or establish a change in win rate. Do not select training settings from the smallest pre-fit error.

## What survives into a training target?

The [first capture](../../evidence/critic-targets-v21119.json) contained 51 distinct fresh games and the [second](../../evidence/critic-targets-v21160.json) contained 47. All 47 seeds in the second appear in the first. Each capture had 24 nonterminal horizon cuts and no caps. Replaying the stored observations reproduced the sampled log probabilities exactly. The largest absolute value error was 1.2 × 10⁻⁷.

| Behavior → learner | Combat prediction gap | Combat target gap | Combat projection | Centered | Macro projection | Continuation projection |
|---|---:|---:|---:|---:|---:|---:|
| v21119 → v21120 | −0.373 | −0.369 | 0.973 | 0.923 | 0.745 | 0.903 |
| v21160 → v21161 | +0.417 | +0.411 | 0.968 | 0.894 | 0.729 | 0.951 |

These are before-fit measurements. A large projection in both directions establishes a path through which alternating estimates can persist. The projection is a regression coefficient. It does not measure variance explained or the effect of an optimizer step.

The [signal decomposition](../../evidence/critic-signal-v21160.json) assigns every nonterminal bootstrap to one of three sources. Set rewards to zero and propagate the difference in estimates from one source at a time through the same two GAE clocks. The three components reproduced every observed target difference to within 8 × 10⁻⁷.

| Behavior | Later combat states | First macro state after combat | Rollout cut | Total combat projection |
|---|---:|---:|---:|---:|
| v21119 | 0.4663 | 0.4936 | 0.0127 | 0.9726 |
| v21160 | 0.4677 | 0.4904 | 0.0099 | 0.9681 |

The first non-combat state after a combat action supplied about half of the projected difference in combat targets. Updating only those 658 and 652 estimates (2.68% and 2.65% of decisions) reproduced the combat and continuation targets of updating **all** in-batch macro states exactly. The macro targets differ between those alternatives. Both preserve the actor's original horizon-end bootstraps.

### Effects on policy training

The likelihood ratio always uses the sampled policy in the denominator and the unmodified learner in the numerator. In the first capture 4,874/19,345 sampled multi-action combat choices were outside the interval [0.8, 1.2]. The positive or negative sign of the advantage put 2,497 of those on the flat part of the PPO surrogate. In the second capture these counts were 2,492/19,159 and 1,248. The derivative of the sampled objective with respect to the chosen log probability is zero on this flat part. Other terms of the loss still contribute. The counts apply before the first optimizer step only.

| Replace the estimates used in GAE | Sign changes, v21119 | Share of original magnitude | Sign changes, v21160 | Share of original magnitude |
|---|---:|---:|---:|---:|
| Learner everywhere | 13.82% | 3.95% | 16.10% | 4.45% |
| Midpoint everywhere | 6.60% | 0.84% | 8.69% | 1.31% |
| Learner only on combat exits | 33.27% | 17.07% | 27.14% | 12.90% |

The denominator for magnitude is the sum of absolute standardized behavior advantages on multi-action combat menus. Counting sign changes alone gives small advantages disproportionate influence. The coefficient comparisons in the report concern individual log probabilities. They do not measure parameter gradients.

Replacing just the estimates after combat creates an inconsistency between the original in-combat estimates and the new continuation level. **Do not use this selective change directly for policy advantages.** Any critic-only trial should preserve the original behavior probabilities and the policy advantage array, and measure changes through shared parameters separately.

### Are the recalculated targets more accurate?

| Combat target | MSE vs realized return, v21119 | Change vs behavior, paired 95% interval | MSE vs realized return, v21160 | Change vs behavior, paired 95% interval |
|---|---:|---:|---:|---:|
| Behavior | 3.888 | Reference | 3.598 | Reference |
| Learner | 3.734 | −0.664 to +0.326 | 3.752 | −0.307 to +0.631 |
| Midpoint | 3.765 | −0.378 to +0.117 | 3.624 | −0.209 to +0.266 |
| Learner EMA | 3.715 | −0.471 to +0.106 | 3.553 | −0.254 to +0.167 |

Using learner values reduced the pre-fit discrepancy from 0.244 to 0.058 and from 0.224 to 0.042. The change in error against actual outcomes went in opposite directions. All six intervals above include zero. Each realization includes the rewards that helped form the target, so comparison with that realization alone cannot establish which critic is best. No win-rate gain follows from this experiment.

### [Next check on an independent batch](schema13-critic-refresh.md)

Estimate the change of value level across the batch from a small subset of states. Compare an additive offset and an affine fit with a full refresh, separately for combat values, macro values and combat continuations. Use the other lane's samples to fit each correction. Preselect 96 combat and 32 macro positions per lane without looking at outcomes. This budgets 256 additional scores per batch per reference model. Report prediction and target errors relative to a full refresh, residual projection, sign changes and error against actual returns. Keep the primary reference as the current learner and the EMA comparison exploratory.

Use v21292 and v21293 with a new seed prefix (21163) as a held-out check. Evaluate the affine correction by the fraction of target RMS difference left relative to the original behavior targets. Compare results with both development batches. Require an actual cost measurement, a controlled learning comparison and independent policy evaluation before changing live training.

## Reproduction on the training workstation

[critic_stability.py](../../../experiments/silent_online/public_ppo/critic_stability.py) requires a running Schema 13 training segment, existing local EMA archive, older combat fixture and the native CPU DLL. Use the private laboratory variables and frozen actor environment in the [win audit](schema13-win-trend.md#historical-reproduction). Keep each capture in a new directory. A new measurement observes the next publications. Reuse an existing capture to audit the original sequence.

```powershell
$cf = "$lab/critic-src"
if (-not (Test-Path -LiteralPath $cf)) {
    New-Item -ItemType Directory -Path $cf | Out-Null
}
foreach ($name in 'critic_stability.py','critic_outcomes.py','critic_targets.py','frozen_win_audit.py','win_trend.py') {
    if (-not (Test-Path -LiteralPath "$cf/$name")) {
        Copy-Item -LiteralPath "$p/$name" -Destination "$cf/$name"
    }
}
py -3.14 -B "$cf/critic_stability.py" "$lab/critic-next" --collect 65
py -3.14 -B "$p/critic_stability.py" "$lab/critic-next" --report "$lab/critic-next.json"
py -3.14 -B "$cf/critic_outcomes.py" "$lab/critic-outcomes.json" "$lab/checkpoints"
```

The private checkpoint directory must contain the four archived raw models in REG-01 and both adjacent pairs above. Original weights can be pruned from the training directory. The scripts validate their hashes against the publication and behavior logs. The target comparison runs a CPU actor. Keep it out of maintenance and throughput benchmarks.

```powershell
$env:PUBLIC_TRAIN_SEED = '21162'
$env:PUBLIC_HORIZON = '1024'
$env:PUBLIC_GAMMA = '1.0'
foreach ($v in 21119,21160) {
    py -3.14 -B "$cf/critic_targets.py" "$lab/targets-$v" --behavior $v --checkpoints "$lab/checkpoints" --min-gib 5.75
    py -3.14 -B "$p/critic_targets.py" "$lab/targets-$v" --report "$lab/targets-$v.json"
}
py -3.14 -B "$p/critic_signal.py" "$lab/targets-21119" "$lab/targets-21160" --out "$lab/critic-signal.json"
py -3.14 -B -m pytest "$p/test_critic_stability.py" "$p/test_critic_targets.py" "$p/test_critic_outcomes.py" "$p/test_critic_signal.py" -q
```
