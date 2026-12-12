# Does the policy objective itself favor moving back?

This retrospective check was designed after observing the first private 48-step update. It uses two complementary measurements. Both use the same fixed advantages as the original update.

## Objective on a mixture of probabilities

On each saved state define a path between the learner's action probabilities and the actor's probabilities. For a fraction `t` from zero to one use `(1−t)π_learner + tπ_actor`. This is a valid distribution at each state and the selected-action likelihood ratio becomes `r(t) = (1−t)r + t`, with `r = π_learner / π_actor`. The two policies share the legal menu. This construction needs only their probabilities for the sampled action. It involves no interpolation of network parameters.

With fixed standardized advantage `A`, the derivative at zero of the unclipped term is `(1−r)A`. Set this derivative to zero on exactly the rows muted by the PPO clip to get the derivative of the clipped term. Every muted row had a negative derivative along this path. This explains why clipping always shifts the slope toward the actor. The empirical questions are the size of that shift and whether it changes the preferred direction.

Each muted term becomes linear when the ratio reaches its nearest bound. The sum is piecewise linear and concave. [The calculation](../experiments/silent_online/public_ppo/policy_retrace.py) finds the maximum using the ordered breakpoints. It checks the source hashes and action counts against the [original policy audit](evidence/policy-lag-v21503.json). It also reports the range from omitting each individual game while keeping the original standardized advantages fixed. Those ranges measure sensitivity to one game at a time.

In [all four captures](evidence/policy-retrace-v21503.json) the clipped objective increased in the direction of the older policy for both domains. The derivative changed sign in four of the eight rows. The smallest clipped derivative remained positive after removing any single game. Slope and gain are in standardized objective units per non-forced decision. Gain is the clipped objective at the old actor minus its value at the learner.

| Actor | Domain | Actions | Slope without clip | Slope with clip | Actor share at maximum | Gain at actor |
|---|---|---:|---:|---:|---:|---:|
| v21119 | combat | 19,345 | 0.00093 | 0.02983 | 100.0% | 0.01765 |
| v21119 | macro | 2,740 | 0.00923 | 0.02605 | 100.0% | 0.01850 |
| v21160 | combat | 19,159 | 0.00104 | 0.01394 | 100.0% | 0.00743 |
| v21160 | macro | 2,646 | -0.00176 | 0.01876 | 82.2% | 0.01103 |
| v21292 | combat | 19,499 | 0.00399 | 0.03555 | 100.0% | 0.02240 |
| v21292 | macro | 2,647 | -0.00335 | 0.01374 | 73.3% | 0.00589 |
| v21503 | combat | 18,621 | -0.00278 | 0.04233 | 92.3% | 0.02557 |
| v21503 | macro | 3,096 | -0.00150 | 0.00517 | 58.0% | 0.00120 |

For example, the v21503 combat result changes from a small slope away from the earlier policy to a much larger slope toward it. Its maximum occurred at 92.3% actor probability and 7.7% learner probability. These are coefficients in a mixture of distributions. They do not measure games won or the fraction of weights reversed.

The direction is in probability space. No claim follows that a shared network can move in exactly this direction, that its total loss including entropy, value and auxiliary terms has the same slope, or that following it explains the loss of wins. The learner also starts with Adam momentum. Simulated trajectories, exploration and the state distribution would change with a different policy.

## Movement on fixed historical menus

For each action compare the signed change from the starting learner to the older actor with the signed change from the starting learner to the updated network. Count only the smaller magnitude when the signs agree. Overshoots get no extra credit. Sum over actions, halve and average over non-forced menus. The result equals `(D + U − R)/2` where D is the initial actor–learner total variation, U is the change from the learner and R is the remaining distance to the actor. All three are averages over the same menus. Dividing this result by D gives the fraction of the probability gap retraced. It differs from the signed value projection and the fraction of menu winners changed.

The [two-epoch probes](schema13-critic-update.md) fix 118 combat menus and 102 macro menus with at least two actions. The new comparison will use precisely these menus.

## Decision

Compare a separate reference with the unchanged control on the two [private updates](schema13-critic-update.md). Fix this decision before measuring the reference arm. Keep the existing actor data and order to distinguish a change to the clipping rule from a change to the policy collecting the games.

One possible control is to separate the policy that generated the actions from the policy used as the center of the clipping interval. [Hilton, Cobbe and Schulman, NeurIPS 2022, section 2](https://proceedings.neurips.cc/paper_files/paper/2022/file/6ceb6c2150bbf46fd75528a6cd6be793-Paper-Conference.pdf#page=3) derive this objective. For a fixed pre-update learner reference, use `r_prox = π_train / π_reference` inside the clipped surrogate and weight the entire term by `π_reference / π_actor`. Freeze both denominators and the weight. Dropping the outer factor would change the off-policy correction. The reference would be the current raw learner frozen at the start of the update, distinct from the evaluation EMA. The production objective remains unchanged.

## Matched reference trial

[The private implementation](../experiments/silent_online/public_ppo/critic_reference.py) uses the frozen learner log probabilities already captured for every selected action. It multiplies the standardized advantage by the positive reference-to-actor ratio after normalization. There is no second normalization. This places the correction on both sides of the clipped minimum and keeps the sign of each advantage. The original advantage vector and original actor probabilities are verified independently. Both copies use the original behavior targets for both critics.

- Compare the two observed directions v21292 → v21293 and v21503 → v21504. Start each pair at the later raw model and its saved Adam state. Preserve each pair's 24,576 decisions, 48 minibatches, learning rate, entropy, auxiliary losses, gradient clipping and FP32 settings from the earlier replay. No updated weights leave the worker.
- Require the control to match its earlier input hashes, all minibatch losses and gradient norms, all scheduled probes, exposure counts and the post-fit diagnostics. Stop on any discrepancy. Verify equal first forward passes and near-unit likelihood ratios for the new reference at that point.
- Use the share of the combat probability gap retraced at step 48 as the primary mechanism check. Check the same quantity outside combat. Compare total variation and KL from the initial learner, movement beyond the original direction, gradient norms, importance-weight tails, the value projection and how often the actor objective is muted.
- Favor a longer isolated test if retracing decreases in both combat panels without increasing the distance from the initial learner in either total variation or KL. Treat mixed outcomes as unresolved. Look for deterioration in macro decisions and unstable importance weights before proposing a training branch. A smaller update alone could simply suppress learning.
- The exposure report uses each arm's own reference and weighted advantage. The post-fit diagnostic uses the original actor for both arms. The sampled KL statistic relative to the changed reference uses actions drawn from a different distribution. Use exact full-menu KL on the fixed probes for the decision.

## Reproduction on the training workstation

Keep the [capture environment](schema13-critic-update.md#reproduction-on-the-training-workstation), source tree and private outputs of the two previous updates. Use the same frozen source files so the earlier hash checks succeed. The commands require the manual pause at v21618.

```powershell
py -3.14 -B "$p/policy_retrace.py" --captures $lab
py -3.14 -B "$p/policy_retrace.py" "$lab/paired-update-21293.json" "$lab/paired-update-21504.json"
foreach ($name in 'critic_reference.py','policy_retrace.py') {
    Copy-Item -LiteralPath "$p/$name" -Destination "$cf/$name"
}
foreach ($v in 21292,21503) {
    $env:PUBLIC_TRAIN_SEED = if ($v -eq 21292) { '21163' } else { '21164' }
    $g = $v + 1
    py -3.14 -B "$cf/critic_reference.py" $train --behavior $v --capture "$lab/targets-$v" --control "$lab/paired-update-$g.json" --python ".venv/cpu/Scripts/python.exe" --min-gib 5.5 --out "$lab/paired-reference-$g.json"
    if ($LASTEXITCODE -ne 0) { throw "Inspect v$g" }
}
.venv/cpu/Scripts/python.exe -B -m pytest "$p/test_policy_retrace.py" "$p/test_critic_reference.py" -q
```
