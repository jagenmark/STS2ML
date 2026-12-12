# One two-epoch update on each of two frozen PPO batches

[REG-02](schema13-critic-stability.md) found an alternating raw value and policy. Changing only the critic labels affected [one gradient step](schema13-critic-step.md). The question here is whether the effect persists after 48 steps, whether it changes the adjacent policy gap and whether a partial refresh captures the effect of a full one.

## Protocol

Use the original v21292 → v21293 capture and a new v21503 → v21504 capture with a separate game seed prefix. This reverses which parity plays and which parity fits the batch. The pairs differ in other ways. The two comparisons are checks of consistency, without estimating a causal parity effect. Both use a frozen two-lane actor and 12 consecutive blocks of 1,024 decisions per lane. Verify all 24,576 original choices and the training receipt for the behavior hash. Use the same frozen encoder, unmodified legal actions and fixed campfire rule as in [the earlier measurements](schema13-critic-refresh.md).

For each pair, start three independent CPU copies at the later raw model and its saved Adam state. Check the exact sequence of 48 index sets against the hash in the corresponding historical training log. The ordering applies to the private batch. The private trajectories differ from the original training trajectories.

| Arm | Value labels for both critic heads |
|---|---|
| Behavior | Original actor predictions and original bootstrap at every cut |
| Current | Recompute with the learner before fitting, including the first successor outside the batch |
| Local | Apply the most recent correction within each lane, measured at 32-step intervals, block and episode boundaries, and combat transitions. Retain the original bootstrap across block cuts |

Hold actions, rewards, old log probabilities and normalized advantages fixed across all three arms. Recompute the policy gradient on each arm's own parameters at every step. Only the critic labels differ as inputs. Use the standard clipped surrogate, entropy, value losses, inline auxiliary losses, global gradient clipping and learning rate. Accumulate FP32 gradients over groups of 16 with full-minibatch denominators. Each step corresponds to one batch of 1,024 decisions. All arms use two complete epochs.

No search, replay, delayed outcome backfill, pre-fight rows or EMA updates are included. An optional count of emitted outcome masks audits the actor data and stays outside the optimizer. This test measures one update conditional on a specific batch and the existing Adam state. No model file is written. Nothing is sent to the live actor.

## How to read the measurements

On the same [256 historical probes](schema13-critic-timeline.md) for all arms, measure progress toward the actor along the vector from the learner to the actor. A projection of 1 reproduces the component of the old predictions along the initial gap. Zero means no movement in that direction. Also inspect absolute RMS distances, since a model can move in an unrelated direction.

The primary checks at step 48 are the value projection onto the actor gap, the policy distance from the initial learner and the policy distance from the old actor. Assess full and local updates against the same control. A method that keeps the model close to its initial policy may still have a large gap to its data source. Compare both combat and non-combat decisions. Inspect intermediate probes to see how quickly the effects arise.

Re-score the original training rows only after the fit. Report sampled KL, ratios outside the PPO interval, gradients muted by objective clipping, the fraction of advantage magnitude muted, mean surrogate and the error against realized returns. These are in-sample measures. Predictions on the historical probes use no outcomes. Neither measurement establishes that a policy wins more games. The [code](../experiments/silent_online/public_ppo/critic_update.py) contains no main-run integration.

### How much can the first minibatch tell us?

Use [the lag audit](../experiments/silent_online/public_ppo/policy_lag.py) on v21119, v21160, v21292 and v21503. Compare the known full private batch of 24,576 decisions with 512 random subsets of 1,024 decisions drawn without replacement within a subset. This is the sampling law of the first minibatch. Give the 95th percentile of the absolute error relative to that batch. The first three batches informed the design. Reserve the v21503 check for the other direction of the policy change. The subsets overlap and estimate sampling error only.

The value shift is the current learner prediction minus the actor prediction. Include forced actions for value statistics. Count just menus with more than one legal choice for policy statistics. Use the sampled action log ratio `d` to estimate KL with `exp(d) − 1 − d`. Report separately the fraction of likelihood ratios outside [0.8, 1.2] and the fraction where the clipped surrogate has zero derivative with respect to the chosen log probability. The latter requires positive advantage above 1.2 or negative advantage below 0.8. Entropy, the critic and auxiliary terms may still update the shared network.

During the private CPU updates record detached log probabilities and the exact FP32 ratios already calculated in each forward pass. Check that the first batch agrees across arms. Pool the scores at the moment of use separately over each epoch. Later minibatches see a changing policy. Their pooled exposure answers a different question from scoring the entire batch with the starting or ending weights. The live learner and diagnostic schedule remain unchanged.

### Sampling results

The [four private captures](evidence/policy-lag-v21503.json) show a larger signed value shift than the error from a single minibatch. Each cell gives the full-batch result and the 95th percentile of the absolute sampling error. Policy columns use percentages and errors in percentage points. Values use remaining reward units.

| Actor | Combat value shift | Macro value shift | Combat outside | Combat muted | Macro outside | Macro muted |
|---|---:|---:|---:|---:|---:|---:|
| v21119 | +0.373 ± 0.014 | +0.403 ± 0.030 | 25.20 ± 3.12 | 12.91 ± 2.34 | 12.63 ± 5.85 | 5.80 ± 4.54 |
| v21160 | −0.417 ± 0.013 | −0.463 ± 0.028 | 13.01 ± 2.30 | 6.51 ± 1.62 | 11.83 ± 5.52 | 5.86 ± 4.17 |
| v21292 | −0.306 ± 0.020 | −0.378 ± 0.058 | 22.17 ± 2.78 | 10.84 ± 2.12 | 8.65 ± 5.36 | 4.19 ± 3.60 |
| v21503 | +0.262 ± 0.018 | +0.311 ± 0.034 | 27.68 ± 2.98 | 14.21 ± 2.31 | 5.72 ± 4.04 | 2.75 ± 2.75 |

The [v21503 sample](evidence/critic-targets-v21503.json) contains 62 distinct new training seeds. All 24,576 decisions had exact actor value and log-probability agreement with the saved sample. No games hit a cap. The projection of the change in combat targets onto the original gap was 0.983. A full refresh reduced pre-fit MSE against the revised combat targets from 0.130 to 0.037. Its change in MSE against realized returns was +0.007 (paired interval −0.369 to +0.343). Better agreement with a changed target does not establish a better prediction of outcomes.

**Monitoring recommendation.** Observe the first shuffled minibatch of each update and retain the sign of the value difference by actor version. A moving mean across both parities can hide a two-cycle. Group successive observations by parity, also tracking the absolute RMS difference. Report counts for each domain and aggregate the rarer macro choices over several updates. One noisy KL estimate, especially in macro decisions, is insufficient for an automatic stop. A production integration would need separate parity and cost checks.

## Reproduction on the training workstation

Use the [frozen environment](schema13-win-trend.md#historical-reproduction) through `DOTNET_TieredCompilation` in the second block, the private v21292 capture and the saved raw checkpoint and optimizer pairs. Use a new directory for the study source. The program requires the v21618 user pause and a CPU-only PyTorch installation. It rechecks headroom between blocks and optimizer steps. Allow a single low-priority worker per comparison and run outside exclusive benchmark windows.

```powershell
$train = 'artifacts/public-ppo-schema13-v114-main/train'
$cf = "$lab/update-src"
New-Item -ItemType Directory -Path $cf | Out-Null
foreach ($name in 'critic_update.py','policy_lag.py','critic_step.py','critic_targets.py','critic_stability.py','critic_refresh.py','critic_signal.py','boss_switch.py','draft_trial.py','frozen_win_audit.py','win_trend.py') {
    Copy-Item -LiteralPath "$p/$name" -Destination "$cf/$name"
}
$env:PUBLIC_HORIZON = '1024'
$env:PUBLIC_GAMMA = '1.0'
$env:PUBLIC_TRAIN_SEED = '21163'
py -3.14 -B "$cf/critic_update.py" $train --behavior 21292 --capture "$lab/targets-21292" --python ".venv/cpu/Scripts/python.exe" --out "$lab/paired-update-21293.json" --min-gib 5.5 --aux-out "$lab/aux-counts-21292.json"
$env:PUBLIC_TRAIN_SEED = '21164'
py -3.14 -B "$cf/critic_targets.py" "$lab/targets-21503" --behavior 21503 --checkpoints $train --min-gib 5.5 --paused-at 21618
py -3.14 -B "$cf/critic_update.py" $train --behavior 21503 --capture "$lab/targets-21503" --python ".venv/cpu/Scripts/python.exe" --out "$lab/paired-update-21504.json" --min-gib 5.5
py -3.14 -B "$p/policy_lag.py" $lab --out "$lab/lag-sample.json"
.venv/cpu/Scripts/python.exe -B -m pytest "$p/test_critic_step.py" "$p/test_critic_update.py" "$p/test_policy_lag.py" -q
```

All JSON outputs require new file names. If a separate count of masks already exists after successful collection, omit the optional `--aux-out` on retry. A missing publication or policy mismatch invalidates the run.
