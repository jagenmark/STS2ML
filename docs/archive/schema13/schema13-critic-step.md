# What changes in a single Adam step when only critic targets change?

The [local refresh](schema13-critic-refresh.md#held-out-result) approximated the critic labels on the v21292 capture. A useful next test is whether those small label errors grow in the shared network. The [measured gradients and policy responses](../../evidence/critic-step-v21293.json) justify testing a whole two-epoch update offline. They do not establish an improvement in game outcomes.

## Fixed inputs

The CPU collector replayed the same 24,576 fresh decisions from the private v21292 capture. Every block matched its recorded actions, seeds, rewards, terminal and cut flags, current and next values and action log probabilities. One uniform sample of 1,024 decisions without replacement used seed 21618. A separate set of [256 older fixed boards](schema13-critic-stability.md) measured the network before and after the step.

All three arms used the same v21293 raw weights and independently reloaded the saved Adam state with 1,022,064 previous optimizer steps. They shared one set of gradients for the clipped PPO objective, entropy and on-trajectory auxiliary losses. The comparison excludes delayed auxiliary backfill and the pre-fight prediction task. Target changes apply to both distributional value losses. The actions, old log probabilities and normalized policy advantages never change.

The [CPU implementation](../../../experiments/silent_online/public_ppo/critic_step.py) accumulated gradients in groups of 16 with the denominators of the full minibatch. It clipped the summed gradient at 0.5 and used one Adam step at the saved learning rate of 0.00005. The maximum absolute disagreement between CPU Torch and the frozen actor on the selected learner scores was 0.000009. Outputs stayed in memory except for the aggregate JSON.

## Results

| Source of bootstrap values | Gradient norm before clipping | Scale from clipping | Combat value RMS change | Other value RMS change |
|---|---:|---:|---:|---:|
| Original actor | 3.803 | 0.131 | 0.00186 | 0.00247 |
| Current learner on all states | 0.799 | 0.626 | 0.00770 | 0.00700 |
| Current learner at local anchors | 0.778 | 0.643 | 0.00752 | 0.00664 |

Clipping scales the common policy gradient as well as the critic gradient. On this minibatch, the common contribution to the gradient entering Adam is multiplied by about 4.76 when refreshing all value labels relative to the original. Adam also uses saved moments, so this ratio cannot be read as a multiplier for the actual parameter update.

The local correction scored 1,609 of 24,576 decisions in the previous offline approximation test. Here the residual norm of its change in the shared critic gradient was **1.54%** of the change from a full refresh. Cosine similarity was 0.99994. This comparison excludes the final value output weights and bias. The corresponding residual in the change to action probabilities was 3.29% on combat menus and 7.04% elsewhere, using concatenated legal probabilities on menus with at least two choices.

The full refresh and control differed by an average total variation distance of 0.00106 on 118 non-forced combat decisions and 0.00042 on 102 other non-forced decisions. All three kept the top action on every probe after one step. The held-out mean projection of each value change on the gap toward the older actor was small and negative. The first step alone cannot tell us whether the final model will follow the actor after all 48 steps, or whether the lag explains the loss of wins.

The [next comparison](schema13-critic-update.md) follows all 48 steps of an update on each of two batches. It checks the gradient effect with both behavior parities, including the actual index permutations from each saved Adam state.

## Reproduction on the training workstation

Use the [frozen environment](schema13-win-trend.md#historical-reproduction) through `DOTNET_TieredCompilation` in the second block, together with the existing [v21292 private capture](schema13-critic-refresh.md#reproduction-on-the-training-workstation) and corresponding checkpoint pair. This requires the recorded v21618 manual pause and the original v21293 optimizer file. Use a new directory and output name. Keep the two game hosts and single-threaded CPU PyTorch process outside exclusive benchmark windows.

```powershell
$cf = "$lab/step-src"
New-Item -ItemType Directory -Path $cf | Out-Null
foreach ($name in 'critic_step.py','critic_targets.py','critic_stability.py','critic_refresh.py','critic_signal.py','boss_switch.py','draft_trial.py','frozen_win_audit.py','win_trend.py') {
    Copy-Item -LiteralPath "$p/$name" -Destination "$cf/$name"
}
$env:PUBLIC_TRAIN_SEED = '21163'
$env:PUBLIC_HORIZON = '1024'
$env:PUBLIC_GAMMA = '1.0'
py -3.14 -B "$cf/critic_step.py" "$lab/checkpoints" --capture "$lab/targets-21292" --python ".venv/cpu/Scripts/python.exe" --out "$lab/step.json" --min-gib 6
.venv/cpu/Scripts/python.exe -B -m pytest "$p/test_critic_step.py" -q
```
