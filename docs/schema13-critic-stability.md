# REG-02 · Is the value estimate alternating between updates?

The [fresh win audit](schema13-win-trend.md) motivated a check on the critic. On updates with diagnostics, the learner's mean squared prediction error before fitting a batch rose while the error after fitting it fell. The targets come from generalized advantage estimation (GAE). Both the sampled states and their targets change between batches. These training errors alone cannot establish overfitting.

## Why test consecutive weights?

On a rollout with a one-generation lag, update `t` starts with weights `t` and uses data collected by `t-1` to fit `t+1`. The current code computes [the return targets](../experiments/silent_online/public_ppo/ppo_learner.py) from the values stored by those actors. [Combat and macro GAE](../experiments/silent_online/public_ppo/schema10_credit.py) bootstrap in part from these predictions. Thus the model producing targets and the model published from those targets are **two generations apart**. The actor probabilities remain the behavior probabilities in the PPO ratio.

This creates a possible route for two interleaved sets of estimates to persist. A disturbance can also affect the policy through shared parameters. There are several alternative explanations, including optimizer dynamics and noise in the batches. The endpoint comparison in REG-01 uses four even-numbered checkpoints, so it cannot identify a systematic odd/even effect.

## Measurement

A plumbing check on v21130–21132 found a large first change and a much smaller second difference on a fixed set of states. It motivated a separate 65-publication series. The primary check compares the root mean squared (RMS) change in value over one and two updates, reported separately for combat and macro states. Also report the RMS after subtracting the mean change across states at each step. This separates common changes in the value level from changes in relative estimates.

- Use the first uninterrupted sequence of 65 publications after the throughput benchmark. Abort on a gap, segment boundary, insufficient memory, or main-run maintenance. Retain the incomplete series separately.
- Use the same 128 macro positions from v18583 and 128 combat positions from v16916 for every publication. The held-out states are a diagnostic sample of prior play. They do not represent the current state distribution.
- Verify all 256 archived macro EMA estimates before subsampling. Check the combat fixture digest before deserialization. Read each model into memory with Windows delete sharing enabled, check the publication hash, and score it on CPU. Record both raw and EMA estimates. The EMA is a smoothed reference.
- For menus with a real choice, report the mean total variation distance between action distributions and how often the top choice changes. Include forced menus for value analysis only.
- Check every update against the learner log, including the actual behavior hash two publications earlier. Count reversals of direction across 63 adjacent pairs of changes. Calculate the fraction of variation within states explained by separate means for even and odd publications. Serial correlation makes a test that treats the observations as independent inappropriate.

A high even/odd difference in values would justify a controlled check of the target computation. A causal claim about wins requires separate training forks and fresh matched games. This measurement makes no change to the trainer, actor, reward or evaluation rules.

## Reproduction on the training workstation

[critic_stability.py](../experiments/silent_online/public_ppo/critic_stability.py) requires a running Schema 13 training segment, existing local EMA archive, older combat fixture and the native CPU DLL. Use the private laboratory variables and frozen actor environment in the [win audit](schema13-win-trend.md#historical-reproduction). Keep each capture in a new directory. A new measurement observes the next publications. Reuse an existing capture to audit the original sequence.

```powershell
$probe = "$lab/critic_stability.py"
if (-not (Test-Path -LiteralPath $probe)) {
    Copy-Item -LiteralPath "$p/critic_stability.py" -Destination $probe
}
py -3.14 -B $probe "$lab/critic-next" --collect 65
py -3.14 -B "$p/critic_stability.py" "$lab/critic-next" --report "$lab/critic-next.json"
py -3.14 -B -m pytest "$p/test_critic_stability.py" -q
```
