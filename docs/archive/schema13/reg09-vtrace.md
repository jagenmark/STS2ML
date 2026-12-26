# REG-09 · V-trace for both Schema 13 critics

**Private, off by default.** Use this only if value reversal persists after [REG-07](private-learning.md#what-accumulation-changes). No historical comparison, training, engine, GPU test or change to the live run has been made for REG-09. See [the operating record](../../windows-workstation.md#run-settings) for live settings.

## What changes

The [source builder](../../../scripts/archive/schema13/reg09.py) prepares separate copies of the learner. It checks the reviewed actor, credit, learner, supervisor and segment sources, records SHA-256 hashes for the copy and refuses an occupied trial name.

| Arm | Critic inputs |
|---|---|
| `gae` (default) | Original learner with actor values and split GAE |
| `refresh` | Frozen learner values on the sampled rows, actor bootstraps at cuts and all importance weights equal to one |
| `vtrace` | Same values and cut handling as refresh, with clipped learner-to-actor action ratios |

Compare V-trace with refresh to isolate weighting. Comparing V-trace with GAE also changes the predictions used for the targets. The refresh control here keeps the cut tails fixed, unlike a [full refresh](schema13-critic-update.md) with additional successor observations.

Both experimental arms perform a full unshuffled, gradient-free forward pass before the first minibatch, even when diagnostics are disabled. They replace only the two critic labels before HL-Gauss encoding and reuse them for both epochs. The existing [split GAE](../../../experiments/silent_online/public_ppo/schema10_credit.py) still supplies PPO advantages and their domain normalization. Actions, old log probabilities, rewards, clipping, entropy, auxiliary supervision, replay selection and optimizer schedule are unchanged. Shared gradients can still move the policy differently after an update.

## Two decision clocks

The [estimator](../../../scripts/archive/schema13/reg09_vtrace.py) adapts [V-trace](https://proceedings.mlr.press/v80/espeholt18a.html) to the existing reward intervals. For each sampled action let `d = log π_learner − log π_actor`. Both residual weight `ρ` and trace weight `c` use `exp(min(d, log cap))` with caps of one. Reject nonfinite or positive log probabilities, malformed links and nonfinite targets. Underflow to zero stops propagation. Compute the sums in float64 and deliver float32 labels.

* **Combat value.** Add `ρ × (reward + γ × next_value − value)` to the correction from later combat actions weighted by `γλc`. When combat ends, bootstrap from the next macro value and stop the combat trace.
* **Macro value.** Follow all actions, including intervening combat. Use the macro head in the residual. On entry into another combat row the discount is one and the next correction has weight `c`. On entry into a macro row use discount `γ` and weight `γλc`. This charges the macro discount once per interval. A combat action with low probability under the learner can attenuate an earlier macro correction.
* **Macro continuation on combat rows.** Apply the macro recurrence only through the remaining interval. Include the discounted next macro prediction and exclude its subsequent correction. This label is masked outside combat.

Add each correction to its corresponding current prediction. At unit ratios the result matches split GAE calculated with those same predictions and tails, up to rounding.

Every cut clears all three accumulators. Death, victory and step limits use zero bootstrap. The actor has already applied the step penalty. A survived encounter or other nonterminal cut keeps the recorded successor values, including the undiscounted macro continuation inside a fight. A cut never borrows the next stored row, even on the same seed. A linked row must agree on lane, seed, consecutive episode step, origin and successor domain. Fresh, seed, encounter and practice rows use the behavior probability of the command actually sampled on that visit. This corrects action probabilities only. It cannot correct which saves or seeds entered replay.

## CPU verification

Run from the repository root outside timing windows with the CPU PyTorch environment.

```powershell
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.venv/cpu/Scripts/python.exe -B -m pytest scripts/test_reg09.py -q -p no:cacheprovider
```

On 12 December 2026 all 22 [tests](../../../scripts/archive/schema13/test_reg09.py) passed. The 21 tests independent of PyTorch also passed on CPython 3.14. These include an independent forward sum, parity with split GAE, replay boundaries, step penalties, terminal combat, extreme ratios, invalid data, a synthetic report and temporary source staging. The model check fed 24 synthetic choices through the copied learner's real preparation, CPU Schema 13 forward pass and Gaussian encoding. It compared all three arms before any optimizer step. PPO inputs agreed exactly. No measured claim about reversal, speed or playing strength follows from these checks.

## Conditional saved-data screen

First confirm that REG-07 leaves material reversal. The proposed budget is one single-threaded CPU pass per existing capture, no new collection. The [report](../../../scripts/archive/schema13/reg09_report.py) checks the local manifests and array hashes against the [v21292](../../evidence/critic-targets-v21292.json) and [v21503](../../evidence/critic-targets-v21503.json) receipts. Each holds 24,576 fresh decisions with completed outcomes. Both local directories were present at handoff. The reports below have **not** been run.

```powershell
$lab = 'artifacts/schema13-pilots/run-trend-v205xx'
py -3.14 -B scripts/reg09_report.py "$lab/targets-21292"
py -3.14 -B scripts/reg09_report.py "$lab/targets-21503"
```

Check clipped and zero weights, target variance, RMS change and mean squared error against realized returns for combat, macro and continuation separately. Stop on any integrity or parity failure. Propose a separate private update test only if V-trace lowers combat return error relative to both controls on both captures without increasing macro or continuation error against refresh. Otherwise retain ordinary GAE and record the screen as negative or inconclusive. These historical returns follow the actor policy. They cannot establish accuracy under the current policy or replay, or show that an optimizer reverses less.

## Private preparation

The first command prints a plan. The optional loop writes only fresh private source trees and manifests.

```powershell
py -3.14 -B scripts/reg09.py --arm vtrace
foreach ($arm in 'gae','refresh','vtrace') {
    py -3.14 -B scripts/reg09.py --arm $arm --stage "trial-$arm"
}
```

Each copy supplies `reg09-runs/trial-<arm>/code/ppo_long.py` and accepts output only at its sibling `run` directory. Its segment and learner expect `run/train`. Optimizer saves mark the arm and reject a conflicting REG-09 arm or a marked REG-07 or REG-08 intervention. Keep private checkpoints separate from production. The builder neither starts workers nor copies a checkpoint. Future training needs separate approval, a matched initial boundary and a prespecified comparison of reversal, policy movement, replay behavior and cost. No launcher or schedule has been activated.

Inspect `reg09_vtrace` for the experimental arm, elapsed target preparation time, terminal and bootstrap counts, and per-origin weights. The additional forward can duplicate diagnostics. Actor predictions at nonterminal cuts can still be stale. Performance, end-to-end checkpoint recovery, GPU parity, actual replay and strength remain unverified.
