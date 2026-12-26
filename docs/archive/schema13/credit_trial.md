# REG-03 · Separate critic refresh from strategic credit

[REG-02](schema13-critic-update.md) showed that refreshing both value labels could reduce critic reversal while leaving much of the policy reversal intact. [AUX-01](schema13-aux-coverage.md) found that many early decisions miss their final outcome at rollout time. This offline experiment asks which macro decisions could receive a longer signal with each mechanism isolated.

## Decision on 12 December 2026

**Keep the control. Close the 0.99 macro trace without an optimizer or training trial.** On each reserved panel the point estimate of mean squared error (MSE) fell by about 14% for decisions lacking a direct label. Both 95% intervals include zero. The variance of raw advantages more than doubled on each panel, exceeding the 1.25 limit. Both Act 1 checks passed. [Full results](../../evidence/credit-trial-v21503.json) include the control, refresh, trace and blend comparisons.

### Primary comparison

The unit of error is one completed fresh macro decision whose outcome arrived in a later 1,024-step block. The change is candidate minus control in squared reward units. Resampling keeps the paired decisions for each game together and weights the mean by the number of decisions in the resampled games. Variances are population variances of the raw advantages in this same subset, before standardization. The variance guard uses point estimates.

| Panel | Role | Rows / seeds | MSE 0.95 → 0.99 | Change [paired 95% interval] | Raw variance 0.95 → 0.99 | Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v21119 | Development | 1,028 / 22 | 7.259 → 6.563 | −0.696 [−1.471, −0.066] | 0.143 → 0.305 | 2.13 |
| v21160 | Development | 1,129 / 22 | 3.668 → 3.652 | −0.016 [−0.293, +0.246] | 0.126 → 0.254 | 2.01 |
| v21292 | Reserved | 1,147 / 22 | 2.300 → 1.964 | −0.335 [−0.902, +0.251] | 0.197 → 0.499 | **2.54** |
| v21503 | Reserved | 1,055 / 21 | 4.943 → 4.250 | −0.693 [−1.793, +0.034] | 0.092 → 0.271 | **2.94** |

Only 22 and 21 games contributed to the two primary reserved comparisons. The uncertainty reflects variation across those games, conditional on the archived policies. A longer game can contribute many rows. These estimates cannot establish an effect on learning or wins.

### Secondary checks

The Act 1 guard includes all completed multi-action macro choices in Act 1. On v21292 MSE fell from 1.725 to 0.947 over 1,280 choices on 51 seeds. On v21503 it fell from 1.920 to 1.360 over 1,564 choices on 60 seeds. Across **all** completed macro rows, the changes were −0.763 [−1.525, −0.274] and −0.598 [−1.072, −0.240]. These broader groups include same-block terminal rewards. A longer trace can use more of the realized return against which it is scored. This helps explain why the primary comparison excludes those rows.

| Panel | Starts / completed | Macro rows | Direct | Delayed | Completed without either label | Open | Current minus behavior macro value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v21119 | 51 / 49 | 3,823 | 2,718 | 448 | 580 | 77 | +0.403 |
| v21160 | 47 / 45 | 3,748 | 2,580 | 474 | 655 | 39 | −0.463 |
| v21292 | 53 / 51 | 3,707 | 2,508 | 487 | 660 | 52 | −0.378 |
| v21503 | 62 / 60 | 4,297 | 3,209 | 445 | 610 | 33 | +0.311 |

The primary group combines delayed rows and completed rows without either label. The JSON field `unknown` also includes open rows. With a 0.25 blend, every delayed target changed on both reserved panels. The earlier targets stayed fixed. Refreshing both critics moved the macro label by RMS 0.441 and 0.339 respectively. These are label displacements only.

### Independence and leakage checks

The [four pinned archives](schema13-critic-update.md#sampling-results) contain 98,304 decisions and 166 distinct seed strings across 213 starts. The development pair shared 47 seeds. All five other pairwise intersections were empty, including unfinished games. The audit verified unique episode starts, sequence continuity and the recorded game prefixes (21162 for development, 21163 and 21164 for the reserved panels). The [actor](../../../experiments/silent_online/public_ppo/ppo_timed.py) uses the prefix seed and game index for action sampling. These historical panels were used in REG-02 and share a training lineage. Disjoint game identifiers give no guarantee of independent training runs or a blind replication.

The control matched REG-02 exactly. All four arms kept actions, old log probabilities and standardized PPO advantages fixed. The trace received no outcome masks, stored returns or refreshed scores. Every macro advantage matched a second calculation isolated to its original block and the recorded successor predictions, over 96 lane blocks. A separate check linked each delayed target to its original row and terminal block. Open tails supplied no scored returns despite the extra follow-up in the archives. The first three panels also matched [AUX-01](../../evidence/aux-coverage-v21292.json) counts. Only v21292 has an independent [actor mask check](schema13-aux-coverage.md#actor-validation-at-v21292).

Reopen strategic credit if a separately specified approach can control variance on new seed panels. A value-only blend needs independent scoring after fitting. These data do not establish whether that alternative helps.

## Frozen decision rule and budget

Use [the saved run](../../windows-workstation.md#run-settings) as the operational reference. The numerical baseline here is the [REG-02 split-clock calculation](../../../experiments/silent_online/public_ppo/critic_targets.py) on a frozen lane panel. The first stage used one CPU thread, a 16-row synthetic comparison, small unit tests and documentation checks. Stop on any control mismatch, cross-episode leakage, incorrect emission block or change to frozen PPO inputs. Passing these checks permits offline analysis only.

The 12 December archive check has a separate budget of one pass per pinned capture on one low-priority CPU thread. No new collection or fitting. Use v21119 and v21160 for development. They share seeds. Reserve v21292 and v21503 for the two directions of policy lag, reported separately. These are historical panels already used for REG-02. Treat them as exploratory evidence. The candidate macro lambda is fixed at 0.99. Keep the existing REG-02 paired bootstrap with 10,000 whole-seed resamples, seed 21162 and percentile endpoints 2.5% and 97.5%. Use the existing minimum of two contributing seeds for a defined interval. Check all seed identities including open tails before scoring. Reject any overlap involving a reserved panel.

- Compare the trace with behavior on completed fresh macro rows lacking a direct label. This primary subset ends its original block before the outcome, so the trace cannot read the terminal return. Require an upper paired 95% bound below zero for the change in mean squared return error and a raw advantage variance ratio at most 1.25 in **both** reserved panels. The ratio is a proposed stability guard. Also require no increase in point error on Act 1 multi-action macro decisions. Empty groups, undefined variance or insufficient independent seeds are inconclusive. Keep control on any failure or inconclusive result.
- Treat direct and delayed blending as a coverage and integrity check. Mixing in an observed return mechanically improves agreement with that same return. A future test must fit separate disposable critics and score independent games, with equal updates and separate direct and delayed ablations. The current-critic arm is a reference for label displacement only.
- Passing the trace screen justifies proposing a frozen optimizer comparison with separate value-only and policy-only arms. Require a later equal-time paired strength test and independent confirmation before considering adoption. No run is authorized here.

## Implementation checks

The [original 24 CPU tests and archive checks](../../../experiments/silent_online/public_ppo/test_credit_trial.py) cover the separate arms. Of nine synthetic macro rows, four had direct labels, three emitted later and two remained unknown. One unknown row repeated a floor and one belonged to an open game. A shorter block test emitted a delayed label in one lane while withholding another lane's pending outcome across two cuts. Additional tests inject overlapping seeds, a leaked reward and incorrect emission timing. The aggregate test checks published counts, refresh distances, error changes, variance ratios and decisions without private files.

## Reproduce

From the repository root with CPython 3.14, NumPy and pytest, check local timing and [storage](../../windows-workstation.md#experiment-storage) first. Run at low CPU priority. The comparison prints JSON to standard output.

```powershell
$p = "experiments/silent_online/public_ppo"
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
py -3.14 -B "$p/credit_trial_compare.py" --demo
py -3.14 -B -m pytest "$p/test_credit_trial.py" "$p/test_critic_targets.py" "$p/test_critic_signal.py" "$p/test_aux_coverage.py" -q -p no:cacheprovider
```

On the workstation with all four private REG-02 captures, run the fixed screen once. Each `targets-<version>` subdirectory must contain `shadow.npz`, `manifest.json` and `capture.json`. [The comparison](../../../experiments/silent_online/public_ppo/credit_trial_compare.py) uses the [AUX-01 loader and reconstruction](../../../experiments/silent_online/public_ppo/aux_coverage.py) to check hashes, protocol, episode continuity, rewards and observed eligibility. It rejects unsupported captures and never collects missing data.

```powershell
$lab = "artifacts/schema13-pilots/run-trend-v205xx"
py -3.14 -B "$p/credit_trial_compare.py" --archive-root $lab
```

For single-panel diagnostics use `--capture "$lab/targets-21292" --version 21292` in place of `--archive-root $lab`. Only the four-panel command checks between-panel overlap and produces a decision.

## What changes

[calculate](../../../experiments/silent_online/public_ppo/credit_trial.py) accepts lane-major arrays with the original reward, value, continuation, successor, action, log probability, domain and boundary fields. Supply origin, seed, episode step, interruption and step-limit flags explicitly. The paired clocks use gamma 1 and baseline lambda 0.95 as in the pinned captures. Input rewards already include any cap penalty. Each call changes at most one factor. No training module imports this API.

| Arm | Value labels | Policy inputs |
| --- | --- | --- |
| Default | Original FP32 advantages plus actor values and original combat continuation targets | Original actions, behavior log probabilities and advantages standardized separately over combat and macro rows |
| `refresh=True` | Both heads use [REG-02 targets](../../../experiments/silent_online/public_ppo/critic_targets.py) with the current pre-fit critic, including the final successor | Frozen |
| `macro_lambda` | Run [split_advantages](../../../experiments/silent_online/public_ppo/schema10_credit.py) again and retain only fresh macro advantages. All combat targets stay fixed | Frozen. A separate `trace_advantage` previews restandardization |
| `outcome_mix` | Interpolate eligible macro labels with the inclusive remaining reward at the specified fraction | Frozen, including earlier decisions with delayed outcomes |

The command compares separate calls. In demo or single-panel mode use `--macro-lambda 0.95 --outcome-mix 0` to disable both strategic changes. The refresh comparison remains visible. The actor control uses explicit successor fields, including bootstraps at nonterminal cuts. The refresh arm requires contiguous scores shaped as lanes by steps plus one by three (value, continuation and log probability). It rejects interrupted nonterminal cuts where the following recorded state may be a reset.

Only completed fresh episodes supply returns. Follow ordinary horizon links within one lane, seed and episode sequence. A terminal cap, interruption, replay or open tail supplies no blended label. The win and floor masks gate availability. The numerical target uses rewards in value units, never the binary win flag. Direct rows change in their own block. The separate `delayed` arrays identify the original zero-based lane and step, the terminal block of emission and the blended target. They leave the source target untouched. An absent mask entry stays unknown even if the archive has a later realized return. The shadow panels omit decision type, so Act 1 multi-action results combine drafting, routing and other choices.

The report checks the control against REG-02 and shows drift by head, macro coverage and a hypothetical policy comparison on multi-action macro menus using [fixed likelihood ratios](../../../experiments/silent_online/public_ppo/critic_signal.py). The macro trace report groups the paired error bootstrap by game seed. It separates completed rows from unfinished tails. The standardized signal is calculated on the full panel, including forced rows, as in REG-02. A different trace can change normalization even for rows whose raw advantage stayed fixed.
