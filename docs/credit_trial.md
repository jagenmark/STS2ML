# REG-03 · Separate critic refresh from strategic credit

[REG-02](schema13-critic-update.md) showed that refreshing both value labels could reduce critic reversal while leaving much of the policy reversal intact. [AUX-01](schema13-aux-coverage.md) found that many early decisions miss their final outcome at rollout time. This offline experiment asks which macro decisions could receive a longer signal with each mechanism isolated.

## Decision and budget

Use [the saved run](../AGENTS.md#active-main-run) as the operational reference. The numerical baseline here is the [REG-02 split-clock calculation](../experiments/silent_online/public_ppo/critic_targets.py) on a frozen lane panel. Budget for this handoff is one CPU thread, a 16-row synthetic comparison, small unit tests and documentation checks. No simulator, optimizer, private capture, checkpoint or GPU work. Stop on any control mismatch, cross-episode leakage, incorrect emission block or change to frozen PPO inputs. Passing these checks permits offline analysis only.

The 12 December archive check has a separate budget of one pass per pinned capture on one low-priority CPU thread. No new collection or fitting. Use v21119 and v21160 for development. They share seeds. Reserve v21292 and v21503 for the two directions of policy lag, reported separately. These are historical panels already used for REG-02. Treat them as exploratory evidence. The candidate macro lambda is fixed at 0.99. Keep the existing REG-02 paired bootstrap with 10,000 whole-seed resamples, seed 21162 and percentile endpoints 2.5% and 97.5%. Use the existing minimum of two contributing seeds for a defined interval. Check all seed identities including open tails before scoring. Reject any overlap involving a reserved panel.

- Compare the trace with behavior on completed fresh macro rows lacking a direct label. This primary subset ends its original block before the outcome, so the trace cannot read the terminal return. Require an upper paired 95% bound below zero for the change in mean squared return error and a raw advantage variance ratio at most 1.25 in **both** reserved panels. The ratio is a proposed stability guard. Also require no increase in point error on Act 1 multi-action macro decisions. Empty groups, undefined variance or insufficient independent seeds are inconclusive. Keep control on any failure or inconclusive result.
- Treat direct and delayed blending as a coverage and integrity check. Mixing in an observed return mechanically improves agreement with that same return. A future test must fit separate disposable critics and score independent games, with equal updates and separate direct and delayed ablations. The current-critic arm is a reference for label displacement only.
- Passing the trace screen justifies proposing a frozen optimizer comparison with separate value-only and policy-only arms. Require a later equal-time paired strength test and independent confirmation before considering adoption. No run is authorized here.

## Fixture result on 12 December 2026

The [24 CPU tests](../experiments/silent_online/public_ppo/test_credit_trial.py) passed. The demo matched the REG-02 control exactly, with unchanged policy inputs in all four arms. Of nine macro rows, four had direct labels, three emitted later and two remained unknown. One unknown row repeated a floor and one belonged to an open game. A shorter block test emitted a delayed label in one lane while withholding another lane's pending outcome across two cuts. These fixtures verify the implementation only. The private capture comparison, optimizer effects and strength remain unmeasured.

## Reproduce

From the repository root with CPython 3.14, NumPy and pytest, check local timing and [storage](windows-workstation.md#experiment-storage) first. The comparison prints JSON to standard output.

```powershell
$p = "experiments/silent_online/public_ppo"
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
py -3.14 -B "$p/credit_trial_compare.py" --demo
py -3.14 -B -m pytest "$p/test_credit_trial.py" -q -p no:cacheprovider
```

Later, with a matching private REG-02 directory, replace `--demo` with `--capture <directory> --version 21292`. Supply the directory containing `shadow.npz`, `manifest.json` and `capture.json`. [The comparison](../experiments/silent_online/public_ppo/credit_trial_compare.py) uses the [AUX-01 loader and reconstruction](../experiments/silent_online/public_ppo/aux_coverage.py) to check hashes, protocol, episode continuity, rewards and observed eligibility. It rejects unsupported captures. It never collects missing data.

## What changes

[calculate](../experiments/silent_online/public_ppo/credit_trial.py) accepts lane-major arrays with the original reward, value, continuation, successor, action, log probability, domain and boundary fields. Supply origin, seed, episode step, interruption and step-limit flags explicitly. The paired clocks use gamma 1 and baseline lambda 0.95 as in the pinned captures. Input rewards already include any cap penalty. Each call changes at most one factor. No training module imports this API.

| Arm | Value labels | Policy inputs |
| --- | --- | --- |
| Default | Original FP32 advantages plus actor values and original combat continuation targets | Original actions, behavior log probabilities and advantages standardized separately over combat and macro rows |
| `refresh=True` | Both heads use [REG-02 targets](../experiments/silent_online/public_ppo/critic_targets.py) with the current pre-fit critic, including the final successor | Frozen |
| `macro_lambda` | Run [split_advantages](../experiments/silent_online/public_ppo/schema10_credit.py) again and retain only fresh macro advantages. All combat targets stay fixed | Frozen. A separate `trace_advantage` previews restandardization |
| `outcome_mix` | Interpolate eligible macro labels with the inclusive remaining reward at the specified fraction | Frozen, including earlier decisions with delayed outcomes |

The command compares separate calls. Use `--macro-lambda 0.95 --outcome-mix 0` to disable both strategic changes. The refresh comparison remains visible. The actor control uses explicit successor fields, including bootstraps at nonterminal cuts. The refresh arm requires contiguous scores shaped as lanes by steps plus one by three (value, continuation and log probability). It rejects interrupted nonterminal cuts where the following recorded state may be a reset.

Only completed fresh episodes supply returns. Follow ordinary horizon links within one lane, seed and episode sequence. A terminal cap, interruption, replay or open tail supplies no blended label. The win and floor masks gate availability. The numerical target uses rewards in value units, never the binary win flag. Direct rows change in their own block. The separate `delayed` arrays identify the original zero-based lane and step, the terminal block of emission and the blended target. They leave the source target untouched. An absent mask entry stays unknown even if the archive has a later realized return. The shadow panels omit decision type, so Act 1 multi-action results combine drafting, routing and other choices.

The report checks the control against REG-02 and shows drift by head, macro coverage and a hypothetical policy comparison on multi-action macro menus using [fixed likelihood ratios](../experiments/silent_online/public_ppo/critic_signal.py). The macro trace report groups the paired error bootstrap by game seed. It separates completed rows from unfinished tails. The standardized signal is calculated on the full panel, including forced rows, as in REG-02. A different trace can change normalization even for rows whose raw advantage stayed fixed.
