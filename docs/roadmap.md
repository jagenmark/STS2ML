# Research roadmap

[Experiment register](experiments/README.md) · [Evaluation rules](evaluation.md) · [Live configuration](../AGENTS.md#active-main-run)

## Review of 12 December 2026

**Keep research proposals separate from scheduled work.** The [Schema 14 design](schema14_design.md) and [AlphaDefect comparison](alphadefect-comparison.md) inform future choices. Neither opens a training branch. First resolve the PPO stability decision below. Select the next change only when the [backlog](ideas.md#how-to-turn-an-idea-into-a-decision) identifies an outcome that would justify its cost. Record the decision and any evidence that would reopen it in the [register](experiments/README.md).

**Main training paused at v21618.** Preserve the [manual pause](../AGENTS.md#active-main-run). Investigate the decline with frozen policies, including late bosses, arrival health, deck quality and critic stability. Continue isolated performance studies separately. Review the evidence and propose a restart point before seeking a new user decision.

**Checkpoint recovery.** Keep scheduled pruning disabled. Use [CKPT-01](schema13-checkpoint-retention.md) to distinguish complete lagged points from branches requiring migration or new data. Check space and coordinate the hourly watchdog's response to a failed storage check before unattended operation.

**Where did the player lose wins?** The 1,024-update comparison in [REG-01](schema13-win-trend.md) showed a 1.80-point decline. Both raw pairs lost wins under the same runtime. In the [Act 3 comparison](schema13-boss-crossover.md#swapping-combat-policies), the estimated 1.56-point EMA gap followed play outside both bosses. [Upgrade probability](schema13-boss-crossover.md#changes-in-expected-choices) fell 12.34 points at fixed menus. Prioritize a controlled test of earlier decisions over attributing the loss to the last fights. A change to card choices alone recovered one net win on a different 192-seed panel.

**Choose a candidate before proposing a restart.** Compare [raw and EMA snapshots](schema13-checkpoint-comparison.md) on identical seeds, including both final raw versions and the older v18583 snapshot. Keep the strength of the frozen players separate from the ability of a branch to keep learning. The [private restore checks](schema13-resume-readiness.md) qualify v21618 for a control with the original policy lag. Compare any older migrated start against its own aligned control.

**Check the training signal.** [REG-02](schema13-critic-stability.md) confirmed alternating raw predictions and measured their influence on bootstrap targets in both directions. The [later pairs](schema13-critic-timeline.md) show that the size of the policy gap matters separately. In [both full private updates](schema13-critic-update.md#two-complete-updates), replacing only value labels almost removed the combat value reversal while most of the policy reversal remained. Include both parities in future raw model selection. Require independent win evidence for any proposed intervention. The [sampled value differences](schema13-critic-update.md#sampling-results) were large compared with sampling error. Validate the cost and numerical parity of a separate logging trial.

**Decide on a private strength comparison.** The [fixed reference](schema13-ppo-reference.md#results-of-the-matched-reference-trial) retained two-step policy movement in [both timing orders](schema13-ppo-cost.md#stability-results) at a cost of 4.63% of decisions per second. The critic still reversed. Seek a separate decision on the [equal-time test](schema13-ppo-cost.md#decision-rule) with a single EMA endpoint on new paired seeds.

**Check auxiliary supervision separately.** [AUX-01](schema13-aux-coverage.md#actor-validation-at-v21292) matched all 12 actor block totals at v21292. Reserve a separate window for the complete gradient trace with delayed and pre-fight examples. Keep the REG-02 optimizer comparison unchanged.

**In parallel — finish performance work.** PERF-01 measures [collection and learning together](learner-overlap-v21618.md). PERF-02 measures [search throughput, CPU cost and latency](search-reuse-v21618.md) at a fixed budget. Review remaining engine and encoding time separately from the cost of search during training. Each has its own stopping decision. Leave room for the investigations above when reserving the machine.

**Next proposed training experiment — targeted combat practice (RL-01).** Compare today's mix with a small dedicated practice allocation. First measure the actual share of decisions and loss of full-run experience. Evaluate the unchanged policy without search on new seeds. Keep easy-fight skipping separate.

**Revisit fixed action offsets first.** The [pilot review](action-priors.md) supports frozen diagnostics while REG-01 and REG-02 run. Separate changing a trained policy at inference from learning without the offsets. Test the position penalty first with action-type offsets fixed. Keep the remaining pilots in the register. The staged migration is ready for review after the stability investigation. Both stages remain off.

**Expert Iteration depends on advice quality and freshness.** Measure EI-01 in shadow mode alongside training before EI-02 uses advice in an isolated branch. A fast search in isolation does not establish that the learner can use it in time.

**Next diagnostic window.** Inspect large selections and pair continuations for ARCH-03 before testing combat action types in ARCH-02. Measure EMA-01 sampling noise separately. Keep training changes behind the stability review.

On the [ARCH-08 panel](schema13-strategy-history.md) mean early skip probability rose from v19903 to v21618, but moved in opposite directions across the two REG-01 pairs. Test close Act 1–2 offers on independent menus with matched continuations and stable-choice controls. Check survival and wins before proposing policy changes.

## When to close a performance track

These are project review criteria. They do not stop or restart any process.

1. For each track, agree on the baseline, workload and minimum meaningful gain before measuring. Repeat under comparable load and record memory peaks and failed runs. Count a material optimization once, regardless of how many parameter sweeps it took.
2. Continue while a credible opportunity for a gain of at least 5% remains. After three successive substantial experiments below 2% each and no promising bottleneck, close that track. For intermediate results, compare expected time saved with benchmark time, lost training and maintenance cost. Review semantic changes separately.
3. **PERF-01** measures unique training decisions per wall-clock second including the learner. Report full and paced modes separately. Verify policy, data, precision, memory guards and restart behavior.
4. **PERF-02** measures simulated steps per second, complete searches per second and median and tail latency at fixed budget. Check identical roots, worlds, scores and actions. Report isolated and concurrent costs separately. Treat changed search decisions as a strength experiment.
5. Freeze the first completed track and draft its report immediately. Include before/after versions, machine load, protocols, sample size, uncertainty, costs, rejected changes, unresolved risks and a reopening trigger. Continue only the other track, in either order. When both close, publish a combined report linking both and update the register and history.

Reopen a closed track when a reproducible regression or a new bottleneck changes the expected payoff. The [measurement record](schema13-throughput-v19142.md) is interim.
