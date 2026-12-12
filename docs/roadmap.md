# Research roadmap

[Experiment register](experiments/README.md) · [Evaluation rules](evaluation.md) · [Live configuration](../AGENTS.md#active-main-run)

## Review of 12 December 2026

**Additional offline work.** RL-01 passed the private two-boss restore check, EI-02 prepares the advice bridge, [ARCH-10](mechanic_audit.md) keeps the intent prototype offline pending independent evidence of actionable differences and [RL-04](regression_watch.md) stays offline. The frozen rule could score no full-win comparison in three separate archives. Reopen only with eligible controls and a separately verified decline. Only small CPU checks and saved evidence are in scope. Require repeatable fixture results before any live trial. Leave uncertain findings open. No automatic intervention or change to the blind evaluation is authorized.

**Isolated implementation work.** RL-05 covers prototype work. Use small CPU fixtures and dry runs only. Reject a prototype that fails its control or integrity checks. Leave inconclusive candidates isolated. The [register](experiments/README.md) tracks each next decision. Training, game simulations and sustained benchmarks require separate scheduling.

**Keep research proposals separate from scheduled work.** The [Schema 14 design](schema14_design.md) and [AlphaDefect comparison](alphadefect-comparison.md) inform future choices. Neither opens a training branch. Select the next change only when the [backlog](ideas.md#how-to-turn-an-idea-into-a-decision) identifies an outcome that would justify its cost. Record the decision and any evidence that would reopen it in the [register](experiments/README.md).

**Main training paused at v21618.** Preserve the [manual pause](../AGENTS.md#active-main-run). The [frozen comparison](schema13-checkpoint-comparison.md#decision) supports a separate decision about the next experiment. Continue isolated performance studies separately. No restart has been approved.

**Private experiment storage.** Use the [DISK-01 budget](windows-workstation.md#plan-a-private-job) for temporary hosts, engine logs and overlapping disk shards as well as retained files. Recheck each volume before separate trials. The observer remains manual.

**Checkpoint recovery.** Keep scheduled pruning disabled. Use [CKPT-01](schema13-checkpoint-retention.md) to distinguish complete lagged points from branches requiring migration or new data. Review [both proposed monitor edits](schema13-checkpoint-retention.md#proposed-monitor-edits) together. The offline checks passed. Require a private demonstration of safe STOP ownership and at most one start before unattended operation.

**Where did the player lose wins?** The 1,024-update comparison in [REG-01](schema13-win-trend.md) showed a 1.80-point decline. Both raw pairs lost wins under the same runtime. In the [Act 3 comparison](schema13-boss-crossover.md#swapping-combat-policies), the estimated 1.56-point EMA gap followed play outside both bosses. [Upgrade probability](schema13-boss-crossover.md#changes-in-expected-choices) fell 12.34 points at fixed menus. Prioritize a controlled test of earlier decisions over attributing the loss to the last fights. A change to card choices alone recovered one net win on a different 192-seed panel.

**Keep v18583 as the strength benchmark.** On [the same 2,048 seeds](schema13-checkpoint-comparison.md#results-at-the-pause) it won 75 more games than v21618 with EMA and 60 more with raw weights. The newer player leads after Act 1 and trails after Act 2 in both comparisons. A trial from v18583 needs a matched migration control. The [private restore checks](schema13-resume-readiness.md) favor v21618 for isolating the PPO change with the original policy lag and replay history.

**Check the training signal.** [REG-02](schema13-critic-stability.md) confirmed alternating raw predictions and measured their influence on bootstrap targets in both directions. The [later pairs](schema13-critic-timeline.md) show that the size of the policy gap matters separately. In [both full private updates](schema13-critic-update.md#two-complete-updates), replacing only value labels almost removed the combat value reversal while most of the policy reversal remained. Include both parities in future raw model selection. Require independent win evidence for any proposed intervention. The [sampled value differences](schema13-critic-update.md#sampling-results) were large compared with sampling error. Validate the cost and numerical parity of a separate logging trial.

**Private strength comparison complete.** [Matching the starting EMA](schema13-ppo-start.md) showed 250 wins on the same seeds. Both one-hour endpoints improved. [Fresh wins](schema13-ppo-start.md#timing-and-persistence) exceeded the weak main baseline in all five full windows. Persistence beyond the hour is unknown. [REG-05](schema13-ema-v22016.md) found 472 wins at update 398 of ordinary PPO (+5.42 points versus the start, paired 95% interval [+4.32, +6.49]). Prioritize independent replication on fresh seeds over checkpoint selection. Keep the manual pause. The [fixed-time trial](schema13-ppo-strength.md#result-after-one-hour-per-arm) preserved the original critic and changed the PPO clip reference. A won 446/4,096 and B won 465/4,096. B minus A was +0.46 percentage points (paired 95% interval [−0.68, +1.64]). The interval includes zero. Retain the original objective. Reopen only if independent evidence or a more precise design justifies another training comparison.

**Check auxiliary supervision separately.** [AUX-01](schema13-aux-coverage.md#actor-validation-at-v21292) matched all 12 actor block totals at v21292. Reserve a separate window for the complete gradient trace with delayed and pre-fight examples. Keep the REG-02 optimizer comparison unchanged.

**Keep the existing macro trace.** [REG-03](credit_trial.md) closed after both reserved panels missed the error and variance criteria for lambda 0.99. Skip the optimizer and strength trials. Reopen for a candidate that limits variance on new game seeds.

**Test rest-site decisions separately.** [REG-06](schema13-campfire-swap.md) compares the paused and recovered EMA menu policies on the REG-04 seeds. Restore all control checks before interpreting a swap. Keep upgrade card selection with the recipient.

**Verify campfire replay before estimating preferences.** [RL-05](counterfactual.md) passed synthetic checks. Schedule the two-seed engine check separately. Confirm the selected upgrade and unchanged source replay before a held-out comparison. Keep all branches outside PPO.

**Defer the native deck port.** [ARCH-09](schema14_deck.md#historical-continuations) closed after verifying 24 historical roots. One repeated loss was confined to a single seed. Reopen only on repeated mistakes across independent offers with the current continuation player. Check presentation effects separately.

**Performance handoff.** PERF-01 closed the optimization search. The [PERF-04 launcher](perf04.md) passed fixture checks. Keep the ordinary PPO objective in both arms. The user approved one isolated [sustained verification](performance-v21618.md#perf-04-follow-up-before-activation) on 13 December at 01:30 CET. The [overnight review](perf04.md#overnight-handoff) may continue from v21618 after verified completion. Retain the saved settings on mixed results. PERF-02 reopened for [two isolated checks](pimc-teacher-fast18b.md) only. Verify a separate fast18b teacher and finish the private iterator comparison. Keep all defaults unchanged.

**Next proposed training experiment — targeted combat practice (RL-01).** The [native restore check](combat_practice.md#native-restore-results) reproduced both fixture victories and all 55 commands on two independent saved starts. Seek separate approval to compare zero and three reserved lanes on private v21618 copies with uniform selection and unchanged rewards. Measure encounter share, fresh macro loss and speed before changing selection. Require search-free wins on independent seeds in a later strength trial. Keep easy-fight skipping separate.

**Revisit fixed action offsets first.** The [pilot review](action-priors.md) supports frozen diagnostics following the separate PPO strength test. Separate changing a trained policy at inference from learning without the offsets. Test the position penalty first with action-type offsets fixed. Keep the remaining pilots in the register. The staged migration is ready for review now that the stability investigation is complete. Both stages remain off.

**Expert Iteration depends on advice quality and freshness.** Retain FIFO. In the [changing-policy replay](ei-shadow.md), priority shortened the wait but trailed random admission on locked checks at equal proposal budgets. Any separately authorized concurrent shadow trial should include a random control, independent safety reviews and a teacher-off baseline. Keep EI-02 disabled pending verified yield per lost training hour. Any later isolated training trial must compare unaided wins.

**Next diagnostic window.** Inspect large selections and pair continuations for ARCH-03 before testing combat action types in ARCH-02. Measure EMA-01 sampling noise separately. Keep training changes behind the stability review.

**Combat stalls.** [BUG-02](schema13-combat-stall.md#losing-the-last-attack-against-spectral-knight) identified three missed combat wins in five capped games. Check legal lethal actions against encoded previews on independent boards before considering any intervention. Leave the decision cap and legal actions unchanged.

Beyond Smith, prioritize the [ARCH-08 Elite junctions](schema13-strategy-recovery.md) for a future paired continuation test. Only this preference passed the fixed screen across both arms. Check survival and full wins on new seeds with controls for HP and stable choices. The [earlier skip result](schema13-strategy-history.md) weakened on more offers. Verify specific card and shop shifts independently before spending simulation time on them. Keep rewards unchanged.

## When to close a performance track

These are project review criteria. They do not stop or restart any process.

1. For each track, agree on the baseline, workload and minimum meaningful gain before measuring. Repeat under comparable load and record memory peaks and failed runs. Count a material optimization once, regardless of how many parameter sweeps it took.
2. Continue while a credible opportunity for a gain of at least 5% remains. After three successive substantial experiments below 2% each and no promising bottleneck, close that track. For intermediate results, compare expected time saved with benchmark time, lost training and maintenance cost. Review semantic changes separately.
3. **PERF-01** measures unique training decisions per wall-clock second including the learner. Report full and paced modes separately. Verify policy, data, precision, memory guards and restart behavior.
4. **PERF-02** measures simulated steps per second, complete searches per second and median and tail latency at fixed budget. Check identical roots, worlds, scores and actions. Report isolated and concurrent costs separately. Treat changed search decisions as a strength experiment.
5. Freeze the first completed track and draft its report immediately. Include before/after versions, machine load, protocols, sample size, uncertainty, costs, rejected changes, unresolved risks and a reopening trigger. Continue only the other track, in either order. When both close, publish a combined report linking both and update the register and history.

Reopen a closed track when a reproducible regression or a new bottleneck changes the expected payoff. The [combined review](performance-v21618.md) links the decisions, the [historical record](schema13-throughput-v19142.md) and conditions for new work.
