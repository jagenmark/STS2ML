# Research roadmap

[SCRATCH-01](evidence/scratch01.json) completed 512 updates (50.33M fresh decisions, 0 nonfinites) at **3,939 dec/s** (GPU-bound) with Hybrid NorMuon (`2e-4`), 8-row fine shuffling, `effective_rows=4096`, and 100% fresh games — surpassing S14's 200M scratch mark in 50M (**~3.7–4.0× sample efficiency**: 45–50M fresh Act 2 clear `9.88%` vs S14 `8.64%` at 190–200M; mean floor `25.09` vs `25.12`; first 2 fresh wins + `2/192` Block 1 greedy wins, `46/192` raw / `54/192` ema5m Act 3 entry at `v512`). Pending user decision to promote `SCRATCH-01` as the new S15 main run and port its improvements into `schema15/`.

[TRUNK-01 and TRUNK-02](evidence/trunk_ablation.json) closed at v51 on pass-6.pt under plain Adam and T=1.0 (TRUNK-01 critic detach: 82 raw / 101 EMA Block 1, 64/192 Safety strength_stop; TRUNK-02 split actors + detached critic + 8-row fine shuffling: 74 raw / 95 EMA Block 1, 77/192 Safety, 3,330/s). Independent CPU and RX 9070 XT GPU audits also cleared S15 PPO math and PERF-17 parity. Shared-trunk interference, critic gradients, and 512-row block shuffling are ruled out for pass-6 kickstart regression. Both legacy main runs remain paused.

[ADAM-01](evidence/adam01.json) closed at v256 with 64 raw and 89 EMA wins from 104/192. Both main runs remain paused.

[DISTILL-01](evidence/distill01/README.md) reduced mean validation KL by 8.67% from pass 6 to pass 10. [DISTILL-02](evidence/distill01/gameplay.md) found no clear gameplay improvement on Block 1. [KICK-03](evidence/kick03/README.md) stopped at v256 with 86 raw and 103 EMA wins from 100/192 at initialization. Neither paired change established improvement. Both main runs stay paused.

[CROSS-01](evidence/cross01/results.md) found losses from both raw domains on Block 1. [KICK-01](evidence/kick01/README.md) stopped at v256 after 72/192 raw wins. [KICK-02](evidence/kick02/README.md) finished at v256. Removing both bonuses improved sampled outcomes, with inconclusive greedy changes of +7 raw and −9 EMA wins. Both main runs stay paused.

[Phase 3 follow-up](evidence/phase3/progress.md) · The [matched boss study](evidence/phase3/boss-switch.md) stopped at 80/192. Check the first-fight lead on the remaining games before considering [single earlier choices](evidence/phase3/one-choice.md) or [saving a potion](evidence/phase3/boss-potions.md). Confirm transfer on untouched games before changing training. Track [REG-10](schema14-hl-gauss.md) win ranking and return calibration separately.

[AUX-02](schema14-aux234.md) and [ARCH-15](schema14-sequencing.md) share the v29488 transition. Mark the [removable curse feature](../experiments/silent_online/public_ppo/schema14_curses.py) separately from v29600 when comparing throughput, clipping, target coverage, fresh outcomes and paired greedy EMA panels. These comparisons cannot isolate the effect of any single change.

[EVENT-01](event-sensitivity.md) closed the input sensitivity check. [EVENT-02](ranwid.md) found no net win difference between potion and relic in 15 paired Ranwid games. [EVENT-03](event-audit.md) identified a potion collision. [EVENT-04](event-projection.md) implements option effects across all families in a separate contract. [EVENT-05](event-projection.md) checked shared IDs and offline exploration. [EVENT-06](event-projection.md) restarted at v30096 with item transfer only after [frozen shift instability](event-projection.md#live-instability-after-v30096). The [full ramp](evidence/phase3/progress.md) had zero large-drift rows. Check combined progress at the first routine EMA panel at or beyond v31166 if the schedule holds. Test target choice on costly cards and evaluate strategic gains on held-out routes after learning.

[PERF-17](evidence/perf17.md) integrated native route odds, fused C++ combat projection with `fast_encode`, streaming joint forest (`StreamBlock`), queue-local AVX-512 BF16 actor memoization and 48-row/16-key kernel tiling, and pinned copy-stream learner transfers (`block_transfer.py`) into `schema15/`, raising 24-lane + RX 9070 XT throughput from 2,590 to **3,216 decisions/s (+24.2%)** and lifting the learner ceiling to **3,894–4,046/s** with verified `v512` resume compatibility. Earlier isolated milestones: [PERF-14](evidence/perf14.md) (2,848/s routes, 2,877/s combined), [PERF-15](evidence/perf15.md) (redundancy audit), and [PERF-16](evidence/perf16.md) (2,855/s deck cache). Further speedups toward 4,000/s depend on the shared `schema14` wire/frame layer or C# simulator host.

[PERF-12](perf11.md) left BF16 reuse offline. Compare verified restore overlap and GPU projection costs separately. Preserve the memory limits and all replay checks.

[PERF-08](perf08.md) measures memory through saves and supervisor rotations in each requested mode. Keep main training and its recovery owner ahead of optional tests.

2026-12-15 · Prioritize verified later human openings and game-grouped linear calibration before transfer tests.

[HUM-01 to HUM-04 · 2026-12-15](human-combat.md) Track exposure and card picks per offer for [live human practice](human-practice.md) from v11904 and check transfer on new seeds. Monitor rejections and late coverage with fresh relic counters from v12112 before considering shared reservations.

[DISK-01 · 2026-12-15](windows-workstation.md#experiment-closeout) Keep scratch checkpoints separate from study evidence when budgeting private runs.

[CKPT-02](schema14_interfaces.md#resume-checkpoint-retention) Monitor disk headroom after the first week of bounded full checkpoints.

[ARCH-14 · 2026-12-16](schema14-mode.md) Track full-game outcomes on scheduled paired panels. Check the two mode counts against practice exposure.

[ARCH-13 · 2026-12-15](schema14-macro.md) Track EMA macro behavior after the v9824 switch without changing LR or rewards.

[RL-06 · 2026-12-15](alphadefect-comparison.md#rl-06--macro-choices-at-v9152) found HP-sensitive campfire choices and price-sensitive removal values. Verify zero-benefit rests and paired continuations before changing rewards or LR.

[RL-01](combat_practice.md) now measures realized boss coverage and fresh game outcomes with [six lanes and generated fallback](combat_practice.md#silent-mix-at-v6528). Check Act 2 and 3 elite exposure and paired boss completion before changing total practice volume. Check [desktop memory](archive/perf-legacy/perf07.md#desktop-memory-recovery) across a save with smaller slices before further concurrency changes.

[PERF-07](archive/perf-legacy/perf07.md#native-overlap-in-production) exceeded the full-speed target with the pinned native DLL. Keep that path for continuous training. [Desktop GPU inference](archive/perf-legacy/perf07.md#desktop-collection) is optional. Validate responsiveness and memory during the next requested desktop session. Further GPU speed work needs evidence that larger batches will offset the wait for ready menus and interference with the learner. This decision covers Schema 14 training only. PIMC remains separate.

Check [inventory scores](schema14_interfaces.md#detailed-evaluation) alongside full-game outcomes. Keep search and training independent of these diagnostics.

Use the [paired EMA panel](combat_practice.md#paired-full-game-evaluation) every two hours for greedy strength and sampled diagnostics. Finish an interrupted panel first.

[PERF-06 recovery](archive/perf-legacy/perf06.md#live-at-v4592) keeps original prefix verification mandatory after a cached opening mismatch. Investigate recurrence before widening cache coverage.

[PERF-06](archive/perf-legacy/perf06.md#live-at-v4592) is live. Compare elapsed intervals across saves and separate learner cost from collection before considering further speed changes.

[Migration scope](schema14-migration-audit.md) is limited to restoring boss history and first-choice openings with save-backed practice, checkpoint protection and site corrections. Other audit items remain deferred.

[Schema 14 phase 2](schema14_interfaces.md#phase-2) retains the current practice allocation. Review progress by fresh decisions and wall time before considering further schedule changes.

[PIMC-06 laptop preparation](pimc-laptop-handoff.md) is the proposed next step for independent CPU research. First verify local controls, simulator parity and a small calibration sample.

[RL-01](combat_practice.md#schema-14-selection) monitors practice difficulty after v4224. Check fresh game transfer before increasing the lane count.

[ARCH-11](schema14_interfaces.md#precision-and-collection) now tracks whole-loop speed after v4144. Keep checking [paired EMA](combat_practice.md#paired-full-game-evaluation) separately for strength.

[RL-01](combat_practice.md#schema-14-live-practice) is live in Schema 14. Assess progress per hour and fresh macro exposure before changing volume.

[ARCH-12](schema14-enemies.md#combat-host-v2) — Combat v2 active from v3920. Reopen for a reproduced UI discrepancy or new missing combat action.

**ARCH-11 continuous training.** Track [Schema 14](schema14_interfaces.md#continuous-main) from scratch. Measure sustained speed across checkpoint boundaries and verify that simulator recycling preserves live progress. Keep Schema 13 retired.

## S15 learning efficiency

The [four CPU signal studies](evidence/signal/results.md) closed at midnight. Retire the tested readout and keep production frozen. Greedy combat improved wins under sampled strategy on the same actor. Compare learning changes under matched action selection.

Improve fresh Silent A10 wins per million fresh decisions and per training hour before considering S16. The following sequence is proposed work. See the [S15 hypotheses and decision criteria](ideas.md#s15-learning-efficiency). Register each approved experiment before it starts.

1. **Establish the baseline.** Stabilize the [S15](schema15_design.md) optimizer and measure the online learning curve. Track raw weights, a proposed 5–10M diagnostic EMA and the 40M production EMA separately. Continue collector qualification independently and hold the collector fixed within comparisons.
2. **Audit the learning signal.** Measure macro trace lengths at rollout cuts, terminal-label coverage, critic calibration by act and decision type, and how much each decision category contributes to shared gradients.
3. **Test one change at a time.** Prioritize public terminal-win supervision if coverage permits. In parallel, screen a variance-controlled macro trace offline against [REG-03](archive/schema13/credit_trial.md). Only advance a passing candidate to a separate optimizer comparison. Consider strategic reweighting only if diagnostics show persistent under-training.
4. **Confirm transfer.** Branch from the same mature checkpoint with matched training distributions. Compare paired greedy wins on common development seeds and repeat promising results with independent training randomness and untouched evaluation seeds. Combine changes only after measuring each separately.

### SCRATCH-01 promotion and phase-gate checklist (proposed, prepared offline)

Offline CPU modules are staged in [macro_credit.py](../experiments/silent_online/public_ppo/schema15/macro_credit.py), [milestone_aux.py](../experiments/silent_online/public_ppo/schema15/milestone_aux.py), [promotion.py](../experiments/silent_online/public_ppo/schema15/promotion.py), and [test_promotion_prep.py](../experiments/silent_online/public_ppo/schema15/tests/test_promotion_prep.py) without modifying any file in `manifest.EXECUTION_FILES` or `SCRATCH-01`'s locked sources. **No live run change is authorized** until `SCRATCH-01` is reviewed at `v256`/`v512` and the user explicitly approves either (a) isolated one-change-at-a-time trials or (b) waiving isolated attribution for the combined promotion below:

- **Proposed promotion (`v256` or `v512`):** Migrate into a separate destination folder via `promotion.migrate_checkpoint` (format 2), enabling decoupled `macro_critic_lambda = 0.985` (actor stays `0.95`, zero actor/DLL change) and hot-attaching the learner-only 4-milestone public `P(win)` head (`[clear_a1, clear_a2, clear_b1, win]`) with `DelayedMilestoneBuffer` backfill and 4-task `ExtendedAuxController` (preserving the strict 10% combined AUX gradient budget and all actor, critic, EMA, `ema5m`, Adam, and NorMuon state).
- **Gate 1 (~100–150M):** Trigger once trailing 5,000 fresh episodes reach Act 1 clear ≥ 75% and Act 2 clear ≥ 30% with zero host/integrity regressions. Enable `gap-v4` directed micro practice, linked Act 3 double-boss chains, and full-run seed replay on 6/24 reserved lanes.
- **Gate 2 (~300–400M):** Trigger after ≥ 100M decisions in Gate 1 if greedy EMA gain over the latest 3 consecutive scheduled panels (≥ 50M span) is < +1.5 pp or median `combat_start_kl` exceeds 0.015. Raise `effective_rows` `4096 → 8192` (24 steps/update) and halve LR `2e-4 → 1e-4` across both Adam and NorMuon together via `PromotedLearner.set_phase` (preserving NorMuon `variance`). Make 40M EMA primary.
- **Gate 3 (~700–800M):** Trigger after ≥ 200M decisions in Gate 2 if greedy EMA gain over the latest 3 consecutive panels (≥ 100M span) is < +1.5 pp. Halve LR `1e-4 → 5e-5` (coupled); only trim entropy (`0.01/0.05 → 0.005/0.03`) if normalized macro entropy is ≥ 0.40 and non-top-1 legal macro action mass is ≥ 0.15 on the latest 192-seed panel (reversing if paired greedy win rate drops > 2.0 pp), and test 8/24 practice lanes only if Act 3 double-boss accounts for > 60% of greedy losses on the latest 192-seed panel.

## Primary development priority

On 13 December 2026 [ARCH-11](schema14_design.md) takes priority over new search trials and Schema 13 tuning. The original proposal to keep Schema 13 active was superseded on 14 December. The [CPU integration](schema14_interfaces.md#cpu-handoff-on-13-december-2026) passed on archives. The [initial simulator check](schema14_interfaces.md#first-fast18b-check) passed. Review the [first overnight pilot](schema14_interfaces.md#first-gpu-and-overnight-pilot) before a permanent switch. Continue to stop on unknown terms and expand coverage before deployment. The [reward reference](schema14_design.md#first-cpu-result) passed. The [CPU cost study](archive/perf-legacy/arch11-cost.md) favors a first private comparison with four width-256 blocks, four heads, FFN 512 and individual deck cards at macro decisions. The [FFN comparison](archive/perf-legacy/arch11-ffn.md) puts five blocks at 512 and four at 768 at similar CPU cost. Verify the current-learner prepass and measured throughput against the four-block 512 control before choosing capacity. The [isolated heads](schema14_design.md#post-transformer-value-interface) passed CPU checks. Verify current-learner bootstraps before integration. Calibrate the [scratch learning rate](schema14_design.md#scratch-learning-rate-and-rollout-growth) independently of the live run. Keep [both GAE clocks](schema14_design.md#independent-gae-clocks) at 0.95 initially. The [training recipe](schema14_design.md#training-only-information-and-macro-credit) includes [separate domain heads](schema14_design.md#policy-and-critic-capacity), a privileged critic, 0.05 macro entropy and larger effective minibatches. The rankings below apply to earlier Schema 13 work. No compute window or cutover is booked.

## Whole-fight search pilot

Approved 13 December 2026. Astra coordinates three parallel tasks. RL-01 released compute after paired evaluation and a CPU crossover. Only offline preparation is released. No change to production search, training, or scheduled jobs.

- [PIMC-05](archive/pimc/pimc-encounter-stats.md) delivered an offline analyzer that measures mortality, HP changes, potion use and frequency by enemy group on available records. Separate natural play, restored practice and frozen trials. Report missing coverage and entry conditions before ranking enemies.
- [PIMC-06](archive/pimc/pimc-scaling.md) compares sampled and greedy policy with 1x, 4x and 16x search from 16 archived decisions to fight exit. Pair 16 new hidden worlds per start across all five arms (1,280 continuations). The sample may omit opening turns. Hold the public information and search opportunities fixed. Measure cost on a small block before expanding. Stop on restore divergence before intervention, hidden information leakage, contention or exhausted budget. Resample starts, not individual worlds. Compare survival first, then HP and potion use among paired survivors. Only recommend scaling if larger budgets improve on standard and the policy baselines without material resource loss. Ambiguous results leave standard search unchanged.
- [PIMC-07](archive/pimc/pimc-reference-design.md) is complete. It specifies a deeper, wider public search and a separate perfect-information diagnostic on paper only. Use the 16 verified CombatSolver lines to audit public candidate coverage. A successful privileged line proves feasibility on that world. An unsuccessful heuristic search does not prove impossibility. Treat combat improvements as hypotheses for later testing on fresh full games.

See the [project handoff](../PROJECT_STATUS.md) for active owners, approved work and pending decisions.

The [offline checkpoint tool](archive/schema13/schema13-checkpoint-retention.md#offline-retention-for-an-ordinary-ema-pause) passed private restore tests. Keep main read-only until the lead reviews the EMA handoff and scheduled step.

[Experiment register](experiments/README.md) · [Evaluation rules](evaluation.md) · [Live configuration](../AGENTS.md#active-main-run)

The [DOC-01 navigation pilot](archive/schema13/doc01.md) is paused after one pair. It does not change training priorities.

## Learning priorities

**REG-08 follow-up.** [The fixed-panel audit](archive/schema13/reg08-policy.md) found smaller raw steps and local combat reversals. Keep the existing clipping reference and cadence. Check held-out value errors separately. Require consecutive post-switch coverage before comparing two-step reversal rates.

[PIMC-02](archive/pimc/pimc-quality-v22016.md) retained the standard reference. [PIMC-03](archive/pimc/pimc-quality-v22016.md#interrupted-before-intervention) stopped on a mismatch before an override. Resolve the discrepancy at seed 6750664 before another full-game routing test. [Cold and warm replay](archive/pimc/pimc-quality-v22016.md#what-the-independent-replay-established) matched under the single-worker limits. The cause remains unknown. [PIMC-04](archive/pimc/pimc-quality-v22016.md#conditional-plan-results) confirmed 10 of 256 positions, below the required 13. Require a plan for testing the second action against sampled play after the same opening before adding candidates. [PIMC-01](archive/pimc/pimc-budget-v22016.md) closed after 3,072 paired seeds. Both alternatives reduced search time. Standard PIMC had no clear win advantage over the sampled policy. Keep the standard configuration as the reference and test the quality of overrides before adding search work.

**Goal for the next training cycle.** Improve unaided Silent A10 wins per hour of training and retain gains across consecutive checkpoints. In [one private continuation](archive/schema13/schema13-ema-v22016.md), ordinary PPO went from 6.10% to 11.52% after 398 updates and 10.89% at the hour on the same 4,096 seeds. The middle-to-end difference was inconclusive. First check whether roughly 11-12% persists on fresh panels. Treat 15-20% as a longer-term aspiration, never a forecast or a reason to select a lucky checkpoint.

**13 December 2026.** The [first handoff](archive/perf-legacy/perf04.md#overnight-handoff) failed. The user subsequently authorized a combined restart with [local refresh](archive/schema13/reg08-refresh.md) after private verification. The throughput variant B uses ordinary PPO clipping. REG-02 B used a different clipping rule.

**Earlier Schema 13 priorities.** These priorities do not reserve compute or change main. Start with saved data. Pick one candidate for the next private strength comparison after the cheap checks.

| Rank | Question | Decision |
|---|---|---|
| 1 | [REG-07](archive/schema13/private-learning.md#what-accumulation-changes) - Are optimizer steps too frequent? | Keep 1x after the [4x screen](archive/schema13/private-learning.md#reg-07-result). The [REG-08 local GPU screen](archive/schema13/reg08-refresh.md#local-gpu-result) passed. The [fixed-panel audit](archive/schema13/reg08-policy.md) is complete. Check held-out prediction errors next. The [rate screen](archive/schema13/private-learning.md#learning-rate-follow-up) and [local refresh study](archive/schema13/reg07-local.md) advanced no candidate. Reopen only with complete lagged rollouts in both directions. |
| 2 | [REG-02](archive/schema13/schema13-ppo-strength.md) - Does a separate clipping reference help? | If useful, score the saved alternative v22016 against the ordinary midpoint as exploratory evidence. Prioritize a fresh training replication over repeatedly scoring the same players. Test interaction with accumulation only after isolating each change. |
| 3 | [EMA-01](evaluation.md) - How much apparent instability comes from smoothing? | Compare shadows on one weight stream and estimate sampling noise. Keep collection on raw weights. |
| 4 | [RL-01](combat_practice.md#strength-pair-at-v25781) - Does practice improve wins? | Only six extra wins on 4,096 pairs. Check whether earlier decisions offset combat improvements before increasing volume. |
| 5 | [Critic correction](ideas.md#update-frequency-and-policy-lag) - Does value reversal persist? | Use the [REG-09 saved-data screen](archive/schema13/reg09-vtrace.md#conditional-saved-data-screen) only if substantial absolute reversal remains after REG-07 and simpler refreshes. |
| 6 | [Expert Iteration](archive/schema13/ei-shadow.md) - Is fresh advice worth the CPU time? | Start with selective FIFO, a random control and a teacher-off baseline. Require independent advice checks and unaided wins before adoption. |
| 7 | [Action priors](archive/schema13/action-priors.md) - Does ordering distort choices? | Test position penalties before action-type offsets. Separate immediate removal from gradual retraining. |
| 8 | [Representation](schema14_design.md) - Which missing distinctions change decisions? | Demand repeated errors on independent real states before a native port. |
| 9 | [Muon and AdamW](alphadefect-comparison.md) - Would changing optimizer help? | Defer until update frequency is understood. Separate optimizer choice from any EMA restart. |

**How to decide.** For execution changes, check equivalent outputs, restart integrity and live resource use. For reversible learning changes, preserve a complete checkpoint and run one bounded private comparison. For architecture changes, establish a real behavioral gap and a migration path first. Before running, record a baseline, budget, outcome, pass and stop rules in the [register](experiments/README.md). For strength, compare search-free wins at equal time on untouched paired seeds, report matched decisions and replicate across training seeds. Keep the control on inconclusive results. Close each task with adoption, rejection or a concrete condition for reopening.

## Review of 12 December 2026

**Additional offline work.** RL-01 passed the private two-boss restore check, EI-02 prepares the advice bridge, [ARCH-10](archive/schema13/mechanic_audit.md) keeps the intent prototype offline pending independent evidence of actionable differences and [RL-04](archive/schema13/regression_watch.md) stays offline. The frozen rule could score no full-win comparison in three separate archives. Reopen only with eligible controls and a separately verified decline. Only small CPU checks and saved evidence are in scope. Require repeatable fixture results before any live trial. Leave uncertain findings open. No automatic intervention or change to the blind evaluation is authorized.

**Isolated implementation work.** RL-05 covers prototype work. Use small CPU fixtures and dry runs only. Reject a prototype that fails its control or integrity checks. Leave inconclusive candidates isolated. The [register](experiments/README.md) tracks each next decision. Training, game simulations and sustained benchmarks require separate scheduling.

**Keep research proposals separate from scheduled work.** The [Schema 14 design](schema14_design.md) and [AlphaDefect comparison](alphadefect-comparison.md) inform future choices. Neither opens a training branch. Select the next change only when the [backlog](ideas.md#how-to-turn-an-idea-into-a-decision) identifies an outcome that would justify its cost. Record the decision and any evidence that would reopen it in the [register](experiments/README.md).

**Main training resumed from v21618.** Optional work yields to training. The owner of a temporary pause must [resume and verify training](../AGENTS.md#active-main-run) or report the blocker. Preserve the [complete rollback copy](../AGENTS.md#active-main-run). Check errors, disk headroom and learning across consecutive checkpoints.

**Private experiment storage.** Use the [DISK-01 budget](windows-workstation.md#plan-a-private-job) for temporary hosts, engine logs and overlapping disk shards as well as retained files. Recheck each volume before separate trials. The observer remains manual.

**Checkpoint recovery.** Keep scheduled pruning disabled. Use [CKPT-01](archive/schema13/schema13-checkpoint-retention.md) to distinguish complete lagged points from branches requiring migration or new data. Review [both proposed monitor edits](archive/schema13/schema13-checkpoint-retention.md#proposed-monitor-edits) together. The offline checks passed. Require a private demonstration of safe STOP ownership and at most one start before unattended operation.

**Where did the player lose wins?** The 1,024-update comparison in [REG-01](archive/schema13/schema13-win-trend.md) showed a 1.80-point decline. Both raw pairs lost wins under the same runtime. In the [Act 3 comparison](archive/schema13/schema13-boss-crossover.md#swapping-combat-policies), the estimated 1.56-point EMA gap followed play outside both bosses. [Upgrade probability](archive/schema13/schema13-boss-crossover.md#changes-in-expected-choices) fell 12.34 points at fixed menus. Prioritize a controlled test of earlier decisions over attributing the loss to the last fights. A change to card choices alone recovered one net win on a different 192-seed panel.

**Keep v18583 as the strength benchmark.** On [the same 2,048 seeds](archive/schema13/schema13-checkpoint-comparison.md#results-at-the-pause) it won 75 more games than v21618 with EMA and 60 more with raw weights. The newer player leads after Act 1 and trails after Act 2 in both comparisons. A trial from v18583 needs a matched migration control. The [private restore checks](archive/schema13/schema13-resume-readiness.md) favor v21618 for isolating the PPO change with the original policy lag and replay history.

**Check the training signal.** [REG-02](archive/schema13/schema13-critic-stability.md) confirmed alternating raw predictions and measured their influence on bootstrap targets in both directions. The [later pairs](archive/schema13/schema13-critic-timeline.md) show that the size of the policy gap matters separately. In [both full private updates](archive/schema13/schema13-critic-update.md#two-complete-updates), replacing only value labels almost removed the combat value reversal while most of the policy reversal remained. Include both parities in future raw model selection. Require independent win evidence for any proposed intervention. The [sampled value differences](archive/schema13/schema13-critic-update.md#sampling-results) were large compared with sampling error. Validate the cost and numerical parity of a separate logging trial.

**Private strength comparison complete.** [Matching the starting EMA](archive/schema13/schema13-ppo-start.md) showed 250 wins on the same seeds. Both one-hour endpoints improved. [Fresh wins](archive/schema13/schema13-ppo-start.md#timing-and-persistence) exceeded the weak main baseline in all five full windows. Persistence beyond the hour is unknown. [REG-05](archive/schema13/schema13-ema-v22016.md) found 472 wins at update 398 of ordinary PPO (+5.42 points versus the start, paired 95% interval [+4.32, +6.49]). Prioritize independent replication on fresh seeds over checkpoint selection. Keep the manual pause. The [fixed-time trial](archive/schema13/schema13-ppo-strength.md#result-after-one-hour-per-arm) preserved the original critic and changed the PPO clip reference. A won 446/4,096 and B won 465/4,096. B minus A was +0.46 percentage points (paired 95% interval [−0.68, +1.64]). The interval includes zero. Retain the original objective. Reopen only if independent evidence or a more precise design justifies another training comparison.

**Check auxiliary supervision separately.** [AUX-01](archive/schema13/schema13-aux-coverage.md#actor-validation-at-v21292) matched all 12 actor block totals at v21292. Reserve a separate window for the complete gradient trace with delayed and pre-fight examples. Keep the REG-02 optimizer comparison unchanged.

**Keep the existing macro trace.** [REG-03](archive/schema13/credit_trial.md) closed after both reserved panels missed the error and variance criteria for lambda 0.99. Skip the optimizer and strength trials. Reopen for a candidate that limits variance on new game seeds.

**Replicate the rest-site transfer on fresh seeds if approved.** [REG-06](archive/schema13/schema13-campfire-swap.md#result) isolated a +1.05 point gain [+0.22, +1.88] when v21618 used A's menus and a −1.83 point loss [−2.81, −0.85] in the reverse swap. Both used the same panel. Keep upgrade card selection with the recipient. Leave rewards and game rules unchanged.

**Verify campfire replay before estimating preferences.** [RL-05](archive/schema13/counterfactual.md) passed synthetic checks. Schedule the two-seed engine check separately. Confirm the selected upgrade and unchanged source replay before a held-out comparison. Keep all branches outside PPO.

**Defer the native deck port.** [ARCH-09](schema14_deck.md#historical-continuations) closed after verifying 24 historical roots. One repeated loss was confined to a single seed. Reopen only on repeated mistakes across independent offers with the current continuation player. Check presentation effects separately.

**Performance handoff.** The [combined pilot and restart](archive/perf-legacy/perf04.md) verified compatibility. Track actual throughput. PERF-02 completed [two isolated checks](archive/pimc/pimc-teacher-fast18b.md). Keep codec35 private and retain T.

**RL-01.** [Strength comparison](combat_practice.md#strength-pair-at-v25781) completed with ordinary training retained. Keep easy-fight skipping separate.

**Within action offsets, isolate position first.** The [pilot review](archive/schema13/action-priors.md) supports frozen diagnostics following the separate PPO strength test. Separate changing a trained policy at inference from learning without the offsets. Test the position penalty first with action-type offsets fixed. Keep the remaining pilots in the register. The staged migration is ready for review now that the stability investigation is complete. Both stages remain off.

**Expert Iteration depends on advice quality and freshness.** Retain FIFO. In the [changing-policy replay](archive/schema13/ei-shadow.md), priority shortened the wait but trailed random admission on locked checks at equal proposal budgets. Any separately authorized concurrent shadow trial should include a random control, independent safety reviews and a teacher-off baseline. Keep EI-02 disabled pending verified yield per lost training hour. Any later isolated training trial must compare unaided wins.

**Deferred action diagnostics.** Inspect large selections and pair continuations for ARCH-03 before testing combat action types in ARCH-02. Measure EMA-01 sampling noise separately. Keep training changes behind the stability review.

**Combat stalls.** [BUG-02](archive/schema13/schema13-combat-stall.md#losing-the-last-attack-against-spectral-knight) identified three missed combat wins in five capped games. Check legal lethal actions against encoded previews on independent boards before considering any intervention. Leave the decision cap and legal actions unchanged.

Beyond Smith, prioritize the [ARCH-08 Elite junctions](archive/schema13/schema13-strategy-recovery.md) for a future paired continuation test. Only this preference passed the fixed screen across both arms. Check survival and full wins on new seeds with controls for HP and stable choices. The [earlier skip result](archive/schema13/schema13-strategy-history.md) weakened on more offers. Verify specific card and shop shifts independently before spending simulation time on them. Keep rewards unchanged.

## When to close a performance track

[PERF-05](archive/perf-legacy/perf05.md) tracks desktop responsiveness and paced throughput separately from full-speed results. The private v25660 screen missed the rate target. Keep three active collectors. Reopen for evidence of lower collection cost under desktop load.

These are project review criteria. They do not stop or restart any process.

1. For each track, agree on the baseline, workload and minimum meaningful gain before measuring. Repeat under comparable load and record memory peaks and failed runs. Count a material optimization once, regardless of how many parameter sweeps it took.
2. Continue while a credible opportunity for a gain of at least 5% remains. After three successive substantial experiments below 2% each and no promising bottleneck, close that track. For intermediate results, compare expected time saved with benchmark time, lost training and maintenance cost. Review semantic changes separately.
3. **PERF-01** measures unique training decisions per wall-clock second including the learner. Report full and paced modes separately. Verify policy, data, precision, memory guards and restart behavior.
4. **PERF-02** measures simulated steps per second, complete searches per second and median and tail latency at fixed budget. Check identical roots, worlds, scores and actions. Report isolated and concurrent costs separately. Treat changed search decisions as a strength experiment.
5. Freeze the first completed track and draft its report immediately. Include before/after versions, machine load, protocols, sample size, uncertainty, costs, rejected changes, unresolved risks and a reopening trigger. Continue only the other track, in either order. When both close, publish a combined report linking both and update the register and history.

Reopen a closed track when a reproducible regression or a new bottleneck changes the expected payoff. The [combined review](archive/schema13/performance-v21618.md) links the decisions, the [historical record](archive/schema13/schema13-throughput-v19142.md) and conditions for new work.
