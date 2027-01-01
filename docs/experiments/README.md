# Experiment register

Edit [registry.json](registry.json), then run `py -3.14 scripts/check_docs.py --write`. The dashboard uses the same records. The review date refers to this entry, not the last training update.

[Roadmap](../roadmap.md) · [Evaluation](../evaluation.md) · [Research backlog](../ideas.md)

## In progress

### GROUP-01 · Compare two-stage grouped greedy with standard greedy at v7168

Does pooling probabilities across interchangeable choices before selecting the preferred copy improve paired wins?

**Expected** — Compare raw, 5M EMA and 40M EMA separately on the same 192 Block 1 seeds after the standard v7168 exports. Keep the training policy and dashboard unchanged.

**Next** — Inspect paired gains and losses and decision changes by family in the private comparison report.

Reviewed 2026-12-28 · [schema15_scratch_eval](../../scripts/schema15_scratch_eval.py) · [schema15_grouped_eval](../../scripts/schema15_grouped_eval.py) · [schema15_grouped_greedy](../../scripts/schema15_grouped_greedy.py) · [test_schema15_grouped_eval](../../scripts/test_schema15_grouped_eval.py)

### SCRATCH-05 · Lower both scratch learning rates to 1.25e-4 after v7168

Can smaller updates narrow the raw versus EMA win gap while maintaining fresh progress?

**Expected** — From update 7169 reduce both Adam and NorMuon by one sixth to 1.25e-4. Keep 8,192 effective rows, six practice lanes, two epochs and optimizer state.

**Next** — Verify both rates and 24 steps on update 7169 and 284,160 cumulative steps at v7232. Compare fresh wins, combat KL, clipping and paired Block 1 results through v7680 against v7168 (56 raw, 68 short EMA and 72 long EMA wins out of 192).

Reviewed 2026-12-29 · [packed_learner](../../experiments/silent_online/public_ppo/schema15/packed_learner.py) · [overlap_runner](../../experiments/silent_online/public_ppo/schema15/overlap_runner.py) · [test_scratch_promotion](../../experiments/silent_online/public_ppo/schema15/tests/test_scratch_promotion.py)

### SCRATCH-04 · Reduce both scratch learning rates to 1.5e-4 on 8,192 effective rows after v6144

Does lowering Adam and NorMuon from 2e-4 to 1.5e-4 at 8,192 effective rows reduce combat KL, behavior clipping and gradient spikes while improving fresh and paired greedy wins?

**Expected** — After the v6144 panel, lower Adam and NorMuon from 2e-4 to 1.5e-4 while keeping 8,192 effective rows, two epochs, six practice lanes and all optimizer state (gap-v9 also activates on the v6144 segment).

**Next** — Verify both rates at 1.5e-4 and 24 steps at update 6145 and check the v6208 checkpoint clock (259,584 cumulative steps). Compare fresh outcomes, KL, clipping and paired Block 1 evaluations through v6656.

Reviewed 2026-12-28 · [packed_learner](../../experiments/silent_online/public_ppo/schema15/packed_learner.py) · [overlap_runner](../../experiments/silent_online/public_ppo/schema15/overlap_runner.py) · [test_scratch_promotion](../../experiments/silent_online/public_ppo/schema15/tests/test_scratch_promotion.py)

### SCRATCH-03 · Double the effective batch and restore both peak rates after v4608

Can larger batches preserve learning progress while reducing gradient noise?

**Expected** — From update 4609 use 8,192 rows per optimizer step and 0.0002 for Adam and NorMuon. Keep the two epochs, six practice lanes and all optimizer state. The original 4,096-row protocol remains the baseline.

**Next** — Verify the first post-panel metrics and v4672 checkpoint clock. Compare fresh outcomes and paired greedy evaluations through v5120. This continuation has no concurrent control.

Reviewed 2026-12-28 · [packed_learner](../../experiments/silent_online/public_ppo/schema15/packed_learner.py) · [overlap_runner](../../experiments/silent_online/public_ppo/schema15/overlap_runner.py) · [test_scratch_promotion](../../experiments/silent_online/public_ppo/schema15/tests/test_scratch_promotion.py)

### SCRATCH-02 · Reduce both scratch learning rates after v3072

Does a smaller policy update improve fresh wins and paired greedy results as progress slows?

**Expected** — After the v3072 panel, lower Adam and NorMuon from 2e-4 to 1.5e-4. Keep 4,096 effective rows, two epochs and six practice lanes. Use the existing run and evaluation budget.

**Next** — Check both rates at update 3073. Compare fresh wins, boss reach, KL and clipping through v3584 with the previous interval and compare all three paired policies. This continuation has no concurrent control.

Reviewed 2026-12-27 · [packed_learner](../../experiments/silent_online/public_ppo/schema15/packed_learner.py) · [test_scratch_promotion](../../experiments/silent_online/public_ppo/schema15/tests/test_scratch_promotion.py)

## Hypotheses

### AUDIT-06 · Price the last potion across both Silent A10 bosses

Does keeping the last potion for fight two pay for any extra deaths or HP loss in fight one?

**Expected** — Reproduce v30208, reserve one potion in the first fight and separately withhold voluntary potion use in either fight. Check the public value between fights.

**Next** — Revisit only with comparable openings and legal alternatives. Count the cost of saving potions in the first fight.

Reviewed 2026-12-26 · [boss-potions](../../docs/evidence/phase3/boss-potions.md) · [schema14_boss_potions](../../scripts/schema14_boss_potions.py) · [test_schema14_boss_potions](../../scripts/test_schema14_boss_potions.py) · [boss-switch](../../docs/evidence/phase3/boss-switch.md) · [solver-losses](../../docs/evidence/phase3/solver-losses.md)

### AUDIT-05 · Check single reward and event choices before the double boss

Do the repeated reward skips or the corrected potion choice have a measurable cost in whole-game wins?

**Expected** — If the boss switches do not yield a clear gain, change one verified earlier choice at a time and freeze the rest of the greedy policy.

**Next** — Revisit if matched boss interventions leave earlier choices unresolved. Count caps and displaced wins, and preserve the exact public deck at the reward.

Reviewed 2026-12-26 · [one-choice](../../docs/evidence/phase3/one-choice.md) · [schema14_one_choice](../../scripts/schema14_one_choice.py) · [test_schema14_one_choice](../../scripts/test_schema14_one_choice.py) · [cards](../../docs/evidence/phase3/cards.md)

### AUDIT-04 · Check Silent A10 progress after two EMA half-lives at full event transfer

Does the first scheduled panel with at least 75% EMA weight from the full-coefficient period show more whole-game wins?

**Expected** — Compare the first scheduled panel at or beyond v31166 with v30208 on the same seeds. Use retained fresh windows as a separate measure.

**Next** — Only revisit if retained Schema 14 journals and the first qualifying panel establish the required comparison. The interim panel was too early.

Reviewed 2026-12-26 · [post-ramp](../../docs/evidence/phase3/post-ramp.md) · [schema14_post_ramp](../../scripts/schema14_post_ramp.py) · [progress](../../docs/evidence/phase3/progress.md)

### PERF-03 · Coordinate CPU evaluations with training

Two independent evaluations can compete with training actors even when each has low process priority.

**Observed** — One 55-second sample attributed 4.42% of total CPU capacity to the paired search trial, 3.71% to the draft trial and 0.05% to the dashboard server. This does not measure lost throughput.

**Expected** — Staggering heavy probes may improve sustained training speed without delaying research overall.

**Next** — Compare matched windows with zero, one and two probes. Track completed evaluations as well as PPO decisions per hour.

Reviewed 2026-12-12 · [schema13-throughput-v19142](../../docs/archive/schema13/schema13-throughput-v19142.md)

### RL-02 · Skip predictable fights

Routine encounters consume simulation time.

**Expected** — Accurate outcome prediction could free time for full runs.

**Next** — Validate win probabilities, potion consumption and HP tails on held-out encounters before considering simulation changes.

Reviewed 2026-12-12 · [ideas](../../docs/ideas.md)

### RL-03 · Exploration late in training

More random combat choices may hide learned strength.

**Expected** — A different entropy schedule might improve conversion.

**Next** — Check normalized entropy, forced decisions and top probability by domain. Compare greedy and sampled play on matched positions before testing a coefficient change.

Reviewed 2026-12-13 · [policy-diagnostics](../../docs/policy-diagnostics.md) · [schema13-decisions-v17920](../../docs/archive/schema13/schema13-decisions-v17920.md)

### REG-09 · Correct both critic targets with clipped V-trace

Delayed actor predictions may contribute to value reversal. A unit-weight refresh control separates new predictions from action weighting.

**Observed** — All 22 CPU tests passed. The private Schema 13 learner matched independent sums on synthetic data and preserved PPO inputs before optimization. No historical scoring or training was run.

**Expected** — Clipped ratios may reduce errors from policy lag. They can also attenuate macro credit over long fights and leave replay selection bias intact.

**Next** — Keep disabled. If substantial absolute reversal persists after REG-07 and simpler refreshes, compare both saved panels against GAE and unit-weight refresh before considering a private update.

Reviewed 2026-12-26 · [reg09-vtrace](../../docs/archive/schema13/reg09-vtrace.md) · [reg09](../../scripts/archive/schema13/reg09.py) · [reg09_report](../../scripts/archive/schema13/reg09_report.py) · [reg09_vtrace](../../scripts/archive/schema13/reg09_vtrace.py) · [test_reg09](../../scripts/archive/schema13/test_reg09.py)

### EMA-01 · Separate EMA smoothing from evaluation noise

A small fixed panel can fluctuate even with stable weights.

**Observed** — All three offline shadow variants passed a one-step arithmetic and loading check at v21247–21248. No strength result yet.

**Expected** — Longer averaging may reduce policy drift but can lag real improvements.

**Next** — Estimate sampling noise at fixed weights and budget a rolling capture for 2M, 8M and 32M decision half-lives.

Reviewed 2026-12-26 · [evaluation](../../docs/evaluation.md) · [ema_horizons](../../experiments/silent_online/public_ppo/ema_horizons.py)

## Pilot results and reopening conditions

### HUM-01 · Recover human Silent A10 decks

Sparse policy exposure may hide useful combinations.

**Observed** — Full v0.114 and v0.115 exports yielded 24,683 rows including 334 Act 3 elite or boss entries before quarantine. Eight complete inventory mismatches. After quarantine, 97 distinct v0.114 games have late Act 3 elite or boss decks.

**Expected** — Offline evidence should inform a separate adoption decision.

**Next** — Keep patches separate and validate later simulator starts.

Reviewed 2026-12-26 · [human-combat](../../docs/human-combat.md) · [human-decks](../../docs/human-decks.md)

### HUM-02 · Test transfer from intact human decks

Combat skills may transfer to card selection.

**Observed** — Matched 32 of 100 first encounters historically. The isolated generated-slot builder admits 15,349 inventory rows offline. 48 attempts from 47 inventories completed with matching three-action restores and 1,861 encoded decisions using legal option zero. Bounded offline mix matched 1831/2155 draws from 725 games. Stricter roster matched 1304/2155 offline. Real worker continuation matched twice. Live v11904 first three updates used 107 human starts and 3493 human decisions with no practice rejections. First 64 updates drew six human Act 3 elite starts. Offline shared reservation with modifiers matched 47/125 elite requests. Four modified decks passed replay. From v12112 fresh counters and supported enchantments yielded 21/29 Act 3 elite human draws in nine updates. Three practice rejections overall.

**Expected** — Combat experience with intact decks may improve later card choices.

**Next** — Monitor rejections and fresh revive bias. Track picks per offer on held-out seeds.

Reviewed 2026-12-26 · [human-combat](../../docs/human-combat.md) · [human-practice](../../docs/human-practice.md)

### HUM-03 · Compare human and simulated decisions

Search can share the policy's blind spots.

**Observed** — The lab now groups results by played EMA. All 16 index-zero starts have greedy and sampled v10176 references. Four of five completed attempts with 1x references diverged without search at the differing step. All 16 private solver receipts imported and all six human prefixes checked.

**Expected** — Offline evidence should inform a separate adoption decision.

**Next** — Collect first attempts separately from retries.

Reviewed 2026-12-26 · [human-combat](../../docs/human-combat.md)

### HUM-04 · Measure search headroom on human and policy decks

Separate tactical opportunities from preparation failures.

**Observed** — At 1,000 starts from 733 games, grouped development validation gave Brier 0.0769 for linear and 0.0720 for MLP, with 35 and 37 correct rankings respectively among 65 informative pairs. Omarchy saved both public v9728 heads at 2,000 starts from 1,733 games. Recovered validation scores matched exactly. Linear ranked 66/129 pairs correctly (Brier 0.07940) and MLP 69/129 (0.07965).

**Expected** — Offline evidence should inform a separate adoption decision.

**Next** — Review paired rescues, losses, joint survivor HP and potion changes at 160 and 400 steps. Check critical selection against uniform before changing collection.

Reviewed 2026-12-26 · [human-combat](../../docs/human-combat.md)

### PIMC-06 · Whole-fight search scaling

Does a larger search budget improve survival at an acceptable cost?

**Observed** — Runner prepared with seven synthetic tests. The 16 archived v22016 positions can start mid-fight. No host build, timing or survival results yet.

**Next** — Check laptop dependencies, build local job controls, validate Schema 14 portability and time four paired worlds before expansion. No Helmer pause.

Reviewed 2026-12-26 · [pimc-scaling](../../docs/archive/pimc/pimc-scaling.md) · [pimc_scaling](../../scripts/archive/pimc/pimc_scaling.py) · [pimc_scaling_host](../../scripts/archive/pimc/pimc_scaling_host.py) · [test_pimc_scaling](../../scripts/archive/pimc/test_pimc_scaling.py) · [pimc-laptop-handoff](../../docs/pimc-laptop-handoff.md)

### RL-05 · Pair alternative campfire continuations

Changed HEAL and SMITH preferences alone cannot establish their effect on wins.

**Observed** — Ten deterministic CPU tests passed for isolated capture, restore checks, legal upgrade binding, paired sampling, failure handling and seed-grouped export. No game host or checkpoint was run.

**Expected** — Paired branches could isolate the consequences of one rest-site choice.

**Next** — The two-seed CPU engine check remains unapproved. Require terminal pairs and confirmed upgrades before designing a held-out prediction study.

Reviewed 2026-12-26 · [counterfactual](../../docs/archive/schema13/counterfactual.md) · [counterfactual_run](../../experiments/silent_online/public_ppo/counterfactual_run.py) · [test_counterfactual](../../experiments/silent_online/public_ppo/test_counterfactual.py) · [schema13-boss-crossover](../../docs/archive/schema13/schema13-boss-crossover.md) · [ideas](../../docs/ideas.md)

### PERF-02 · PIMC search throughput

Faster search gives more time for difficult decisions.

**Observed** — Two checks complete. Broader optimization paused before normal closure. The separate fast18b teacher reproduced 96 questions and all 10 targets. Its earlier gain over fast16 was 14.93% per CPU-second. The original snapshot gained 1.03%. The private iterator changed whole-panel steps per CPU-second by +4.17% (+2.33% to +6.20%), with all 1,120 calls matching.

**Next** — Use the separate teacher for offline questions only. Keep T. Reopen snapshot work only for a changed workload with enough restore cost to make a repeatable 5% gain plausible. Require distinct timely corrections per lost PPO hour before any concurrent trial.

Reviewed 2026-12-26 · [pimc-teacher-fast18b](../../docs/archive/pimc/pimc-teacher-fast18b.md) · [pimc-teacher-fast18b](../../docs/evidence/pimc-teacher-fast18b.json) · [pimc_teacher_fast18b](../../scripts/archive/pimc/pimc_teacher_fast18b.py) · [test_pimc_teacher_fast18b](../../scripts/archive/pimc/test_pimc_teacher_fast18b.py) · [performance-v21618](../../docs/archive/schema13/performance-v21618.md) · [pimc-closeout-v21618](../../docs/archive/pimc/pimc-closeout-v21618.md) · [pimc-closeout-v21618](../../docs/evidence/pimc-closeout-v21618.json) · [search-reuse-v21618](../../docs/archive/schema13/search-reuse-v21618.md) · [search-reuse-v21618](../../docs/evidence/search-reuse-v21618.json) · [learner-overlap-v21618](../../docs/archive/schema13/learner-overlap-v21618.md) · [learner-overlap-v21618](../../docs/evidence/learner-overlap-v21618.json) · [paired-throughput-v21618](../../docs/archive/schema13/paired-throughput-v21618.md) · [paired-throughput-v21618](../../docs/evidence/paired-throughput-v21618.json) · [shared-panels-v21618](../../docs/archive/schema13/shared-panels-v21618.md) · [shared-panels-v21618](../../docs/evidence/shared-panels-v21618.json) · [row-transport-v21161](../../docs/archive/schema13/row-transport-v21161.md) · [schema13-throughput-v19142](../../docs/archive/schema13/schema13-throughput-v19142.md) · [roadmap](../../docs/roadmap.md)

### EI-01 · Can search advice arrive in time?

Training can outpace an asynchronous teacher.

**Observed** — On 280 questions in 32 reused orders with changing policies, priority cut queue wait 36.5% normally and 31.6% under disruption with extra polls. At the same proposal CPU cap, FIFO, priority and random yielded 1.69, 1.81 and 1.97 locked passes normally and 1.50, 1.56 and 1.75 under disruption. The earlier fixed-policy replay cut wait 77% and 80%. The earlier 4 × 2 and 6 × 1 pilots reached 16 and 10 of 16 polls. Verified yield remains unknown.

**Expected** — Random admission may recover useful confident decisions. Independent reviews could reverse the ranking.

**Next** — Keep FIFO and leave EI-02 disabled. Only reopen with approval for a concurrent read-only trial measuring safety and distinct verified advice per lost training hour, including review CPU and a random control.

Reviewed 2026-12-26 · [ei-shadow](../../docs/archive/schema13/ei-shadow.md) · [ei-shadow-v21618](../../docs/evidence/ei-shadow-v21618.json) · [ei_shadow](../../scripts/archive/schema13/ei_shadow.py) · [ei_shadow_queue](../../scripts/archive/schema13/ei_shadow_queue.py) · [test_ei_shadow](../../scripts/archive/schema13/test_ei_shadow.py) · [expert_bridge](../../docs/archive/schema13/expert_bridge.md) · [expert-queue-v21618](../../docs/evidence/expert-queue-v21618.json) · [expert_queue_replay](../../experiments/silent_online/public_ppo/expert_queue_replay.py) · [test_expert_queue_replay](../../experiments/silent_online/public_ppo/test_expert_queue_replay.py) · [pimc-candidates](../../docs/archive/pimc/pimc-candidates.md) · [pimc-feedback-scale](../../docs/archive/pimc/pimc-feedback-scale.md) · [pimc-confirmation](../../docs/archive/pimc/pimc-confirmation.md) · [pimc-transfer](../../docs/archive/pimc/pimc-transfer.md)

### EI-02 · Train with verified search advice

A useful teacher should improve unaided play.

**Observed** — Both queues kept two of nine synthetic offers after safety checks at 224 trees. One CPU policy step improved the advised gap by 0.000390 nats versus control. Off and shadow matched control. At a 21-generation delay, three of four initially relevant, version-eligible historical pairs passed the current-choice recheck.

**Expected** — Better tactical choices may transfer to unseen fights.

**Next** — Keep disabled. Require EI-01 to establish independent safety and verified corrections per lost training hour. Only then consider a private comparison of paired unaided wins from identical optimizer states.

Reviewed 2026-12-26 · [expert_bridge](../../docs/archive/schema13/expert_bridge.md) · [test_expert_bridge](../../experiments/silent_online/public_ppo/test_expert_bridge.py) · [expert-queue-v21618](../../docs/evidence/expert-queue-v21618.json) · [schema13-experiments](../../docs/archive/schema13/schema13-experiments.md) · [pimc-feedback-v17920](../../docs/archive/pimc/pimc-feedback-v17920.md)

### ARCH-10 · Audit public mechanics coverage

Recognizing an object ID does not establish that the policy sees its changing effects or legal choices.

**Observed** — Checked 3,099 candidates in 500 archived decisions and 98 numeric paths. Seven constructed pairs collided. An isolated intent extension separated five counterfactual Weak pairs from one trajectory. All 16 tests passed on Python and compiled v4. Test Subject v26805 matched host card and potion use in 2,795 menus across 55 fights. Combat discard and revival visibility remain gaps.

**Expected** — Base damage may matter when rounding hides a distinction that the existing action projections cannot recover. Natural frequency and playing strength remain unknown.

**Next** — Keep offline. Require independent fights with public, nonredundant differences that change actionable forecasts or paired continuations before a model port.

Reviewed 2026-12-26 · [mechanic_audit](../../docs/archive/schema13/mechanic_audit.md) · [mechanic_audit_report](../../experiments/silent_online/public_ppo/mechanic_audit_report.json) · [mechanic_audit](../../experiments/silent_online/public_ppo/mechanic_audit.py) · [mechanic_audit_fixtures](../../experiments/silent_online/public_ppo/mechanic_audit_fixtures.py) · [mechanic_audit_intents](../../experiments/silent_online/public_ppo/mechanic_audit_intents.py) · [test_mechanic_audit](../../experiments/silent_online/public_ppo/test_mechanic_audit.py) · [schema14_design](../../docs/archive/schema14/schema14_design.md) · [schema13-policy-audit](../../docs/archive/schema13/schema13-policy-audit.md)

### ARCH-01 · Show reachable routes at macro decisions

Different future routes can have identical encodings.

**Observed** — All 71 constructed pairs separated. The route arm won 2 of 64 games versus 8 for control.

**Next** — Revisit if naturally ambiguous routes still cause errors after the current route representation has trained.

Reviewed 2026-12-26 · [schema13-followup-v17664](../../docs/archive/schema13/schema13-followup-v17664.md)

### ARCH-02 · Remove action-type priors

Fixed offsets favor card play over ending a turn.

**Observed** — Without type offsets v21248 EMA changed 19/358 first choices on one archived trajectory. In 18 cases it now preferred ending the turn.

**Next** — Keep the type offset experiment inactive. Check the position effect separately before considering a new test.

Reviewed 2026-12-26 · [schema13-pilot-v17408](../../docs/evidence/schema13-pilot-v17408.json) · [schema13-pilot-v17408](../../docs/archive/schema13/schema13-pilot-v17408.md) · [schema13-followup-v17664](../../docs/archive/schema13/schema13-followup-v17664.md) · [action-priors](../../docs/archive/schema13/action-priors.md) · [frozen-offsets-v21248](../../docs/evidence/frozen-offsets-v21248.json)

### ARCH-03 · Remove irrelevant menu positions

Menu order can affect interchangeable choices.

**Observed** — On v20630 EMA routes removing the position penalty changed 7/12 large selections including all three transforms and 5/2,576 card reward choices.

**Next** — Revisit on matched continuations if menu positions still predict choices independently of card value. Hold type offsets fixed.

Reviewed 2026-12-26 · [schema13-pilot-v17408](../../docs/archive/schema13/schema13-pilot-v17408.md) · [action-priors](../../docs/archive/schema13/action-priors.md) · [frozen-offsets-v21248](../../docs/evidence/frozen-offsets-v21248.json)

### ARCH-04 · Estimate damage from the whole hand

Single-card previews can miss lethal combinations.

**Observed** — Direct damage matched 109 of 112 checks in the tuning set.

**Next** — Check shared-card conflicts and unseen encounters on the current host before any training proposal.

Reviewed 2026-12-26 · [schema13-followup-v17664](../../docs/archive/schema13/schema13-followup-v17664.md) · [hand_damage](../../experiments/silent_online/public_ppo/hand_damage.md)

### ARCH-05 · Forecast end-turn HP

A compact action forecast could identify defensive mistakes.

**Observed** — Final HP matched 583 of 635 comparable card choices in a separate sample.

**Next** — Measure missing forecasts and revival errors on current fights before considering a training fork.

Reviewed 2026-12-26 · [schema13-followup-v17664](../../docs/archive/schema13/schema13-followup-v17664.md) · [end_turn_projection](../../experiments/silent_online/public_ppo/end_turn_projection.md)

### ARCH-06 · Read the deck at events and card packs

These choices can depend on individual cards.

**Observed** — An optional extended deck read is available.

**Next** — Compare against the current deck encoder and verify native parity before considering an isolated comparison.

Reviewed 2026-12-26 · [schema13-experiments](../../docs/archive/schema13/schema13-experiments.md)

### ARCH-07 · Potion use and full belts

Legal choices can be missing outside combat.

**Observed** — The isolated host supports more choices. Direct event and relic gifts remain outside coverage.

**Next** — Check direct event and relic gifts on the same host with the feature disabled.

Reviewed 2026-12-26 · [potion_choices](../../experiments/silent_online/public_ppo/potion_choices.md)

### BUG-02 · Diagnose combat stalls

Some fights consume the entire step budget.

**Observed** — One saved fight ended in six decisions with Neutralize first and stalled after ending the turn first. All five REG-02 B caps reproduced with Spectral Knight alone at the end. No attack cards were offered in the last 200 decisions of each game. Replacing end turn with Neutralize won three fights and dealt six damage in a fourth. The remaining case lost Dash after playing Leg Sweep. One independently reproduced PIMC cap on 6740558 ended with Spectral Knight at one HP and only Backflip and Dodge and Roll in the active piles.

**Next** — Audit legal kills and encoded previews on independent boards, including zero energy, poison and potion use. Keep the cap unchanged.

Reviewed 2026-12-26 · [schema13-combat-stall](../../docs/archive/schema13/schema13-combat-stall.md) · [knight-stalls-v22290](../../docs/evidence/knight-stalls-v22290.json) · [schema13-ppo-start](../../docs/archive/schema13/schema13-ppo-start.md) · [pimc-replay-v22016](../../docs/evidence/pimc-replay-v22016.json)

## Adopted changes by schema

### EVENT-06 · Event projection and shared item transfer without forced exploration

Can shared item features improve event decisions with ordinary PPO sampling?

**Observed** — Retired frozen shifts after 22 of 50 triggered menus lost their majority at v30272. The unshifted v30096 restart completed 256 updates with zero large-drift rows. Mean macro behavior KL over the last 32 updates was 0.00228 versus 0.40979 on the retired branch. Fresh wins rose from 31.27% to 31.95% across adjacent windows. The interval includes zero.

**Expected** — Keep sampling and PPO on the unshifted policy while transferring item knowledge.

**Next** — Track paired greedy wins on the ordinary schedule. Reassess combined progress after two EMA half-lives past v30352. Isolating item transfer would require a control.

Reviewed 2026-12-20 · [event-projection](../../docs/archive/schema14/event-projection.md) · [progress](../../docs/evidence/phase3/progress.md) · [event06-drift](../../docs/evidence/event06-drift.csv) · [schema14_event_probe](../../experiments/silent_online/public_ppo/schema14_event_probe.py) · [test_schema14_events](../../experiments/silent_online/public_ppo/test_schema14_events.py) · [check_event_projection](../../scripts/archive/schema14/check_event_projection.py)

### ARCH-15 · Expose Silent sequencing effects on public combat rows

Check whether 16 explicit fields distinguish limited free plays, repeats and target effects while preserving the Schema 14 baseline.

**Observed** — A private v29120 migration retained 86 Adam entries. Both hosts restored all 24 streams. Initial CPU, GPU and desktop outputs matched across migration. Hand processing fell from 13.57 to 2.42 µs per decision. On Helmer with 24 simulators and frozen actors, median elapsed time rose 2.03% versus baseline. Both 16-field versions gave identical frames, 2.51% larger than baseline. The staged package preserved sampled and greedy EMA receipts on one seed. Helmer activated 16 fields and three adaptive losses together at v29488. The v29492 CPU reload matched exactly for all 24 streams, optimizer and controller. The original is in artifacts/s14-rollback-arch14-v29488. The v29600 removable curse extension preserved all 98 Adam entries and the active sampler. All 24 streams restored twice with identical native FP32 and BF16 logits.

**Expected** — Explicit effects may improve sequencing after learning. Initial parity cannot establish a policy gain.

**Next** — Track fresh games, throughput, gradient alignment and paired greedy EMA after the combined change.

Reviewed 2026-12-19 · [schema14-sequencing](../../docs/archive/schema14/schema14-sequencing.md) · [arch15-helmer](../../docs/evidence/arch15-helmer.json) · [schema14_sequence_bundle](../../experiments/silent_online/public_ppo/schema14_sequence_bundle.py) · [schema14_sequencing](../../experiments/silent_online/public_ppo/schema14_sequencing.py) · [schema14_sequence_lane](../../experiments/silent_online/public_ppo/schema14_sequence_lane.py) · [schema14_sequence_migrate](../../experiments/silent_online/public_ppo/schema14_sequence_migrate.py) · [schema14_sequence_replay](../../experiments/silent_online/public_ppo/schema14_sequence_replay.py) · [schema14_curses](../../experiments/silent_online/public_ppo/schema14_curses.py) · [schema14_curse_stage](../../experiments/silent_online/public_ppo/schema14_curse_stage.py) · [test_schema14_curses](../../experiments/silent_online/public_ppo/test_schema14_curses.py) · [schema14_sequence_check](../../experiments/silent_online/public_ppo/schema14_sequence_check.py) · [test_schema14_sequence_migrate](../../experiments/silent_online/public_ppo/test_schema14_sequence_migrate.py) · [test_schema14_sequence_host](../../experiments/silent_online/public_ppo/test_schema14_sequence_host.py) · [test_schema14_sequencing](../../experiments/silent_online/public_ppo/test_schema14_sequencing.py) · [test_schema14_sequence_engine](../../experiments/silent_online/public_ppo/test_schema14_sequence_engine.py) · [OfflineSequencing](../../experiments/silent_online/public_ppo/patch-v0114/OfflineSequencing.cs)

### REG-10 · Check learner-only HL-Gauss values on Schema 14

Large critic errors can reduce policy updates through the shared gradient clip.

**Observed** — Live from v16816 after verified offline migration (bit-exact actor/EMA/behavior, interior value error <= 5.3e-5, 80/86 Adam entries kept, scalar rollback set artifacts/s14-rollback-hlgauss-v16816). First three live updates (v16816-v16818) dropped clipped_steps from 4-5/24 to 0/24, peak_grad_norm from 0.68-2.90 to 0.32-0.37, and value_drift from ~0.05 to 0.02-0.03 with zero out-of-support rows and matched ~10s update time.

**Expected** — Bounded logit gradients may reduce clipping while retaining calibrated bootstrap estimates.

**Next** — Compare 64+ live HL-Gauss updates and next paired EMA evaluations against the pre-v16816 scalar baseline.

Reviewed 2026-12-16 · [schema14-hl-gauss](../../docs/archive/schema14/schema14-hl-gauss.md) · [test_schema14_hl_gauss](../../experiments/silent_online/public_ppo/test_schema14_hl_gauss.py)

### CKPT-02 · Bound Schema 14 resume storage

The old version sweep missed irregular checkpoints and retained every 512th save indefinitely.

**Observed** — At v9920 the dry run and execution agreed on 14 retired files. Seven CPU tests passed. Full native resumed with 24 hosts and three verified updates.

**Expected** — Time buckets should bound unpinned full saves independently of training speed.

**Next** — Check steady state after a week and separate log growth from checkpoints.

Reviewed 2026-12-15 · [schema14_interfaces](../../docs/archive/schema14/schema14_interfaces.md)

### ARCH-14 · Separate full-game and practice context

Identical combat observations can have different objectives in practice and full games.

**Observed** — At v12352 the offline conversion preserved 24 streams and 85 Adam states. The three public weight sets matched on 24 menu and mode cases each. Live switch at v12560, full native verified over three updates.

**Expected** — Mode-specific context may improve transfer to full games. Playing strength remains unmeasured.

**Next** — Track full-game EMA and mode counts on the scheduled panels.

Reviewed 2026-12-16 · [schema14-mode](../../docs/archive/schema14/schema14-mode.md)

### ARCH-13 · Expose public route, rest and unknown room features

Give the public actor the route trade-offs and healing opportunity cost missing in RL-06.

**Observed** — Offline route terms on 508/508 options and 99/99 unknown rooms across 340 saved menus. A private v9776 migration restored all 24 streams twice, plus four complete greedy games with five HEAL filters. Live v9824 to v9856 confirmed 24 streams and all 37 new presence embeddings updated.

**Expected** — Better macro decisions remain unmeasured.

**Next** — Compare the first post-v9824 paired EMA with v9728. Monitor mixed elite forks and actual zero-benefit rests.

Reviewed 2026-12-15 · [schema14-macro](../../docs/archive/schema14/schema14-macro.md)

### PERF-07 · Schema 14 full speed and desktop inference

Can the same phase 2 rollout sustain over 4,500 unique decisions per second, and can batched GPU inference free CPU time in desktop mode?

**Observed** — At v6032 two retries exhausted commit margin and a later attempt hit 3.93 GiB RAM. Serial desktop passed the three-update CPU checkpoint comparison and published v6048 after 16 updates at 1,300/s over 15 intervals. Desktop workload decreased during verification. GPU desktop requested after the full segment stopped before v6016 with 7.10 GiB commit free. Recovery point v5952. At v5904 the paired EMA job resumed v5760 from 169 of 192 pairs. Fourteen reduced updates had at least 11.83 GiB free commit. Both reports reached the catalog and eight-group native dispatch resumed in the same process at metric row v5918. This tested the remaining 23 pairs plus valuation, not a complete panel from scratch. Desktop GPU reached a clean v5728 checkpoint for the requested return to native full speed. Desktop GPU published v5664 with shared practice, then lost two tails to Windows commit pressure. Implemented smaller desktop slices, idle cache release and 16-update saves. Lowered desktop-only restart margins by 1.5 GiB each after the previous gate blocked recovery. GPU desktop published v5680 after 16 updates with 4.66 GiB physical and 8.14 GiB commit minima and 2,098/s warm. First desktop GPU trial reached 2,066/s over nine concurrent intervals before a RAM guard. No new checkpoint. Native overlap sustained 4,856/s on 4,718,592 decisions with two saves and a worker recycle. The two overlapping 64-interval windows reached 4,809/s and 4,992/s after 4,135/s on opt2 and 4,370/s on opt3. All 31,779 terminal reports reconciled. The GPU matched 768 menus but slowed full-speed collection. Desktop GPU saved 20.7% CPU per decision at 11.2% lower collection speed without a concurrent learner.

**Expected** — The shorter CPU workload may help desktop responsiveness. Steady desktop training, foreground latency and memory savings are unverified.

**Next** — Return to full native at the requested v6048 handoff. Recheck desktop margins over a longer game session when requested. Reopen full-speed GPU work if larger batches can plausibly offset dispatch latency and learner contention.

Reviewed 2026-12-14 · [perf07](../../docs/archive/perf-legacy/perf07.md) · [perf07-live](../../docs/evidence/perf07-live.json) · [perf07-trial](../../docs/evidence/perf07-trial.json) · [perf07_receipts](../../scripts/archive/perf_legacy/perf07_receipts.py) · [perf07_compare](../../scripts/archive/perf_legacy/perf07_compare.py) · [perf07_workers](../../scripts/archive/perf_legacy/perf07_workers.py) · [perf07_gpu](../../scripts/archive/perf_legacy/perf07_gpu.py) · [perf07_joint](../../scripts/archive/perf_legacy/perf07_joint.py) · [perf07_window](../../scripts/archive/perf_legacy/perf07_window.py) · [schema14_overlap](../../experiments/silent_online/public_ppo/schema14_overlap.pyx) · [schema14_gfx](../../experiments/silent_online/public_ppo/schema14_gfx.py) · [test_schema14_gfx](../../experiments/silent_online/public_ppo/test_schema14_gfx.py) · [test_schema14_desktop](../../experiments/silent_online/public_ppo/test_schema14_desktop.py) · [schema14_shard](../../experiments/silent_online/public_ppo/schema14_shard.py) · [schema14_packed](../../experiments/silent_online/public_ppo/schema14_packed.py) · [test_schema14_optional_opening](../../experiments/silent_online/public_ppo/test_schema14_optional_opening.py)

### PERF-06 · Schema 14 collection and practice restoration

Can private map saves or CPU packing reduce end-to-end update time without changing practice selection, RNG, legal menus or resume?

**Observed** — From v4592 combined save restore, first-choice fixes, CPU packer, guarded singleton and BF16 hidden head projections. Phase 2, 14 warm intervals without drains, 2,812.5 to 3,651.1 unique decisions/s (+29.8%). Including the v4608 process recycle across 16 intervals, 3,152.1/s. Learner 12.378 s, total 13.462 s per generation. 0 rejected starts. Earlier probes: 2,765 unique decisions/s across v4516–4579 including a checkpoint. All 20,840 non-practice rows on reserved lanes matched fresh games. Six isolated openings took 455.11 ms to replay versus 59.23 ms with capture and restore. Two additional map fixtures checked Gambling Chip and second-boss history. The frozen packer saved 10.43% in its actor scope. A subsequent map restore mismatch stopped training before publication. Added same-ticket prefix verification on resume from v4608.

**Expected** — 4,500/s requires both collection and learner below 10.923 seconds including amortized overhead. No isolated live attribution.

**Next** — Track full 64-update windows, fallback frequency and learner contention. Preserve both pinned bundles and opening rules.

Reviewed 2026-12-14 · [perf06](../../docs/archive/perf-legacy/perf06.md) · [perf06](../../docs/evidence/perf06.json) · [perf06_workers](../../scripts/archive/perf_legacy/perf06_workers.py) · [perf06_restore](../../scripts/archive/perf_legacy/perf06_restore.py) · [perf06_compare](../../scripts/archive/perf_legacy/perf06_compare.py) · [schema14_save](../../experiments/silent_online/public_ppo/schema14_save.py) · [test_schema14_save](../../experiments/silent_online/public_ppo/test_schema14_save.py) · [perf06-live](../../docs/evidence/perf06-live.json)

### CKPT-01 · Preserve complete lagged checkpoints

EMA evaluation can succeed after losing the previous behavior policy required for continuation.

**Observed** — Four of 36 main boundaries retained both pinned weights. The previous EMA cleanup rule omitted older predecessors. The v10941 start archive retains the matching pair and historical protocol. The offline monitor review passed 84 cases including a failed EMA handoff and two competing processes. At v25192 the eight-hour preview retained all 69 boundaries. All 37 intact and 32 historically incomplete rows matched after restart. The offline pruner (5fd6460e) passed 150 tests and removed only the aged v24832 set from a private copy (121.9 MB reclaimed); both remaining pairs loaded and both optimizer CRC checks passed. The v25519 main dry run retained all 74 boundaries with zero candidates. Activated in steps 2 and 4 of the existing 2h EMA scheduled task (prompt SHA-256 a09d3444...) with schedule and safety guards unchanged.

**Expected** — At the v21618 size, 24 additional checkpoint sets need about 2.74 GiB before logs and temporary files.

**Next** — Report the outcome of the first ordinary 2h EMA pruning check (including zero-candidate runs) to the lead. Keep all safety stops, pin register (docs/checkpoint-pins.json) and restart ownership intact.

Reviewed 2026-12-13 · [schema13-checkpoint-retention](../../docs/archive/schema13/schema13-checkpoint-retention.md) · [checkpoint-inventory-v21618](../../docs/evidence/checkpoint-inventory-v21618.json) · [checkpoint_inventory](../../experiments/silent_online/public_ppo/checkpoint_inventory.py) · [test_checkpoint_inventory](../../experiments/silent_online/public_ppo/test_checkpoint_inventory.py) · [monitor_preflight](../../experiments/silent_online/public_ppo/monitor_preflight.py) · [test_monitor_preflight](../../experiments/silent_online/public_ppo/test_monitor_preflight.py) · [checkpoint_retention_preview](../../scripts/archive/schema13/checkpoint_retention_preview.py) · [test_checkpoint_retention_preview](../../scripts/archive/schema13/test_checkpoint_retention_preview.py) · [checkpoint-pins](../../docs/checkpoint-pins.json) · [checkpoint_retention_prune](../../scripts/archive/schema13/checkpoint_retention_prune.py) · [test_checkpoint_retention_prune](../../scripts/archive/schema13/test_checkpoint_retention_prune.py)

### AUX-02 · Adaptive combat and double-boss forecasts for Schema 14

Share fight and chain outcomes with the policy through training gradients while preserving public inference and PPO rewards.

**Observed** — Helmer measured 4,411 decisions/s with the three objectives versus 4,740 after the normal restart (-6.9%). All six private updates and the private GPU reload passed. The main run resumed the original v29392. Win rate is unknown. Helmer activated 16 fields and three adaptive losses together at v29488. The v29492 CPU reload matched exactly for all 24 streams, optimizer and controller. The original is in artifacts/s14-rollback-arch14-v29488.

**Expected** — Improve greedy wins per decision through short and long combat forecasts.

**Next** — Track fresh games, throughput, gradient alignment and paired greedy EMA after the combined change.

Reviewed 2026-12-19 · [schema14-aux234](../../docs/archive/schema14/schema14-aux234.md) · [schema14_sequence_aux](../../experiments/silent_online/public_ppo/schema14_sequence_aux.py)

### PERF-04 · Validate full-speed PPO optimizations before rollout

The fastest private configuration has not been validated against the saved main configuration over sustained training.

**Observed** — After a receipt error and two gradient stops, deterministic B matched 9,216 actor decisions and all three gradient checks. The restart completed four updates. Full speed resumed from v21618.

**Expected** — Operational speed will be observable during training. No matched speedup estimate is planned.

**Next** — Monitor sustained throughput, memory and restore errors through segment recycling. Verify three new updates after every temporary pause. Report any restart blocker.

Reviewed 2026-12-13 · [perf04](../../docs/archive/perf-legacy/perf04.md) · [perf04](../../experiments/silent_online/public_ppo/perf04.py) · [test_perf04](../../experiments/silent_online/public_ppo/test_perf04.py) · [performance-v21618](../../docs/archive/schema13/performance-v21618.md) · [ppo-closeout-v21618](../../docs/archive/schema13/ppo-closeout-v21618.md) · [refresh03](../../docs/evidence/refresh03.json)

### RL-01 · Targeted combat practice

The player rarely trains on late bosses in isolation.

**Observed** — After the v10587 failure, the second practice boss accepts a pending card reward only on the verified victory path (3c4c3af). Full-speed recovery from v10560 passed v10589. At v6528 adopted silent-mix-v2. First 16 updates recorded 1,980/5,812 Act 3 boss draws and five rejected starts. Verified v6544 stream digests and draw plan. Tested 108 generated openings and a controlled double boss replay through victory. No strength result. At v5648 configured six practice lanes with a shared boss bank after 10,711/12,678 practice wins. Legacy migration and injected replay tested. Eight host cases passed including an opening card choice and second-boss evidence. Six complete prefixes matched across 85 states per path. Opening tests cover second-boss history, in-combat card selection, old queues and resume mid-selection. STS2 Notes v4527 reconciled 140 fresh receipts with 302 endings and 162 practices. v4032–4193 won 15,178/17,402 practice fights. Enabled uncertainty plus survivor HP cost with 25% uniform selection from v4224. At v4096 sampled and greedy each won 0/192, mean floors 23.34 and 26.63. Added prefix replay overlap from v4144. Schema 14 v4032 enabled single fights. First three generations had 2369, 3072 and 3072 practice decisions. No strength result yet. Schema 13 history follows. At 669 updates from v25781, ordinary vs practice won 518 vs 524 of 4,096 paired games. Midpoint 127 vs 123 of 1,024. Boss crossover on 96 entries from 48 shared seeds yielded 63 vs 68 clears. Both played better on ordinary entries. Practice favored HEAL more on identical menus. Main resumed at v27268. Archived heads are separate. Synthetic combat policy gradients bypassed the macro MLP while continuation trained the macro critic. The v4608 evaluation yielded at 4.976 GiB free RAM. Scheduled paired EMA now preserves completed games across retries. Four recovery tests passed. The v4096 reports omitted item contrasts. Added public EMA inventory scoring and receipt-checked backfill. Five offline valuation tests passed. The v4096 replay matched 38 original receipts. Both 48-state public EMA panels reproduced their baseline values within 1.5e-7. The API returned 321/311 card variants, 136/139 relics and 47/48 potions for greedy/sampled.

**Expected** — More practice on uncertain fights may improve survival at the cost of fewer deck decisions.

**Next** — Compare generated versus real coverage, paired boss progress and retained fresh decisions after v6528. Monitor supported draws, selected versus available difficulty, actual practice survival and fresh-game outcomes before changing the share.

Reviewed 2026-12-15 · [combat_practice](../../docs/combat_practice.md) · [combat-practice-selection-v25519](../../docs/evidence/combat-practice-selection-v25519.json) · [combat-practice-volume-v25395](../../docs/evidence/combat-practice-volume-v25395.json) · [combat-practice-v21618](../../docs/evidence/combat-practice-v21618.json) · [combat-practice-native-v21618](../../docs/evidence/combat-practice-native-v21618.json) · [combat_practice_run](../../experiments/silent_online/public_ppo/combat_practice_run.py) · [test_combat_practice](../../experiments/silent_online/public_ppo/test_combat_practice.py) · [silent-training-v17941](../../docs/archive/schema13/silent-training-v17941.md) · [ideas](../../docs/ideas.md) · [private-learning](../../docs/archive/schema13/private-learning.md) · [learning_pair](../../scripts/archive/schema13/learning_pair.py) · [test_learning_pair](../../scripts/archive/schema13/test_learning_pair.py) · [schema14_practice](../../experiments/silent_online/public_ppo/schema14_practice.py) · [test_schema14_practice](../../experiments/silent_online/public_ppo/test_schema14_practice.py) · [schema14_eval](../../experiments/silent_online/public_ppo/schema14_eval.py) · [schema14_eval](../../scripts/schema14_eval.ps1) · [schema14_report](../../experiments/silent_online/public_ppo/schema14_report.py) · [schema14_selection](../../experiments/silent_online/public_ppo/schema14_selection.py) · [schema14-migration-audit](../../docs/archive/schema14/schema14-migration-audit.md) · [test_schema14_eval](../../experiments/silent_online/public_ppo/test_schema14_eval.py) · [schema14_valuation](../../experiments/silent_online/public_ppo/schema14_valuation.py) · [test_schema14_valuation](../../experiments/silent_online/public_ppo/test_schema14_valuation.py)

### BUG-01 · Complete selected campfire upgrades

Repeated cancellation exhausted the decision budget.

**Observed** — Binding upgrades entered main at v19926. The matched panel recorded zero cancellations.

**Next** — Reopen if a legal upgrade loops or Miniature Tent loses a legal action.

Reviewed 2026-12-12 · [schema13-campfire](../../docs/archive/schema13/schema13-campfire.md)

### BUG-03 · Avoid false long-run labels in practice

Isolated encounters do not observe a full run.

**Observed** — Unavailable long-term targets are masked for isolated normal and elite fights.

**Next** — Recheck target masks when adding practice categories.

Reviewed 2026-12-12 · [schema13-experiments](../../docs/archive/schema13/schema13-experiments.md)

### REG-08 · Refresh both critic labels before fitting the rollout

Two frozen updates suggested that stale value targets drive reversal. Test local refresh with ordinary replay and optimizer cadence.

**Observed** — Local refresh passed all three gates over six measured GPU updates per arm. Absolute combat value return fell 93.6%, policy motion retained 94.6% and speed retained 105.9%. Policy retracing remained 88.4%. No strength measurement. Local refresh resumed from v21618 after a private restart at v21621. On the same historical menus, mean raw combat TV fell from 10.31% in four late baseline pairs to 5.54% in 29 later main pairs. The only post-switch 8- and 16-step examples retraced 59.9% and 52.4%. No post-switch 2- or 4-step triplet survived.

**Expected** — Sparse corrections may preserve much of the effect with fewer evaluations. Actor bootstraps at cuts could limit that benefit on encounter replays.

**Next** — Keep clipping and cadence. Reopen for consecutive post-switch blocks under separate permission. Check held-out errors separately and require independent win evidence for changes.

Reviewed 2026-12-13 · [reg08-refresh](../../docs/archive/schema13/reg08-refresh.md) · [schema13-critic-update](../../docs/archive/schema13/schema13-critic-update.md) · [reg08](../../scripts/archive/schema13/reg08.py) · [reg08_refresh](../../scripts/archive/schema13/reg08_refresh.py) · [test_reg08](../../scripts/archive/schema13/test_reg08.py) · [reg08-local01](../../docs/evidence/reg08-local01.json) · [reg08_report](../../scripts/archive/schema13/reg08_report.py) · [test_reg08_report](../../scripts/archive/schema13/test_reg08_report.py) · [refresh03](../../docs/evidence/refresh03.json) · [reg08_panel](../../scripts/archive/schema13/reg08_panel.py) · [reg08_policy](../../scripts/archive/schema13/reg08_policy.py) · [test_reg08_policy](../../scripts/archive/schema13/test_reg08_policy.py) · [reg08-policy](../../docs/archive/schema13/reg08-policy.md) · [reg08-policy-v24704](../../docs/evidence/reg08-policy-v24704.json)

## Closed trials

### GNS-02 · Compare batch size and learning rate on the frozen v4381 rollout

Which setting preserves held-out surrogate improvement and reduces shuffle sensitivity at equal row count?

**Observed** — Cancelled before GPU use. The user selected the direct SCRATCH-03 continuation.

**Expected** — User approved a private GPU window at the v4608 boundary. Restore v4381 independently for each of two shuffles and five batch/rate pairs (4096 at 150 or 125, 8192 at 150, 175 or 212 micro-units). Use two epochs over 90,112 rows and 8,192 fixed held-out rows. Stop on nonfinite results, resource failure, lost guardian or a 14-minute replay budget.

**Next** — No private GPU window or STOP is needed.

Reviewed 2026-12-28 · [s15_noise_arms](../../scripts/s15_noise_arms.py) · [s15_noise_guard](../../scripts/s15_noise_guard.py) · [gns01](../../docs/evidence/gns01.md)

### GNS-01 · Measure gradient agreement and batch-order sensitivity from v4381

Does doubling effective rows reduce order sensitivity while preserving useful policy motion compared with reducing both rates?

**Observed** — Frozen actor gradient mean cosine rose from 0.04279 to 0.08024 when averaging pairs of 4,096-row gradients. Estimated noise scale was 97,546 and 94,594 rows respectively on one v4381 rollout. This measures pre-clip agreement only. Optimizer replay was deferred.

**Expected** — Recollect a synchronous 98,304-row rollout from verified v4381 on CPU. Measure frozen pre-clip gradient agreement. Compare two balanced shuffles per setting over two epochs, holding out 8,192 rows. Keep live weights and optimizer untouched.

**Next** — Consider a separately approved equal-row optimizer replay against a lower-rate control. No live change follows from this measurement.

Reviewed 2026-12-27 · [gns01](../../docs/evidence/gns01.md) · [s15_noise](../../scripts/s15_noise.py) · [s15_noise_probe](../../scripts/s15_noise_probe.py) · [s15_noise_arms](../../scripts/s15_noise_arms.py)

### PERF-19 · Measure selective INT8 in full Schema 15 rollouts with concurrent PPO

How much of the PERF-18 inference gain survives simulation, queueing and GPU learning, and how far does the rollout policy move?

**Observed** — INT8 in both feedforward projections won all nine warm pairs at v4100 and v4127. Throughput rose from 3,402 to 3,557 decisions/s (+4.57%, or +3.72% including first cycles). On 6,656 sampled menus, mean population-weighted KL was 0.000347 and the estimated top-action change rate was 0.68%. All 22 private updates were finite. The first healthy live BF16 update arrived 22m38s after STOP.

**Expected** — Pair the production BF16 actor and selective INT8 at two checkpoint starts in opposite orders. Keep full 24-lane collection and concurrent BF16 learning. Include the verified production restart in a 25-minute pause.

**Next** — Keep production BF16. The gain would disappear if learning progress per decision fell by about 4.37%. Long-run sample efficiency and playing strength remain unmeasured.

Reviewed 2026-12-27 · [perf19](../../docs/evidence/perf19.md) · [perf19](../../docs/evidence/perf19.json) · [README](../../scripts/precision15/README.md)

### PERF-18 · Screen INT8 native inference and FP8 policy products on Schema 15

Can the Ryzen 9800X3D and RX 9070 XT use lower precision to speed up the public actor and policy gradients while preserving the frozen v4096 policy?

**Observed** — Across 366 scored menus, feedforward-only INT8 increased eight-worker actor throughput by 21.5% in paired rounds with zero greedy changes and mean KL 0.000205. All eligible affine INT8 projections gained 47.8% with six changes. FP8 products ran faster with preconverted inputs, but packed policy forward and backward rose from 80.39 ms to 82.79 ms for feedforward FP8 and 84.14 ms for encoder FP8. No combined replay saved wall time. Live training resumed in BF16.

**Expected** — Test frozen actor fidelity, native CPU timing, FP8 scaling and transpose costs, gradient error and concurrent replay in one pause of at most 45 minutes.

**Next** — See PERF-19 for the paired rollout test of feedforward-only INT8. Keep BF16. Revisit FP8 if fused conversion and layout handling can reduce the measured overhead.

Reviewed 2026-12-27 · [perf18](../../docs/evidence/perf18.md) · [perf18](../../docs/evidence/perf18.json) · [README](../../scripts/precision15/README.md)

### SCRATCH-01 · Bounded Schema 15 cold-start check from random weights with Hybrid NorMuon

How quickly does Schema 15 learn Silent A10 from random weights?

**Observed** — At v512 the learner had processed 50,331,648 fresh decisions with no practice, seed replay or nonfinite updates. Median throughput was 3,938.8 decisions/s. At 45–50M, Act 2 clear reached 9.88% and mean floor 25.09. Schema 14 reached 8.64% and 25.12 at 190–200M. On Block 1 at v512, raw won 2/192 and both EMA policies won 0/192. The comparison measures early progression only.

**Expected** — Compare fresh progress at v256 and v512 with the historical Schema 14 curve. Use Hybrid NorMuon and Adam at 2e-4, temperature 1, two epochs, 8-row shuffling, 512-row microbatches and 4,096 effective rows. Evaluate raw, 5M EMA and 40M EMA on the same 192 seeds.

**Next** — The fresh-only screen ended at v512. Track the scratch continuation with practice separately.

Reviewed 2026-12-26 · [scratch01](../../docs/evidence/scratch01.json) · [trunk_ablation](../../docs/evidence/trunk_ablation.json) · [adam01](../../docs/evidence/adam01.json) · [perf17](../../docs/evidence/perf17.md)

### TRUNK-02 · Split combat and macro actors with detached critic and 8-row shuffling on pass-6

Do cross-domain shared-trunk interference and 512-row contiguous block shuffling explain the pass-6 Schema 15 PPO regression?

**Observed** — At v51 (3,805,078 fresh, 955,397 practice, 253,029 seed_replay decisions; 3,330.3/s median), Block 1 raw fell to 74/192 (-15.63 pp vs 104, 95% CI -22.92 to -7.81, p=0.00018) and EMA to 95/192 (-4.69 pp, p=0.093). Safety raw was 77 vs 84 (-3.65 pp, p=0.457). Isolating actor_macro protected macro metrics (Smith 53.7%, Act 2 HP 41.6%, Elites 3.89) and 8-row shuffling cut minibatch advantage SD 65.1%, yet Act 3 clear fell to 55.2% and fresh sampled wins declined from 21.77% (v0-v24, 658/3022) to 19.11% (v25-v50, 604/3160; overall 1262/6182).

**Expected** — Clone pass-6.pt into separate actor_combat and actor_macro with detached critic context and 8-row sequence shuffling across all 24 lanes per Adam step; plain Adam eps=1e-5, LR 1e-5 to 5e-5, T=1.0, two critic warmups; evaluate raw and EMA on 192 paired Block 1 and Safety seeds at v51.

**Next** — Stopped at v51. The combined intervention did not recover raw wins. This comparison cannot isolate shuffling from actor separation.

Reviewed 2026-12-26 · [trunk_ablation](../../docs/evidence/trunk_ablation.json) · [adam01](../../docs/evidence/adam01.json) · [perf17](../../docs/evidence/perf17.md)

### TRUNK-01 · Detach critic gradients from shared actor trunk on pass-6

Do critic gradients flowing into the shared actor trunk cause the pass-6 Schema 15 PPO regression under plain Adam and T=1?

**Observed** — At v51 (3,806,581 fresh, 951,745 practice, 255,178 seed_replay decisions; 3,392.8/s median), Block 1 raw fell to 82/192 (-11.46 pp vs 104, 95% CI -19.27 to -3.65, p=0.0071) and EMA to 101/192 (-1.56 pp, p=0.690). Safety raw dropped to 64 vs 84 (-10.42 pp, p=0.0091), triggering strength_stop. Elites fell to 3.43, Smith to 49.2%, Act 3 clear to 60.3%, and fresh sampled games won 1255/6215 (20.19%).

**Expected** — Detach policy.context before critic forward on pass-6.pt (verified 0.0 critic gradient on actor params) with the ADAM-01 recipe (plain Adam eps=1e-5, LR 1e-5 to 5e-5, T=1.0, two critic warmups) and evaluate raw and EMA at v51.

**Next** — Stopped at v51 on the safety panel. Detaching critic gradients alone did not prevent the observed decline.

Reviewed 2026-12-26 · [trunk_ablation](../../docs/evidence/trunk_ablation.json) · [adam01](../../docs/evidence/adam01.json) · [perf17](../../docs/evidence/perf17.md)

### ADAM-01 · Test plain Adam and unit temperature together on the pass-6 student

Does the pass-6 Schema 15 policy retain 104/192 Block 1 wins through v256 with Adam and T=1?

**Observed** — Block 1 raw/EMA wins were 79/101, 83/96 and 64/89 at v51/128/256 versus 104/192 initially. Paired v256 changes were -20.83 pp (95% CI -28.65 to -13.02) and -7.81 pp (-15.10 to -0.52). Safety at v51 was 67 vs 84, above the -10 pp stop threshold. Fresh sampled games won 6314/32931. MissingShiv forced a v64 restart. Eight discarded updates are costed separately, incomplete collection unknown. Only aggregate value drift was recorded, no act-specific bias or drift. Elite counts refer to Block 1. The v51 main reference uses the T0.5 control. KICK-02 diverged after v128.

**Expected** — One private PERF-17 run, two critic warmups, Adam eps 1e-5, LR 1e-5 to 5e-5 over 63 policy updates, T=1 for sampling and loss, no teacher KL. Retain the main entropy and lambda settings. Compare raw and EMA separately on 192 paired seeds at v51, v128 and v256.

**Next** — Stopped at v256. No promotion or final panel. The joint intervention failed to preserve strength. Check shared-trunk interference before another long run. Neither variable is isolated.

Reviewed 2026-12-25 · [adam01](../../docs/evidence/adam01.json) · [perf17](../../docs/evidence/perf17.md) · [README](../../docs/evidence/kick02/README.md)

### PERF-17 · Integrate S15 native projection, streaming forest, AVX-512 memo actor, and pinned transfers

Can integrating PERF-14/16, s15-hj-perf streaming forest/memo/pinned transfers, and Zen 5 AVX-512 kernels push sustained 24-lane S15 training throughput above 3,000 decisions/s while keeping v512 resumable?

**Observed** — Integrated into schema15/. Uninstrumented 24-lane + RX 9070 XT warm updates (v4-v7) rose from 2,590 to 3,216 decisions/s (+24.2%, -7.38 s/update; v7 hit 3,340/s). Overlapped learner time dropped from 28.29 to 24.18-25.14 s (stage_and_target_s 8.89 to 3.64-4.02 s, ceiling 3,894-4,046/s). Exact 405-decision replay, native AVX-512 parity gate (fp32 8.94e-8, bf16 KL 3.51e-8), ROCm forest gate, GPU readback, 103 CPU tests, and read-only v512 restore all passed.

**Expected** — Combine proven isolated collection and learner transfer wins with Zen 5 AVX-512 BF16 actor and C++ staging optimizations without changing the public manifest or checkpoint format.

**Next** — Ready for the next approved S15 training resume from v512. Further gains toward 4,000/s require optimizing the shared schema14 wire/frame layer or C# simulator host.

Reviewed 2026-12-24 · [perf17](../../docs/evidence/perf17.md) · [stream_forest](../../experiments/silent_online/public_ppo/schema15/stream_forest.h) · [stream_forest](../../experiments/silent_online/public_ppo/schema15/stream_forest.py) · [memo_records](../../experiments/silent_online/public_ppo/schema15/memo_records.h) · [block_transfer](../../experiments/silent_online/public_ppo/schema15/block_transfer.py) · [combat_projection](../../experiments/silent_online/public_ppo/schema15/combat_projection.h) · [schema15_native](../../experiments/silent_online/public_ppo/schema15/schema15_native.cpp)

### SIGNAL-01 · Estimate update value on independent completed games

Which policy changes predict better terminal outcomes, and can action corrections reduce the uncertainty per hour?

**Observed** — On 5,945 scoring games the squared-loss gain was -0.00287 (95% CI -0.00460 to -0.00114).

**Expected** — Compare a centered advantage readout and a matched PPO step on independent games with public and privileged baselines.

**Next** — Retire this readout.

Reviewed 2026-12-25 · [results](../../docs/evidence/signal/results.md) · [results](../../docs/evidence/signal/results.json) · [resume](../../docs/evidence/signal/resume.md) · [overnight](../../docs/evidence/signal/overnight.md) · [overnight](../../docs/evidence/signal/overnight.json) · [README](../../docs/evidence/signal/README.md) · [README](../../docs/evidence/kick02/README.md)

### SIGNAL-02 · Measure the interaction between strategic choices and combat sampling

Does the better rest-site choice depend on how the player will fight?

**Observed** — Among 7,250 reached rests, greedy combat gained 5.75 points. The Smith versus Heal interaction remained inconclusive.

**Expected** — Randomize Smith versus Heal and greedy versus sampled combat. Estimate the interaction on full-game victory.

**Next** — Keep the rest policy unchanged.

Reviewed 2026-12-25 · [results](../../docs/evidence/signal/results.md) · [results](../../docs/evidence/signal/results.json) · [resume](../../docs/evidence/signal/resume.md) · [overnight](../../docs/evidence/signal/overnight.md) · [README](../../docs/evidence/signal/README.md) · [schema13-campfire-swap](../../docs/archive/schema13/schema13-campfire-swap.md)

### SIGNAL-03 · Test randomized acquisition of rarely chosen cards

Can randomized evidence support a better public choice where the incumbent almost always declines?

**Observed** — The frozen selector gained 0.50 points over skipping across 3,627 scoring starts (95% CI -0.88 to +1.88).

**Expected** — Score a public selector on independent randomized games against both fixed choices and report the full-population effect.

**Next** — Keep the acquisition rule unchanged.

Reviewed 2026-12-25 · [results](../../docs/evidence/signal/results.md) · [results](../../docs/evidence/signal/results.json) · [resume](../../docs/evidence/signal/resume.md) · [overnight](../../docs/evidence/signal/overnight.md) · [README](../../docs/evidence/signal/README.md) · [cards](../../docs/evidence/phase3/cards.md)

### SIGNAL-04 · Separate combat and strategic sampling costs across full runs

How much does greedy combat change wins when strategic choices still explore?

**Observed** — With sampled strategy, greedy combat gained 3.83 win percentage points on the fixed 4,096 pairs (95% CI +0.82 to +6.84).

**Expected** — Run all four public sampling combinations on matched development seeds with frozen KICK-02 raw v128. Fix the primary contrast at 4,096 seed groups.

**Next** — Separate sampling effects from learning gains. Keep production frozen.

Reviewed 2026-12-25 · [results](../../docs/evidence/signal/results.md) · [results](../../docs/evidence/signal/results.json) · [resume](../../docs/evidence/signal/resume.md) · [overnight](../../docs/evidence/signal/overnight.md) · [overnight](../../docs/evidence/signal/overnight.json) · [modes](../../docs/evidence/signal/modes.md) · [README](../../docs/evidence/kick02/README.md)

### KICK-03 · Repeat the KICK-02 training schedule from offline pass 10

Does the lower held-out error at pass 10 help the student retain more wins under PPO?

**Observed** — At v256 raw won 86/192 and EMA 103/192 from 100 at initialization. Pass 6 reached 79 and 97 from 104. All four paired v256 intervals include zero. One verified raw decision cap counted as a loss.

**Expected** — Compare raw and EMA on Block 1 with the pass 6 runs at v51, v128 and v256. Also compare each run against its own starting policy.

**Next** — Stopped at v256 after evaluation. Retain the Escape Plan trace and keep final seeds sealed. No promotion or extension.

Reviewed 2026-12-23 · [README](../../docs/evidence/kick03/README.md) · [eval-v256](../../docs/evidence/kick03/eval-v256.json) · [gameplay](../../docs/evidence/distill01/gameplay.md) · [fading](../../experiments/silent_online/public_ppo/schema15/fading.py) · [no_entropy](../../experiments/silent_online/public_ppo/schema15/no_entropy.py)

### DISTILL-02 · Compare greedy play at passes 6 and 10 against the frozen teacher

Did lower validation errors after four extra offline passes transfer to more wins on Block 1?

**Observed** — Pass 10 won 100/192, pass 6 won 104/192 and Schema 14 won 117/192. Pass 10 gained 18 wins and lost 22 against pass 6, a net change of −2.08 percentage points with a paired 95% bootstrap interval of −8.33 to +4.17.

**Expected** — Compare pass 10 against pass 6 on identical seeds, with the frozen teacher as a reproducibility check.

**Next** — Keep pass 6 as the reference for the separate KICK-03 PPO retention test.

Reviewed 2026-12-23 · [gameplay](../../docs/evidence/distill01/gameplay.md) · [block1](../../docs/evidence/distill01/block1.json) · [distill_eval](../../experiments/silent_online/public_ppo/schema15/distill_eval.py) · [schema15_eval_milestone](../../scripts/schema15_eval_milestone.py)

### DISTILL-01 · Continue the original Schema 15 student through offline pass 10

How much does imitation of the Schema 14 teacher improve on held-out decisions if the student keeps training at the final Adam learning rate?

**Observed** — Pass 10 reduced mean KL from 0.079908 at pass 6 to 0.072981. Both domain KLs and all six value RMSEs improved despite a temporary reversal at pass 9. Neither original gate passed.

**Expected** — Compare combat and macro KL separately against pass 6 on the same validation split. Check all six value errors for regressions.

**Next** — Stopped at pass 10. DISTILL-02 compared the two checkpoints against the teacher on Block 1.

Reviewed 2026-12-23 · [README](../../docs/evidence/distill01/README.md) · [distill_train](../../experiments/silent_online/public_ppo/schema15/distill_train.py)

### KICK-02 · Remove both entropy bonuses from KICK-01 v128

Does removing entropy pressure after distillation preserve raw policy competence as supervision ends?

**Observed** — Through v256 fresh sampled WR rose from 26.49% to 35.44% and mean return from 2.907 to 3.469. Block 1 raw won 79 vs 72 and EMA 97 vs 106 of 192. Both paired intervals include zero. Fixed-panel entropy fell and cumulative KL rose.

**Expected** — If entropy pressure drives the deterioration, the branch should retain more greedy wins than the parent and show smaller entropy growth on identical public states.

**Next** — Retain the v256 comparison and sealed final seeds. The separate private continuation and paired evaluation completed at v512. See project status for local receipts.

Reviewed 2026-12-26 · [README](../../docs/evidence/kick02/README.md) · [comparison](../../docs/evidence/kick02/comparison.json) · [no_entropy](../../experiments/silent_online/public_ppo/schema15/no_entropy.py) · [packed_learner](../../experiments/silent_online/public_ppo/schema15/packed_learner.py) · [schema15_kick_watch](../../scripts/schema15_kick_watch.py) · [schema15_kick_eval](../../scripts/schema15_kick_eval.py) · [schema15_kick_report](../../scripts/schema15_kick_report.py) · [PROJECT_STATUS](../../PROJECT_STATUS.md)

### KICK-01 · Fade online teacher KL after Schema 15 distillation

Can supervision of fresh student choices preserve both domains through PPO and after the teacher leaves?

**Observed** — Raw won 91/192 at v128 and 72/192 at v256 against 104/192 initially and 73/192 for the unanchored v256 control. EMA won 106/192 at v256. The raw retention gate stopped the arm at v256.

**Expected** — Target 20-30% on shared parameters before evaluation. Fade over 128 policy updates. Compare raw and EMA on Block 1 with the v0 and unanchored controls.

**Next** — Retain the original checkpoints and paired evidence for KICK-02. No v512 extension.

Reviewed 2026-12-22 · [README](../../docs/evidence/kick01/README.md) · [schema15_design](../../docs/schema15_design.md) · [fading](../../experiments/silent_online/public_ppo/schema15/fading.py) · [fading_loss](../../experiments/silent_online/public_ppo/schema15/fading_loss.py) · [schema15_kick_watch](../../scripts/schema15_kick_watch.py) · [schema15_kick_eval](../../scripts/schema15_kick_eval.py)

### CROSS-01 · Separate Schema 15 macro and combat drift at v512

Which decision domain accounts for the change in greedy wins relative to v0?

**Observed** — All 576 controls reproduced. Each raw single-domain swap won 84/192 versus 104 at v0. EMA combat with v0 macro won 103 and EMA macro with v0 combat won 95. Raw main effects both measured -9.11 pp. EMA intervals include zero.

**Expected** — Run homogeneous controls before four complete-actor crossovers. Estimate paired factorial effects for raw and EMA separately.

**Next** — Keep training paused. Separate resource acquisition from combat execution in any future held-out confirmation.

Reviewed 2026-12-22 · [README](../../docs/evidence/cross01/README.md) · [results](../../docs/evidence/cross01/results.md) · [schema15_crossover](../../scripts/schema15_crossover.py) · [schema15_crossover_report](../../scripts/schema15_crossover_report.py) · [test_schema15_crossover](../../scripts/test_schema15_crossover.py)

### PERF-16 · Cache one oversized S15 deck pool per lane

Does reusing the immutable public deck pool above 64 rows save exposed time with the real learner?

**Observed** — Exact replay and scored input bytes passed. The full 24-update crossover measured 2818 to 2855 decisions/s (+1.31%). Across 14 usable pairs including the interrupted journal, worker CPU fell 67.5 microseconds per decision but the +0.60% training estimate included zero in its paired interval. No deployment.

**Expected** — PERF-15 modeled 0.53 s saved per update. Compare route-only and route-plus-cache on the same recipe with paired interleaved controls.

**Next** — Keep the cache private. Require a reproducible wall-clock gain before release. Account for worker overlap when evaluating broader pipeline changes.

Reviewed 2026-12-22 · [perf16](../../docs/evidence/perf16.md) · [perf16](../../docs/evidence/perf16.json) · [deck_cache](../../experiments/silent_online/public_ppo/schema15/deck_cache.h) · [perf16_benchmark](../../experiments/silent_online/public_ppo/schema15/perf16_benchmark.py) · [perf16_report](../../experiments/silent_online/public_ppo/schema15/perf16_report.py) · [perf15](../../docs/evidence/perf15.md) · [perf15-stage](../../docs/evidence/perf15-stage.json)

### PERF-15 · Measure redundant S15 collection work with native public odds

Which repeated public rows, feature construction and pre-attention computations still consume exposed time after the route optimization?

**Observed** — Three quiet route-only controls measured 2761 decisions/s and a conditional 3483/s learner ceiling. Across 24251 same-lane pairs, 68.8% of gathered tokens and 88.3% of base rows repeated, with zero identical full boards. Above 64 rows both staging caches bypassed every deck pool. A bounded cache models a 1.51% training gain. Exact pinned replay passed. No deployment.

**Expected** — Compare consecutive within-lane public and packed inputs, count actual cache reuse and measure remaining CPU work under 24-lane learner overlap.

**Next** — If continuing, test bounded per-lane deck-pool staging in isolation with exact differential replay and repeated interleaved controls. Preserve production flags and lane assignment.

Reviewed 2026-12-21 · [perf15](../../docs/evidence/perf15.md) · [perf15](../../docs/evidence/perf15.json) · [perf15-stage](../../docs/evidence/perf15-stage.json) · [perf15-hot](../../docs/evidence/perf15-hot.json) · [perf15-actor](../../docs/evidence/perf15-actor.md) · [perf15-actor](../../docs/evidence/perf15-actor.json) · [perf15_report](../../experiments/silent_online/public_ppo/schema15/perf15_report.py)

### PERF-14 · Qualify public route odds and fused combat projection in isolation

Which native changes save time on the last worker with all 24 lanes and the actual GPU learner?

**Observed** — Seven 24-lane crossover blocks measured 2589 decisions/s for control, 2848 with native odds, 2612 with combat fusion and 2877 with both. Exact recorded replay and shadow checks passed. The separate 24-update stress test completed, but an earlier ROCm assertion remains unexplained. No deployment.

**Expected** — Check exact recorded and differential parity, then compare the control, each port and both ports under balanced concurrent workloads.

**Next** — Prioritize odds for release qualification after investigating the ROCm assertion. Keep the existing lane assignment. Combat fusion has no reliable incremental gain. Defer lower-return work.

Reviewed 2026-12-21 · [perf14](../../docs/evidence/perf14.md) · [perf14](../../docs/evidence/perf14.json) · [perf14-balance](../../docs/evidence/perf14-balance.md) · [perf14-learner](../../docs/evidence/perf14-learner.md) · [perf14_benchmark](../../experiments/silent_online/public_ppo/schema15/perf14_benchmark.py) · [perf14_results](../../experiments/silent_online/public_ppo/schema15/perf14_results.py) · [route_replay](../../experiments/silent_online/public_ppo/schema15/route_replay.py) · [perf13](../../docs/evidence/perf13.md)

### PERF-13 · Measure Schema 15 production collection on the Ryzen 7 9800X3D

Which remaining Python work delays the next update when all 24 lanes overlap the GPU learner?

**Observed** — 47 warm intervals averaged 2590 decisions/s. Collection finished last in all 47, exposing 9.52 s/update. The fixed-learner ceiling is 3458/s. Timers added 4.72% versus internal controls. Public route odds and combat projection lead the modeled gains.

**Expected** — Measure the uninstrumented Phase 4 segment, worker variation, profiling cost and the learner ceiling before selecting native work.

**Next** — If selected, time known-odds route summaries directly, verify public replay parity and remeasure uninstrumented full overlap before considering combat fusion. No optimization deployed.

Reviewed 2026-12-21 · [perf13](../../docs/evidence/perf13.md) · [perf13](../../docs/evidence/perf13.json) · [collection_audit](../../experiments/silent_online/public_ppo/schema15/collection_audit.py) · [collection_report](../../experiments/silent_online/public_ppo/schema15/collection_report.py)

### PERF-12 · Measure BF16 parameter cast reuse and reload costs

Can BF16 conversions be reused across separate backwards within one optimizer step?

**Observed** — CPU fixture casts fell from 2970 to 354 with matching step gradients and checkpoints. The largest projection was 1.3% slower. No production change.

**Expected** — Preserve per-microbatch FP32 accumulation and discard all casts before Adam.

**Next** — Require an exclusive uninstrumented GPU comparison before deployment. Measure staged resume separately.

Reviewed 2026-12-19 · [perf11](../../docs/archive/schema14/perf11.md) · [schema14_perf12](../../experiments/silent_online/public_ppo/schema14_perf12.py)

### PERF-11 · Bound packed ID staging and shrink gather intermediates

Can the packed path reduce transient allocation without changing gradients or adding persistent host buffers?

**Observed** — Full native matched warm learner starts gave 4719 and 4713 decisions/s over 62 intervals each. Allocated GPU memory fell 242 MiB. No reliable speed or system RAM improvement.

**Expected** — Reduce staging and indexing memory with identical decision ordering and no new training state.

**Next** — Track memory through subsequent rotations. See PERF-12 for the overlapping learner and reload budgets.

Reviewed 2026-12-19 · [perf11](../../docs/archive/schema14/perf11.md) · [test_schema14_perf11](../../experiments/silent_online/public_ppo/test_schema14_perf11.py) · [schema14_packed](../../experiments/silent_online/public_ppo/schema14_packed.py)

### PERF-10 · Phase 3 GPU learner profile

Which GPU operations limit the full native learner after PERF-09?

**Observed** — Two synchronized RX 9070 XT updates spent 55% in backward and 27% in forward including probes. Fixed collection timing caps the modeled warm improvement at 4.6%. The pinned v29728 hash matched after the test.

**Expected** — Separate packed attention, embedding gradients and projection costs while preserving main training.

**Next** — Benchmark dense projections and backward with exact gradient checks before changing training. Address memory trips and collection tails for sustained throughput.

Reviewed 2026-12-19 · [perf10](../../docs/archive/schema14/perf10.md) · [perf10](../../docs/evidence/perf10.json) · [schema14_perf10_timing](../../scripts/schema14_perf10_timing.py)

### EVENT-05 · Shared item features and targeted event exploration

Can the actor reuse trained item knowledge and can alternative event choices change outcomes?

**Observed** — Shared IDs changed 10 of 81 top choices at full gain. The 99% trigger covered 434 of 1,172 visits. All 27 baseline receipts matched across 69 continuations.

**Expected** — Test transfer and distinguish exploration from improved decisions.

**Next** — Test expensive targets separately and measure conditional coverage on training menus before any live change.

Reviewed 2026-12-19 · [event-projection](../../docs/archive/schema14/event-projection.md) · [event-exploration](../../docs/evidence/event-exploration.csv) · [event-transfer](../../docs/evidence/event-transfer.csv) · [event_branches](../../scripts/archive/schema14/event_branches.py) · [schema14_event_probe](../../experiments/silent_online/public_ppo/schema14_event_probe.py)

### EVENT-04 · Public consequences across all event families

Can the policy identify each visible transaction and eligible target set?

**Observed** — Offline v29728 conversion covered 71 classes and 101 gift rules. Native FP32 and BF16 logits matched on 81 screens. All 24 streams restored twice. A synthetic item gradient followed the potion under reordering.

**Expected** — Resolve duplicate potion offers without exposing future outcomes.

**Next** — Measure policy gains after learning on held-out item combinations and fresh seeds before attributing strategic improvement.

Reviewed 2026-12-19 · [event-projection](../../docs/archive/schema14/event-projection.md) · [check_event_projection](../../scripts/archive/schema14/check_event_projection.py) · [schema14_event_rules](../../experiments/silent_online/public_ppo/schema14_event_rules.py) · [test_schema14_events](../../experiments/silent_online/public_ppo/test_schema14_events.py)

### EVENT-03 · Map public event choices and lost option information

Which event decisions are indistinguishable and which lack explicit links to their costs and outcomes?

**Observed** — Mapped 71 classes and 3593 multi-option decisions. All 46 Future of Potions menus were uniform. The host fixture confirmed identical option rows. Numeric fields were omitted in 19 events.

**Expected** — Separate missing identity from weak response to visible information.

**Next** — Review the public potion binding first, then test shared transaction fields and target summaries offline.

Reviewed 2026-12-19 · [event-audit](../../docs/archive/schema14/event-audit.md) · [event-catalog](../../docs/evidence/event-catalog.md) · [event-audit](../../docs/evidence/event-audit.csv) · [event-options](../../docs/evidence/event-options.csv) · [event_menu_audit](../../scripts/archive/schema14/event_menu_audit.py) · [event_menu_probe](../../scripts/archive/schema14/event_menu_probe.py)

### EVENT-02 · Ranwid offer sensitivity and paired continuations

Do gold, potion and poison cards change the sacrifice, and do other choices improve outcomes?

**Observed** — Across 15 verified greedy prefixes relic and potion won eight games each, gold six. The poison deck increased Snecko Skull trade probability in all 72 matched comparisons.

**Expected** — Separate response to the offer from downstream game outcomes.

**Next** — Seek natural Snecko Skull offers before drawing conclusions about poison synergy.

Reviewed 2026-12-19 · [ranwid](../../docs/archive/schema14/ranwid.md) · [ranwid-grid](../../docs/evidence/ranwid-grid.csv) · [ranwid-branches](../../docs/evidence/ranwid-branches.csv) · [ranwid_grid](../../scripts/archive/schema14/ranwid_grid.py) · [ranwid_branches](../../scripts/archive/schema14/ranwid_branches.py)

### EVENT-01 · Event policy sensitivity at fixed inventory

Do menu preferences respond to health, upgrades, card costs, gold and offered items?

**Observed** — Across three archived EMAs only Ranwid switched its top option. At v29440 the relic led 65 of 72 menus while planting Sapphire Seed peaked at 4.32%.

**Expected** — Separate feature sensitivity from changes in the preferred option.

**Next** — Compare matched continuations on natural event states before proposing policy changes.

Reviewed 2026-12-19 · [event-sensitivity](../../docs/archive/schema14/event-sensitivity.md) · [event-sensitivity](../../docs/evidence/event-sensitivity.csv) · [event_sensitivity](../../scripts/archive/schema14/event_sensitivity.py)

### PERF-09 · Reduce learner dispatch and redundant host copies

The learner finished last in 59 of 63 warm pairs from v29504 to v29568. Can we remove work while preserving all labels, gradients and safeguards?

**Observed** — CPU dispatcher calls fell 7.7% with matching checkpoints. Helmer published warm rates were 4,742 and 4,745/s. Matching 29 intervals gave +0.49%, within observed variation. No reliable live throughput or RAM gain. The learner finished last in 61 of 63 pairs.

**Expected** — Reduce launch overhead without changing learner semantics or increasing sustained system memory.

**Next** — Profile packed attention, embedding backward and BF16 casts in an exclusive GPU window before further optimization.

Reviewed 2026-12-19 · [perf09](../../docs/archive/schema14/perf09.md) · [schema14_perf09](../../experiments/silent_online/public_ppo/schema14_perf09.py) · [test_schema14_perf09](../../experiments/silent_online/public_ppo/test_schema14_perf09.py)

### AUDIT-03 · Separate earlier play and each final boss on the same Silent A10 openings

Which fight changes the outcome when earlier decisions are held fixed, and does the practice mode transfer?

**Observed** — Stopped on request after indices 0–79. All 160 controls matched. Substituting v28836 on the first boss gained seven wins and displaced two. On the second it gained four and displaced six. These are interim results.

**Expected** — Reproduce both greedy baselines and compare public EMA substitutions one boss at a time across the fixed 192 games.

**Next** — Preserve the 80 verified records. Complete the other 112 before applying the planned decision rule or starting follow-ups.

Reviewed 2026-12-20 · [boss-switch](../../docs/evidence/phase3/boss-switch.md) · [boss-switch-interim](../../docs/evidence/phase3/boss-switch-interim.json) · [schema14_boss_switch](../../experiments/silent_online/public_ppo/schema14_boss_switch.py) · [schema14_boss_report](../../scripts/schema14_boss_report.py) · [progress](../../docs/evidence/phase3/progress.md)

### AUDIT-02 · Check Phase 3 progress on recurring seeds and fresh games

Has unaided Silent A10 strength stalled, and where do the losses occur?

**Observed** — Greedy wins ranged from 90 to 97 per 192 on the last seven panels. From v28288 to v30208, 20 more reached the pair and four more won. The paired 95% interval was -6.25 to +10.42 points. The pair accounted for 64 of 96 non-wins. Fresh wins rose from 30.06% to 31.61% over equal 512-update windows.

**Expected** — Reconcile the published training history with paired EMA results after two 40M half-lives. Treat repeated seeds as matched observations.

**Next** — Compare a fixed public tactical alternative in each final fight separately from identical first-fight openings. Include first-boss deaths and displaced wins. Confirm on unused games before changing training.

Reviewed 2026-12-20 · [progress](../../docs/evidence/phase3/progress.md) · [progress](../../docs/evidence/phase3/progress.json) · [schema14_progress_audit](../../scripts/schema14_progress_audit.py) · [test_schema14_progress_audit](../../scripts/test_schema14_progress_audit.py) · [review](../../docs/evidence/phase3/review.md) · [schema14_phase3_audit](../../scripts/schema14_phase3_audit.py) · [solver_loss_audit](../../scripts/solver_loss_audit.py)

### AUDIT-01 · Locate Silent A10 Phase 3 losses and assess solver supervision

Identify the most useful matched continuations before changing the live training policy.

**Observed** — Greedy EMA v28836 won 97/192. The final bosses accounted for 60/95 losses and 35 of 40 deaths at boss two began with no potion. Fresh wins rose from 27.40% to 29.28% in adjacent 96-update windows. The EMA retained 99.32% pre-switch weight. The public Act 2 win AUC was 0.686 greedy and 0.626 sampled. No isolated curriculum effect was established.

**Next** — Compare whole chains from matched first-boss starts and confirm reward skip effects on independent games. Keep held-out solver draws out of training.

Reviewed 2026-12-19 · [review](../../docs/evidence/phase3/review.md) · [solver-losses](../../docs/evidence/phase3/solver-losses.md) · [cards](../../docs/evidence/phase3/cards.md) · [distill](../../docs/evidence/phase3/distill.md)

### RL-06 · Probe macro choices at fixed HP and removal cost

Separate sensitivity to HP and gold from weak macro decisions.

**Observed** — 32 greedy v9152 games. SMITH beat HEAL on 169 of 224 full-HP edits. Mean Strike removal value changed from +0.00801 free to -0.00655 paid.

**Expected** — Transfer to actual runs remains unmeasured.

**Next** — Check rest side effects and paired continuations before changing training.

Reviewed 2026-12-15 · [alphadefect-comparison](../../docs/alphadefect-comparison.md)

### ARCH-12 · Audit Schema 14 enemy visibility and choices

Identify lost public information and missing actions before changing the simulator.

**Observed** — 122 classes probed and 2,564 archived commands matched. Paired host checks verified two revivals, Hidden omission and legal discard. Migrated 24 lanes across 4,381 steps at v3920 and verified three updates.

**Expected** — UI timing and win-rate impact remain unmeasured.

**Next** — Reopen on a reproduced player-interface discrepancy.

Reviewed 2026-12-14 · [schema14-enemies](../../docs/archive/schema14/schema14-enemies.md) · [schema14-enemies](../../docs/evidence/schema14-enemies.json) · [schema14_enemy_audit](../../experiments/silent_online/public_ppo/schema14_enemy_audit.py) · [test_schema14_enemy_audit](../../experiments/silent_online/public_ppo/test_schema14_enemy_audit.py) · [schema14_combat_migrate](../../experiments/silent_online/public_ppo/schema14_combat_migrate.py) · [test_schema14_combat_host](../../experiments/silent_online/public_ppo/test_schema14_combat_host.py)

### ARCH-11 · Schema 14 from scratch

Build a public player from scratch, isolate training-only value inputs and measure the cost of individual entities.

**Observed** — Phase 2 resumed from v4512. CPU reload of v4516 verified 111,083,520 decisions, 24 streams, 85 Adam states, 85 EMA entries and three full practice histories. At v4144 private FP32/BF16/BF16/FP32 took 8.14/5.27/4.87/6.21 seconds with maximum probability change 0.00771. Enabled selective BF16 and 64-update saves. Continuous scratch run with terminal journals and the STS2 Notes dashboard. Speed16 used eight worker mappings and measured 2,944/s warm against speed15 at 3,710/s. The first run exposed an upgraded card title at v12. Fixed encoding using the existing vocabulary and resumed from v4. A separate Dagger variant fix resumed from v16 and passed v19. The v32 resume passed the Stone of All Time failure at v34. Local supervision dispatched the v41 wax relic fault and training passed v41 after recovery. Offline checks covered 48 event string declarations, 222 option keys and 11,504 generated variants.

**Expected** — History compression can lose distinctions. A short timing run does not establish overnight reliability.

**Next** — Schema 14 is stopped. Preserve the v32096 boundary and earlier pins. Use the archived implementation for migration checks.

Reviewed 2026-12-26 · [arch11-worker](../../docs/evidence/arch11-worker.json) · [schema14_main](../../experiments/silent_online/public_ppo/schema14_main.py) · [schema14_watch](../../scripts/schema14_watch.ps1) · [schema14_design](../../docs/archive/schema14/schema14_design.md) · [schema14_interfaces](../../docs/archive/schema14/schema14_interfaces.md) · [arch11-speed](../../docs/evidence/arch11-speed.json) · [arch11-history](../../docs/evidence/arch11-history.json) · [arch11-overlap](../../docs/evidence/arch11-overlap.json) · [arch11_rollout_report](../../scripts/archive/perf_legacy/arch11_rollout_report.py) · [schema14_speed](../../experiments/silent_online/public_ppo/schema14_speed.py) · [test_schema14_integration](../../experiments/silent_online/public_ppo/test_schema14_integration.py) · [arch11-cost](../../docs/archive/perf-legacy/arch11-cost.md) · [arch11-cost](../../docs/evidence/arch11-cost.json) · [arch11-ffn](../../docs/archive/perf-legacy/arch11-ffn.md) · [arch11-ffn](../../docs/evidence/arch11-ffn.json) · [arch11_ffn](../../scripts/archive/perf_legacy/arch11_ffn.py) · [arch11_ffn_report](../../scripts/archive/perf_legacy/arch11_ffn_report.py) · [schema14_reward](../../experiments/silent_online/public_ppo/schema14_reward.py) · [test_schema14_reward](../../experiments/silent_online/public_ppo/test_schema14_reward.py) · [mechanic_audit](../../docs/archive/schema13/mechanic_audit.md) · [schema14_deck](../../docs/archive/schema14/schema14_deck.md) · [alphadefect-comparison](../../docs/alphadefect-comparison.md) · [schema14_heads](../../experiments/silent_online/public_ppo/schema14_heads.py) · [test_schema14_heads](../../experiments/silent_online/public_ppo/test_schema14_heads.py) · [schema14_credit](../../experiments/silent_online/public_ppo/schema14_credit.py) · [test_schema14_credit](../../experiments/silent_online/public_ppo/test_schema14_credit.py) · [schema14_precision](../../experiments/silent_online/public_ppo/schema14_precision.py)

### PIMC-05 · Encounter outcomes by enemy

Find costly encounters without confusing exposure with skill.

**Observed** — The first 32 shared seeds yielded 450 and 492 natural fight entries at v22293 and v24596. All tracked fields were present. Small groups and changing entry HP limit inference. Frozen and practice inputs have synthetic tests only.

**Next** — Use separate starts for PIMC-06. Reopen for actual frozen or practice receipts when available.

Reviewed 2026-12-13 · [pimc-encounter-stats](../../docs/archive/pimc/pimc-encounter-stats.md) · [pimc-encounter-stats](../../docs/evidence/pimc-encounter-stats.csv) · [pimc_encounter_stats](../../scripts/archive/pimc/pimc_encounter_stats.py)

### PIMC-07 · Public and privileged reference design

A flat sampling curve can hide depth or rollout limitations.

**Observed** — Reviewed two privileged solvers and their shared benchmark. Both import private RNG. The archived Decimillipede 1x and 4x traces skipped the first four decisions at EMA v10176. Privileged CombatSolver survived 13 of 16 lab starts with 562 replayed actions.

**Next** — Audit public candidate coverage at the verified divergences. If depth is implicated, propose eight fresh starts and a two-turn versus four-turn check. Defer MCTS.

Reviewed 2026-12-15 · [pimc-reference-design](../../docs/archive/pimc/pimc-reference-design.md) · [roadmap](../../docs/roadmap.md) · [pimc-quality-v22016](../../docs/archive/pimc/pimc-quality-v22016.md)

### PERF-08 · Reduce Schema 14 physical memory and verify supervised recovery

Can full native and serial GPU desktop complete a rotation with lower physical peaks at the same training schedule?

**Observed** — Recovered active practice at v12224. Three packer builds matched all 6,144 frozen S14D decisions. The diagnostic v13184 recovery passed v13241 and three saves. The original trim grid returned at v13504. From v13888 through v14080, 192 full updates with three saves and restart reached 3,941 decisions/s or 95.85% of the historical 192-update rate. Private resident peaked at 6.423 GiB and adjusted RAM draw at 7.898 GiB. Draw fell by 2.253 GiB against v12352 with a different model and heap scan. The same-model comparison through 128 updates showed no material reduction. Across three full rotations the wall rate was 3,840/s or 94.03% of the length-matched reference. All 424 unique last observations were in the groups with a reserved lane. Eight earlier GPU desktop stops were physical guard trips during collection.

**Expected** — Lower the respective physical peaks by 2 and 3 GiB while retaining at least 95% of each wall rate.

**Next** — Retain the Schema 14 measurements as historical controls. Reprofile the current learner before applying these results.

Reviewed 2026-12-26 · [perf08](../../docs/archive/schema14/perf08.md) · [perf08-live](../../docs/evidence/perf08-live.json) · [perf08-restore](../../docs/evidence/perf08-restore.json) · [perf08-seed-prefetch](../../docs/evidence/perf08-seed-prefetch.patch) · [schema14_watch](../../scripts/schema14_watch.ps1) · [perf08_report](../../scripts/perf08_report.py) · [perf08_device](../../scripts/perf08_device.py) · [perf08_groups](../../scripts/perf08_groups.py) · [perf08_group_cost](../../scripts/perf08_group_cost.py) · [test_perf08_groups](../../tests/test_perf08_groups.py) · [test_schema14_group_times](../../experiments/silent_online/public_ppo/test_schema14_group_times.py) · [perf08_packer](../../scripts/perf08_packer.py) · [test_perf08_packer](../../tests/test_perf08_packer.py) · [schema14_memory](../../scripts/schema14_memory.py) · [test_schema14_memory](../../tests/test_schema14_memory.py) · [schema14_residency](../../experiments/silent_online/public_ppo/schema14_residency.py) · [test_perf08_report](../../tests/test_perf08_report.py) · [test_schema14_cpu](../../experiments/silent_online/public_ppo/test_schema14_cpu.py) · [test_schema14_packed](../../experiments/silent_online/public_ppo/test_schema14_packed.py)

### PERF-05 · Measure paced desktop collection under memory pressure

Can guarded concurrent collection sustain 2,500 actual unique decisions/s with Firefox and LeagueClient open and responsive?

**Observed** — Private v25660 reached 1,527.1 decisions/s over 12 warm intervals versus 1,522.0/s over 101 preceding intervals. Six slots admitted twice. Minimum free RAM 3.60 GiB. Keep three collectors.

**Expected** — The 2,430/s projection assumed unchanged service times. Desktop responsiveness remains unverified.

**Next** — Reopen only with evidence for cheaper collection under the existing memory guards. Check stored actor timing first.

Reviewed 2026-12-13 · [perf05](../../docs/archive/perf-legacy/perf05.md) · [perf05](../../experiments/silent_online/public_ppo/perf05.py) · [test_perf05](../../experiments/silent_online/public_ppo/test_perf05.py) · [perf05-v25660](../../docs/evidence/perf05-v25660.json)

### DOC-01 · Calibrate guided repository searches

Does using the navigation guide reduce reading without losing evidence?

**Observed** — Both reviews covered all five checks. Guided input was 231,411 versus 229,413 tokens (+0.87%). Both used six searches. One pair cannot establish a general effect.

**Expected** — One read-only pair on 296f8fb, GPT-6.2 Sol medium, at most six shell calls each. Screen for at least 20% lower input with no quality loss. Stop on unsafe activity or missing usage data. No expansion on inconclusive results.

**Next** — Navigation hints now live in the documentation index. A new measurement would need unseen tasks and matched evidence requirements.

Reviewed 2026-12-26 · [doc01](../../docs/archive/schema13/doc01.md) · [README](../../docs/README.md)

### DISK-01 · Measure experiment storage and detect transient growth

Temporary engine logs and disk shards can disappear before an output inventory. Hard links and compression distort simple folder totals.

**Observed** — Two metadata scans agreed on 15.22 GiB across five scopes. Two new JSON reports added 40 KiB. All 114 link pairs and 416 compression records matched. One-hour arms retained 0.87 GiB including follow-ups, with temporary logs reaching 1.84 GiB during A. All 10,808 shards were shared. An earlier raw control wrote four disk shards. On 13 December, retiring 16 PERF lab directories recovered 8.12 GiB measured on the volume. On 15 December the separate cold closeout retired 6.166 GiB logical with 272 retained hashes verified and three byte-identical timing reports.

**Expected** — At the observed batch maxima two overlapping publications would need about 1.19 GiB packed or 5.85 GiB raw. These are planning estimates.

**Next** — Use the manual budget before private jobs. Reopen for automation only after an authorized run checks temporary placement, sampled peaks and warning margins. Keep restart decisions with CKPT-01.

Reviewed 2026-12-15 · [windows-workstation](../../docs/windows-workstation.md) · [arch11-retired-timings](../../docs/evidence/arch11-retired-timings.json) · [experiment-storage-v21618](../../docs/evidence/experiment-storage-v21618.json) · [experiment_storage](../../scripts/experiment_storage.py) · [test_experiment_storage](../../tests/test_experiment_storage.py)

### REG-01 · Why did fresh wins fall?

A decline can reflect play, sampling, or the engine.

**Observed** — Fresh wins fell from 8.78% to 6.98% around v20570. Two frozen raw comparisons also declined. On 2,048 separate seeds v18583 beat v21618 by 75 wins with EMA and 60 raw. Both gaps survived adjustment across 14 comparisons. In the v19903 to v21618 EMA swap, the 32-win deficit followed play outside the last two fights. Smith probability fell 12.34 points on identical offers. Its effect on wins remains unknown.

**Next** — Keep v18583 as the frozen benchmark. Use v21618 for a controlled PPO trial only after approval. Reopen for a matched migration from v18583 or a separate test of campfire decisions on new seeds.

Reviewed 2026-12-12 · [schema13-win-trend](../../docs/archive/schema13/schema13-win-trend.md) · [schema13-boss-crossover](../../docs/archive/schema13/schema13-boss-crossover.md) · [boss-crossover-v21618](../../docs/evidence/boss-crossover-v21618.json) · [schema13-checkpoint-comparison](../../docs/archive/schema13/schema13-checkpoint-comparison.md) · [checkpoint-comparison-v21618](../../docs/evidence/checkpoint-comparison-v21618.json) · [schema13-resume-readiness](../../docs/archive/schema13/schema13-resume-readiness.md) · [resume-audit-v21618](../../docs/evidence/resume-audit-v21618.json) · [resume-probe-v21618](../../docs/evidence/resume-probe-v21618.json) · [resume-lanes-fast18b](../../docs/evidence/resume-lanes-fast18b.json) · [resume-lanes-fast7](../../docs/evidence/resume-lanes-fast7.json) · [resume-lanes-fast14](../../docs/evidence/resume-lanes-fast14.json) · [resume-lanes-fast17](../../docs/evidence/resume-lanes-fast17.json) · [decision-win-trend-v21082](../../docs/evidence/decision-win-trend-v21082.json) · [decision-win-trend-v21338](../../docs/evidence/decision-win-trend-v21338.json) · [decision-win-trend-v21594](../../docs/evidence/decision-win-trend-v21594.json) · [decision-matched-ema-v20630](../../docs/evidence/decision-matched-ema-v20630.json) · [decision-matched-raw-v20570](../../docs/evidence/decision-matched-raw-v20570.json) · [raw-milestones-v20570](../../docs/evidence/raw-milestones-v20570.json) · [decision-smith-menus-v21293](../../docs/evidence/decision-smith-menus-v21293.json)

### REG-02 · Check for alternating critic estimates

Bootstrapped values from a lagged actor may persist over two updates. Large changes can also affect policy training.

**Observed** — A separate clipping reference reduced combat reversal in both frozen updates. Four private 18-update blocks from v21618 then reduced warm throughput by 4.63%, from 4,666.5 to 4,450.6 decisions/s. Combat probabilities retraced 88% to 51% and 85% to 53% of the previous movement. Two-step motion and net displacement held up. Mean combat value reversed on all 18 occasions in every block. In the equal-time trial B completed 672 updates and A 675. A won 446/4,096 and B won 465/4,096. B minus A was +0.46 percentage points (paired 95% interval [−0.68, +1.64]).

**Next** — The interval includes zero. Retain the original objective. Reopen only if independent evidence or a more precise design justifies another training comparison.

Reviewed 2026-12-12 · [schema13-ppo-strength](../../docs/archive/schema13/schema13-ppo-strength.md) · [ppo-strength-v21618](../../docs/evidence/ppo-strength-v21618.json) · [schema13-critic-stability](../../docs/archive/schema13/schema13-critic-stability.md) · [schema13-critic-timeline](../../docs/archive/schema13/schema13-critic-timeline.md) · [critic-timeline-v21618](../../docs/evidence/critic-timeline-v21618.json) · [schema13-critic-refresh](../../docs/archive/schema13/schema13-critic-refresh.md) · [schema13-critic-step](../../docs/archive/schema13/schema13-critic-step.md) · [schema13-critic-update](../../docs/archive/schema13/schema13-critic-update.md) · [critic-update-v21293](../../docs/evidence/critic-update-v21293.json) · [critic-update-v21504](../../docs/evidence/critic-update-v21504.json) · [schema13-ppo-reference](../../docs/archive/schema13/schema13-ppo-reference.md) · [schema13-ppo-cost](../../docs/archive/schema13/schema13-ppo-cost.md) · [ppo-cost-v21618](../../docs/evidence/ppo-cost-v21618.json) · [ppo-cost-stability-v21618](../../docs/evidence/ppo-cost-stability-v21618.json) · [policy-retrace-v21503](../../docs/evidence/policy-retrace-v21503.json) · [ppo-reference-v21293](../../docs/evidence/ppo-reference-v21293.json) · [ppo-reference-v21504](../../docs/evidence/ppo-reference-v21504.json) · [critic-targets-v21503](../../docs/evidence/critic-targets-v21503.json) · [policy-lag-v21503](../../docs/evidence/policy-lag-v21503.json) · [critic-step-v21293](../../docs/evidence/critic-step-v21293.json) · [critic-stability-v21228](../../docs/evidence/critic-stability-v21228.json) · [critic-outcomes-v21082](../../docs/evidence/critic-outcomes-v21082.json) · [critic-targets-v21119](../../docs/evidence/critic-targets-v21119.json) · [critic-targets-v21160](../../docs/evidence/critic-targets-v21160.json) · [critic-signal-v21160](../../docs/evidence/critic-signal-v21160.json) · [critic-targets-v21292](../../docs/evidence/critic-targets-v21292.json) · [critic-refresh-v21292](../../docs/evidence/critic-refresh-v21292.json)

### AUX-01 · Measure auxiliary label coverage and minibatch weights

A horizon can hide the eventual outcome. Late labels and pre-fight cases also have different minibatch denominators.

**Observed** — All 12 v21292 actor blocks matched the reconstructed counts. Win and floor coverage reached 17,676/24,576 (71.92%) including 487 delayed labels. Completed games alone had 72.93–75.25% coverage across three panels. Pre-fight cases reached the final minibatch of all 508 historical layouts. A small instrumented control reproduced both Adam states exactly.

**Expected** — The last gradient norm may differ from a typical step. Full model impact remains unknown.

**Next** — Retain the Schema 13 measurements. Recheck coverage on current trajectories before considering changes to labels.

Reviewed 2026-12-26 · [schema13-aux-coverage](../../docs/archive/schema13/schema13-aux-coverage.md) · [aux-coverage-v21292](../../docs/evidence/aux-coverage-v21292.json) · [aux-counts-v21292](../../docs/evidence/aux-counts-v21292.json) · [aux_coverage](../../experiments/silent_online/public_ppo/aux_coverage.py) · [aux_gradients](../../experiments/silent_online/public_ppo/aux_gradients.py)

### PERF-01 · Sustained training throughput

More decisions per hour shorten controlled training trials.

**Observed** — Full-speed main reached 3,799 decisions/s including startup and shutdown. Private shared panels gained 14.0%. In later separate pairs the direct reader and gradient gather added 4.57%, then early reads gave 4,735 to 4,865 decisions/s under comparable load (+2.74%, +2.40% excluding a short Git pack). Peak private memory rose 0.47 GiB for early reads. Keep those options out of paced training. Main remains paused.

**Next** — Closed after intermediate gains and a cost review. Reopen for a regression, a credible 5% joint improvement or a material objective or workload change. Keep the saved launch unchanged pending a user decision.

Reviewed 2026-12-12 · [performance-v21618](../../docs/archive/schema13/performance-v21618.md) · [ppo-closeout-v21618](../../docs/archive/schema13/ppo-closeout-v21618.md) · [ppo-closeout-v21618](../../docs/evidence/ppo-closeout-v21618.json) · [learner-overlap-v21618](../../docs/archive/schema13/learner-overlap-v21618.md) · [learner-overlap-v21618](../../docs/evidence/learner-overlap-v21618.json) · [paired-throughput-v21618](../../docs/archive/schema13/paired-throughput-v21618.md) · [paired-throughput-v21618](../../docs/evidence/paired-throughput-v21618.json) · [shared-panels-v21618](../../docs/archive/schema13/shared-panels-v21618.md) · [shared-panels-v21618](../../docs/evidence/shared-panels-v21618.json) · [row-transport-v21161](../../docs/archive/schema13/row-transport-v21161.md) · [schema13-throughput-v19142](../../docs/archive/schema13/schema13-throughput-v19142.md) · [roadmap](../../docs/roadmap.md)

### ARCH-09 · Condition deck attention on the public state

The direct deck query cannot adapt to changing context for a fixed candidate and deck.

**Observed** — On 55 independent offers, v21618 retained exact initial outputs. Holding direct deck scores fixed preserved seven raw and four EMA top-choice flips. All 24 historical roots matched. Skip beat Echoing Slash twice on one holdout seed. The 12-seed holdout win difference for the alternative was +12.5 points with a 95% bootstrap interval of [-8.3, +33.3].

**Expected** — An HP-sensitive deck read may help if the current player repeats these errors. The historical continuations cannot measure a gain from a fitted gate.

**Next** — Defer the native port. Reopen on repeated order-stable mistakes with current paired continuations on fresh seeds. Require a fitted context gate to beat the intact player and the candidate-only gate before a port.

Reviewed 2026-12-12 · [schema14_deck](../../docs/archive/schema14/schema14_deck.md) · [schema14_offers](../../experiments/silent_online/public_ppo/schema14_offers.py) · [schema14_pairing](../../experiments/silent_online/public_ppo/schema14_pairing.py) · [test_schema14_offers](../../experiments/silent_online/public_ppo/test_schema14_offers.py) · [arch09-offers-v21618](../../docs/evidence/arch09-offers-v21618.json) · [schema14_deck](../../experiments/silent_online/public_ppo/schema14_deck.py) · [test_schema14_deck](../../experiments/silent_online/public_ppo/test_schema14_deck.py) · [schema14_design](../../docs/archive/schema14/schema14_design.md) · [schema13-strategy-history](../../docs/archive/schema13/schema13-strategy-history.md)

### REG-05 · Check the intermediate ordinary EMA on the REG-04 seeds

The training rise occurred under changing raw actors. REG-04 originally had matched frozen win counts only at the start and end.

**Observed** — A v22016 won 472 of 4,096 games at update 398 versus 250 at the start (+5.42 percentage points, paired 95% interval +4.32 to +6.49). The lower bound passed the prespecified rule. End minus middle was -0.63 points (-1.78 to +0.51). All seed pairs matched. No game hit the cap.

**Next** — Prioritize an independent ordinary-PPO replication with a new training seed and fresh matched games at fixed intermediate and final checkpoints. Separate approval required. No checkpoint promotion.

Reviewed 2026-12-12 · [schema13-ema-v22016](../../docs/archive/schema13/schema13-ema-v22016.md) · [reg05_collect](../../scripts/archive/schema13/reg05_collect.py) · [schema13-ppo-start](../../docs/archive/schema13/schema13-ppo-start.md) · [ppo-ema-v22016](../../docs/evidence/ppo-ema-v22016.json) · [reg05_report](../../scripts/archive/schema13/reg05_report.py) · [test_reg05_report](../../scripts/archive/schema13/test_reg05_report.py)

### REG-06 · Exchange only the rest-site policies of the paused and recovered players

The ordinary continuation chose more upgrades and won more games. Other decisions also changed.

**Observed** — All 192 self-swap games and 1,383 menu distributions matched exactly. On 4,096 paired seeds, v21618 with A's rest-site menus won 293 versus 250 games (+1.05 percentage points, paired 95% interval +0.22 to +1.88). A with v21618's menus won 371 versus 446 (−1.83 points, −2.81 to −0.85). A's menus produced fewer Act 1 clears and more final boss arrivals under both players. Among pairs that both reached the final boss, the descriptive net gains were 31 and 44 wins.

**Next** — The primary lower bound supports repeating the transfer on untouched seeds if approved. Both directions share players and seeds. Use RL-05 for individual sites. Keep rewards and rules unchanged.

Reviewed 2026-12-12 · [schema13-campfire-swap](../../docs/archive/schema13/schema13-campfire-swap.md) · [schema13-ppo-start](../../docs/archive/schema13/schema13-ppo-start.md) · [ppo-start-v21618](../../docs/evidence/ppo-start-v21618.json) · [reg06_campfire](../../scripts/archive/schema13/reg06_campfire.py) · [reg06_report](../../scripts/archive/schema13/reg06_report.py) · [test_reg06_campfire](../../scripts/archive/schema13/test_reg06_campfire.py) · [rest-swap-v21618](../../docs/evidence/rest-swap-v21618.json)

### REG-04 · Measure the one-hour change from the paused EMA

The older 5.71% estimate used different seeds, host and actor. The REG-02 endpoint comparison alone cannot establish recovery.

**Observed** — On 4,096 matched seeds the starting EMA won 250 games (6.10%). Ordinary continuation won 446 (+4.79 percentage points, paired 95% interval +3.71 to +5.86). The alternative won 465 (+5.25 points, +4.17 to +6.32). Both improved on the start. The difference between endpoints remains inconclusive. Both exceeded the last 256 main updates in five consecutive 128-update windows. In windows three through five fresh wins reached 10.46% and 10.42%. Mean SMITH preference on 454 fixed inputs rose by 19.50 and 18.18 points. Its effect on wins is unknown.

**Next** — REG-05 confirmed the improvement by update 398. Prioritize independent ordinary-PPO replication if separately approved. Long-term persistence remains open.

Reviewed 2026-12-12 · [schema13-ppo-start](../../docs/archive/schema13/schema13-ppo-start.md) · [clip_start_report](../../experiments/silent_online/public_ppo/clip_start_report.py) · [ppo-start-v21618](../../docs/evidence/ppo-start-v21618.json) · [clip_cap_report](../../experiments/silent_online/public_ppo/clip_cap_report.py) · [test_clip_start_report](../../experiments/silent_online/public_ppo/test_clip_start_report.py) · [ppo-recovery-v21618](../../docs/evidence/ppo-recovery-v21618.json) · [clip_recovery](../../experiments/silent_online/public_ppo/clip_recovery.py) · [clip_recovery_menus](../../experiments/silent_online/public_ppo/clip_recovery_menus.py) · [test_clip_recovery](../../experiments/silent_online/public_ppo/test_clip_recovery.py) · [schema13-ema-v22016](../../docs/archive/schema13/schema13-ema-v22016.md)

### REG-03 · Separate critic refresh from strategic credit assignment

Value targets oscillate and strategic actions can precede their outcomes by many decisions.

**Observed** — The control matched REG-02 on 98,304 archived decisions. On completed rows without direct labels the paired MSE changes were −0.335 [−0.902, +0.251] on 22 seeds and −0.693 [−1.793, +0.034] on 21 disjoint seeds. Both Act 1 checks passed. Raw advantage variance ratios of 2.54 and 2.94 exceeded 1.25.

**Next** — Keep the control. Skip optimizer and training trials for macro lambda 0.99. Reopen for a variance-controlled candidate on new seeds. Assess direct and delayed blending separately on independent outcomes after fitting.

Reviewed 2026-12-12 · [credit_trial](../../docs/archive/schema13/credit_trial.md) · [credit-trial-v21503](../../docs/evidence/credit-trial-v21503.json) · [credit_trial](../../experiments/silent_online/public_ppo/credit_trial.py) · [credit_trial_compare](../../experiments/silent_online/public_ppo/credit_trial_compare.py) · [test_credit_trial](../../experiments/silent_online/public_ppo/test_credit_trial.py) · [schema13-critic-update](../../docs/archive/schema13/schema13-critic-update.md) · [schema13-aux-coverage](../../docs/archive/schema13/schema13-aux-coverage.md)

### RL-04 · Detect forgetting

Full wins can hide lost skills in one act.

**Observed** — The v20698 confirmation came 256 updates after the simple rule on the design case. In three separate archived runs with 795,818 fresh games, all 730 candidate checks fell below 30 expected wins. All four grids had zero eligible checks. None of the 16 paired EMA comparisons verified a decline. All 41 CPU tests passed.

**Expected** — Independent false alarm risk and lead time remain unknown. Resampling the design case suggests a trade between earlier warnings and more false alarms.

**Next** — Keep offline and retain manual paired evaluation. Reopen for separate completed history with scorable controls and a verified decline on the fixed grid. Do not lower the guard.

Reviewed 2026-12-12 · [regression_watch](../../docs/archive/schema13/regression_watch.md) · [regression-watch-archives](../../docs/evidence/regression-watch-archives.json) · [regression-watch-validation](../../docs/evidence/regression-watch-validation.json) · [regression_watch_archive](../../experiments/silent_online/public_ppo/regression_watch_archive.py) · [regression_watch_validation](../../experiments/silent_online/public_ppo/regression_watch_validation.py) · [test_regression_watch_validation](../../experiments/silent_online/public_ppo/test_regression_watch_validation.py) · [regression_watch_report](../../experiments/silent_online/public_ppo/regression_watch_report.json) · [regression_watch](../../experiments/silent_online/public_ppo/regression_watch.py) · [regression_watch_panels](../../experiments/silent_online/public_ppo/regression_watch_panels.py) · [test_regression_watch](../../experiments/silent_online/public_ppo/test_regression_watch.py) · [ideas](../../docs/ideas.md)

### ARCH-08 · Check strategic preferences on fixed public decisions

Card synergy, HP and boss context can affect preferences independently of menu order.

**Observed** — On 779 fixed menus only Elite choice passed the shared reversal screen. Across 37 junctions from 36 seeds it fell from 13.14% to 4.23% and rebounded to 14.12% in A and 13.82% in B. Early skip changed by +1.46 points over 231 offers, versus +4.74 on the original 49. Shop purchases shifted from cards toward potions and relics, then back.

**Expected** — Some path disagreements may affect survival. Frozen decisions alone cannot estimate their effect on wins.

**Next** — Reopen for a paired Elite versus alternative node comparison on new seeds with the same subsequent player, HP strata and stable decisions as controls. Leave rewards unchanged.

Reviewed 2026-12-12 · [schema13-strategy-recovery](../../docs/archive/schema13/schema13-strategy-recovery.md) · [strategy-recovery-v21618](../../docs/evidence/strategy-recovery-v21618.json) · [strategy_recovery](../../scripts/archive/schema13/strategy_recovery.py) · [strategy_recovery_inputs](../../scripts/archive/schema13/strategy_recovery_inputs.py) · [test_strategy_recovery](../../scripts/archive/schema13/test_strategy_recovery.py) · [schema13-strategy-history](../../docs/archive/schema13/schema13-strategy-history.md) · [strategy-history-v21618](../../docs/evidence/strategy-history-v21618.json) · [strategy_history](../../experiments/silent_online/public_ppo/strategy_history.py) · [test_strategy_history](../../experiments/silent_online/public_ppo/test_strategy_history.py) · [schema13-strategy](../../docs/archive/schema13/schema13-strategy.md) · [strategy-encoding-v1](../../docs/evidence/strategy-encoding-v1.json) · [strategy_probe](../../experiments/silent_online/public_ppo/strategy_probe.py) · [test_strategy_probe](../../experiments/silent_online/public_ppo/test_strategy_probe.py)

### AB-01 · Act 1 elite bonus

An extra reward might encourage productive risks.

**Observed** — The trial ended at v11197. Main later disabled the bonus at v17111.

**Next** — Reopen only with new evidence on path selection and full wins.

Reviewed 2026-12-12 · [changelog](../../docs/changelog.md)

### AB-02 · Wall-time batch comparison

Larger batches change learning and collection costs.

**Observed** — The early comparison gained 2.08 points with a paired interval spanning zero. Control stayed at that decision.

**Next** — Repeat only if bottlenecks change. Later settings are a separate decision.

Reviewed 2026-12-12 · [changelog](../../docs/changelog.md)

### REG-07 · Isolate optimizer update frequency at fixed rollout size

Large policy changes may amplify the effect of delayed experience. The earlier batch trial changed two sizes together.

**Observed** — In the private 4x pilot on lane 0, combat policy motion retained 14.8% of control. Median absolute value projection was 1.068 versus 1.030. Speed retained 97.8%. Strength was not measured. Neither historical rate passed. With local refresh on a repeated v18583 rollout, GA2 retained 95.6% of movement and cut combat retracing by 6.21 percentage points. All four alternatives missed the 10 point threshold. The separate beta test stopped during a disk hold.

**Expected** — Smaller policy gaps may reduce lag effects, but a reduction in total movement can also slow learning.

**Next** — Retain 1x. Reopen only with complete lagged rollouts in both directions, including menus and independent prior batches. Check moment retention separately.

Reviewed 2026-12-13 · [ideas](../../docs/ideas.md) · [alphadefect-comparison](../../docs/alphadefect-comparison.md) · [roadmap](../../docs/roadmap.md) · [private-learning](../../docs/archive/schema13/private-learning.md) · [learning_pair](../../scripts/archive/schema13/learning_pair.py) · [test_learning_pair](../../scripts/archive/schema13/test_learning_pair.py) · [reg07](../../scripts/archive/schema13/reg07.py) · [reg07_group](../../scripts/archive/schema13/reg07_group.py) · [test_reg07](../../scripts/archive/schema13/test_reg07.py) · [reg07-acc4b](../../docs/evidence/reg07-acc4b.json) · [reg07_report](../../scripts/archive/schema13/reg07_report.py) · [reg07_lr_screen](../../scripts/archive/schema13/reg07_lr_screen.py) · [reg07_lr_build](../../scripts/archive/schema13/reg07_lr_build.py) · [reg07-local](../../docs/archive/schema13/reg07-local.md) · [reg07-local-18583](../../docs/evidence/reg07-local-18583.json) · [reg07_local](../../scripts/archive/schema13/reg07_local.py) · [reg07_local_report](../../scripts/archive/schema13/reg07_local_report.py) · [test_reg07_local](../../scripts/archive/schema13/test_reg07_local.py)

### PIMC-01 · Can cheaper search preserve complete-game strength?

Search cost limits both interactive play and offline evaluation.

**Observed** — On 3,072 matched seeds, standard search won 342 games against 348 without search. Early stopping saved 22.65% per search with 339 wins, and the Act 2 schedule saved 15.01% with 344. Both pass the pooled screen. Panel-specific warnings and uncertainty keep the standard budget in place.

**Next** — Reopen for an independent test protecting both Act 3 bosses, or tighter Act 2 win bounds. Check override quality before increasing search cost.

Reviewed 2026-12-13 · [pimc-budget-v22016](../../docs/archive/pimc/pimc-budget-v22016.md) · [pimc-closeout-v21618](../../docs/archive/pimc/pimc-closeout-v21618.md) · [schema13-throughput-v19142](../../docs/archive/schema13/schema13-throughput-v19142.md) · [pimc_budget_panel](../../scripts/archive/pimc/pimc_budget_panel.py) · [pimc_budget_seed](../../scripts/archive/pimc/pimc_budget_seed.py) · [pimc_budget_variants](../../scripts/archive/pimc/pimc_budget_variants.py) · [pimc_budget_report](../../scripts/archive/pimc/pimc_budget_report.py) · [pimc_ticket_host](../../scripts/archive/pimc/pimc_ticket_host.py) · [pimc_budget_evidence](../../scripts/archive/pimc/pimc_budget_evidence.py) · [test_pimc_budget_evidence](../../scripts/archive/pimc/test_pimc_budget_evidence.py) · [pimc-budget-v22016](../../docs/evidence/pimc-budget-v22016.json)

### PIMC-02 · Which combat overrides survive independent play?

Standard search changed many decisions without a reliable complete-game win advantage.

**Observed** — On 256 positions and 18,464 held-out continuations, locked confirmation changed 33 of 128 Act 3 decisions and tied standard search on terminal wins. Act 2 survival differed by +0.146 percentage points. Only one position admitted a certified two-card line.

**Next** — Keep standard search. PIMC-03 ended incomplete and PIMC-04 missed the minimum confirmed coverage. Reopen for a new comparison on independent positions.

Reviewed 2026-12-13 · [pimc-quality-v22016](../../docs/archive/pimc/pimc-quality-v22016.md) · [pimc-budget-v22016](../../docs/archive/pimc/pimc-budget-v22016.md) · [pimc_quality](../../scripts/archive/pimc/pimc_quality.py) · [pimc_quality_eval](../../scripts/archive/pimc/pimc_quality_eval.py) · [pimc_quality_report](../../scripts/archive/pimc/pimc_quality_report.py) · [pimc_quality_recheck](../../scripts/archive/pimc/pimc_quality_recheck.py) · [test_pimc_quality](../../scripts/archive/pimc/test_pimc_quality.py) · [pimc-quality-v22016](../../docs/evidence/pimc-quality-v22016.json)

### PIMC-03 · Should the first search be saved for a boss?

In the PIMC-02 sample, Act 2 boss overrides improved survival more than elite overrides.

**Observed** — The original 1,374/1,792 triples remain incomplete. Cold and warm replay matched on 6750664, including nine preceding triples. The original cause is unknown. A separate replay of 6740558 reached the same Spectral Knight stall.

**Next** — Hold routing. Check shop prompt fields if the mismatch recurs, preserving the original comparison.

Reviewed 2026-12-13 · [pimc-quality-v22016](../../docs/archive/pimc/pimc-quality-v22016.md) · [pimc_boss_panel](../../scripts/archive/pimc/pimc_boss_panel.py) · [pimc_boss_report](../../scripts/archive/pimc/pimc_boss_report.py) · [test_pimc_boss_panel](../../scripts/archive/pimc/test_pimc_boss_panel.py) · [pimc_boss_interrupted](../../scripts/archive/pimc/pimc_boss_interrupted.py) · [pimc_boss_repro](../../scripts/archive/pimc/pimc_boss_repro.py) · [test_pimc_boss_interrupted](../../scripts/archive/pimc/test_pimc_boss_interrupted.py) · [pimc-boss-interrupted-v22016](../../docs/evidence/pimc-boss-interrupted-v22016.json) · [pimc_private_inputs](../../scripts/archive/pimc/pimc_private_inputs.py) · [pimc_repro_guard](../../scripts/archive/pimc/pimc_repro_guard.py) · [pimc-replay-v22016](../../docs/evidence/pimc-replay-v22016.json)

### PIMC-04 · Can a public second decision support more card sequences?

Only one of 256 positions admitted a certified two-card plan.

**Observed** — Of 256 positions, 213 allowed a comparison and 10 confirmed a plan (3.91%, below 5%). All 320 responses matched and 278 changed the sampled second action. Relative to the same opening, the second card added one net survival in Act 2 and one net win in Act 3. Five positions per act confirmed.

**Next** — Retain standard search. Reopen for a prespecified paired test of incremental follow-up value under sampled continuation on new positions. Keep the standard opening as a separate control.

Reviewed 2026-12-13 · [pimc-quality-v22016](../../docs/archive/pimc/pimc-quality-v22016.md) · [pimc_public_sequence](../../scripts/archive/pimc/pimc_public_sequence.py) · [pimc_sequence_panel](../../scripts/archive/pimc/pimc_sequence_panel.py) · [pimc_sequence_report](../../scripts/archive/pimc/pimc_sequence_report.py) · [test_pimc_public_sequence](../../scripts/archive/pimc/test_pimc_public_sequence.py) · [pimc_private_inputs](../../scripts/archive/pimc/pimc_private_inputs.py) · [pimc_repro_guard](../../scripts/archive/pimc/pimc_repro_guard.py) · [pimc-sequence-v22016](../../docs/evidence/pimc-sequence-v22016.json)
