# Research backlog

Use the [roadmap](roadmap.md) to choose work and the [register](experiments/README.md) to check existing experiments. This page preserves ideas, including ones we may never run. A proposal here has no scheduled compute or approval. An experiment ID links an idea to related evidence without extending that experiment's scope.

[Strategic decisions](#strategic-decisions) · [Learning and retention](#learning-and-retention) · [Architecture and optimization](#architecture-and-optimization) · [Earlier negative results](#earlier-negative-results)

## How to turn an idea into a decision

1. Name the decision and the cheapest observation that could rule out the idea. Check the linked evidence for a previous failure or a missing prerequisite.
2. Before spending compute, identify the control, the one change, the time and storage budget, the primary outcome, a useful effect size and a stop rule. Register the experiment once selected. Leave unrelated ideas here.
3. For strength claims, compare unaided wins on unseen paired seeds at equal training time. Also report decisions consumed and performance at matched decisions when available. Count search, data generation and extra inference against the budget. Follow the [evaluation rules](evaluation.md). A single pair of trained players cannot establish repeatability across training runs.
4. Record what changed, what was verified and what remains. Adopt, reject or park the candidate with a specific reopening condition. If the result is inconclusive, retain the control unless a different rule was specified in advance.

The estimates below are planning judgments. **Potential** describes the scope of benefit if the hypothesis holds. **Effort** covers implementation and validation. **Compute** covers the proposed next check. Low compute uses saved data, medium involves bounded replay or frozen inference, and high requires many continuations or training branches. These estimates do not predict win-rate gains.

### Temporary storage during collection

[DISK-01](windows-workstation.md#disk-01-observations-on-12-december-2026) found 3,304 matching engine logs in shared temporary storage. The [measurements](evidence/experiment-storage-v21618.json) cannot establish ownership or why they remained. Interrupted jobs might leave substantial data behind. At the next approved private trial, compare a dedicated temporary tree before, during and after shutdown and check the final shard counters. If residual files or missed peaks are material, increase the allowance and review job isolation before proposing any automated response.

## Where should the next million decisions go?

**Mechanics and learning signals.** [ARCH-10](schema14_design.md) checks whether relevant distinctions reach the model. [RL-04](regression_watch.md) found a historical warning but could score no full-win comparison in three earlier runs. RL-01 and EI-02 prepare isolated tools for practice and advice. [Implementation status](experiments/README.md) is separate from evidence of improved play.

The [register](experiments/README.md) now tracks prototype work on contextual deck attention (ARCH-09), paired campfire continuations (RL-05) and the benchmark launcher (PERF-04). [REG-03](credit_trial.md) closed after the archived comparison exceeded the variance limit. The broader training proposals below remain open.

**PERF-04 · Sustained speed.** The [actor benchmark](../experiments/silent_online/public_ppo/bench_schema13_actors.py) clears inherited policy options. An external direct-reader switch alone could leave both variants on the same reader. The [private trial](perf04.md) sets it per variant and requires reader evidence on every lane. If full and warm gains disagree, inspect the measured checkpoint, restart and disk costs before isolating an option. No sustained benefit has been established.

**PERF-01 · When the learner changes.** [The private full-speed comparison](ppo-closeout-v21618.md#what-is-on-the-critical-path) put the learner last in 48 of 64 intervals with early reads. Cutting learner time 10% at fixed collector timing would gain 3.62%. If the separate PPO reference is adopted, remeasure the new scoring pass under real collector load. Check both wall time and memory before carrying over the optimizations.

**REG-01 · Rest versus upgrade.** The largest decline in [Smith probability on fixed menus](schema13-boss-crossover.md#identical-legal-menus-by-act-and-arrival-health) was at ⅔ to below 90% HP on both sets of games. A separate policy swap on the rest-site menu would test whether the older choices improve full wins under the same newer player. Keep card selection and every later decision under that player. Record relics and other useful rest effects before describing full-health decisions as errors.

**REG-01 · Starting point.** [v18583 leads both final raw players and the final EMA](schema13-checkpoint-comparison.md#all-planned-differences). The lead over v21618 emerges by the end of Act 2 despite fewer Act 1 clears. Inspect how early choices affect later survival before favoring more Act 1 reward. Keep the [intact v21618 restore](schema13-resume-readiness.md) for a single PPO change. If testing recovery from v18583, hold the host transition, binding upgrade rule, initial actor and replay reset fixed across its own arms.

**REG-02 · Delayed policies.** The [fixed learner reference](schema13-ppo-reference.md#results-of-the-matched-reference-trial) reduced policy reversal while preserving net motion in [both short private comparisons](schema13-ppo-cost.md#stability-results). The [equal-time trial](schema13-ppo-strength.md#result-after-one-hour-per-arm) recorded 0.44% fewer decisions for B. A won 446/4,096 and B won 465/4,096. B minus A was +0.46 percentage points (paired 95% interval [−0.68, +1.64]). The interval includes zero. Retain the original objective. Reopen only if independent evidence or a more precise design justifies another training comparison. The extra pre-pass cost 0.486 seconds but the epochs took 0.467 seconds less. Check synchronization before attributing the difference to cheaper training. Keep [critic target refresh](schema13-critic-update.md#two-complete-updates) separate. [BUG-02](schema13-combat-stall.md#losing-the-last-attack-against-spectral-knight) traced all five caps to loss of the final attack. Two directly lethal zero-cost cards had low policy probability at zero energy. One player ignored two damage potions for 2,271 more decisions. Check engine-verified kills against encoded damage and policy ranks on independent menus, stratified by energy and action type. This could distinguish a missing signal from a choice the policy has yet to learn.

**RL-01 · Practice volume and selection.** The [isolated fixtures](combat_practice.md) confirm that an empty encounter queue sends a reserved lane into a fresh run and that inherited games continue until reset. These effects may make the achieved share much smaller than the reservation. Check empty draws, inherited rows and lost fresh macro choices in the proposed zero versus three lane comparison. If supply limits exposure, investigate that first. Keep rewards and selection fixed. Compare full wins at matched time and at matched decisions before adoption.

The [v21618 pause receipt](evidence/ppo-cost-v21618.json) matches the full local marker, which contains a longer note than the short phrase in the guide. Check private launchers against the pinned hash before scheduling a trial. A short exact-text comparison would reject the saved pause. Preserve the marker.

Only then test selection at equal practice volume. [AlphaDefect, sections 2 and B](https://arxiv.org/pdf/2611.31076#page=7) assigned half its engines to practice. It favored uncertain Act 3 pairs using a calibrated win probability, with weight proportional to `[p(1-p)]³`. It treated second bosses separately. Retain a uniform sample, refresh the pool and test calibration by encounter. A death-only pool may oversample unwinnable positions. The late Ironclad ablation in Table 5 found no clear benefit from continuing practice. That leaves early Silent training open.

**RL-02 · Easy fights.** Before skipping any fight, measure missed deaths and errors in HP and potion outcomes on unseen runs, including rare relic interactions. Validate downstream route and deck decisions. A high estimated win probability alone says little about resource loss. Keep this trial separate from practice allocation.

**RL-03 and RL-04 · Exploration and retention.** Compare old and new weights on identical positions before changing entropy. Include varied acts and deck archetypes. Record legal alternatives, action distributions and downstream outcomes. Use repeated probes for diagnosis and fresh games for promotion.

The [RL-04 validation](regression_watch.md#decision-after-independent-validation) found at most 21.66 expected wins per test against a minimum of 30. A conditional Act 1 signal appeared on only one of four block origins. Before another validation, check eligible windows and paired endpoint coverage on a separate completed history. If the win guard still suppresses all scores, retain manual evaluation. A longer window might improve coverage at the cost of lead time and would require a separately registered test. Recheck the original Act 2 warning and final-boss conversion where exposure permits.

At identical Act 2 rest sites between two thirds and 90% HP, both menu sources showed over 32 points less SMITH probability. Include this band and low-HP controls in paired continuations to test whether upgrading helps. PIERCING_WAIL preference also fell in three comparisons on the same 63 offers. Recheck unseen offers by seed before deciding whether to test card-specific retention.

## Strategic decisions

### Counterfactual learning from alternative continuations

**Potential high · Effort high · Compute high.** One final result gives weak evidence about a single early choice. [Campfire comparisons](schema13-boss-crossover.md) identify changed preferences on identical menus. They cannot tell us whether upgrading would have won more games. The [earlier card-only swap](schema13-win-trend.md#sampled-ema-intervention-on-192-seeds) recovered just one net win on 192 seeds. A campfire trial would isolate a different decision.

The [RL-05 harness](counterfactual.md) pairs HEAL and SMITH from one saved menu. Its synthetic checks cover the extra upgrade draw and grouping by game seed. The host exposes no per-action RNG counters through this interface. A shared policy draw can address different legal menus immediately after the choice. In the first engine check, inspect how early the menus diverge. Before scaling up, compare the variance of paired differences with a shuffled repeat pairing within each site. If matching draws increases variance, reconsider the coupling before collecting more labels.

Compare final wins and record survival, subsequent HP and resource use as diagnostics. Include ordinary sites alongside disagreements. If preferences fail to predict outcomes on held-out sites, stop before training. If reliable, test a small auxiliary preference loss against an equal-time PPO control. Keep exploratory branches separate from ordinary on-policy experience. Retain the loss only if unaided play improves. The same design could later test potion use before an elite or a close draft versus skipping.

### Where to spend simulation time

The [advice transfer cases](pimc-transfer.md) illustrate why the current player's move must be checked again. In the Two Chompers example, the estimated HP advantage of the same advice shrank after a policy change. Three selected examples cannot estimate the overall payoff.

| Candidate | Evidence and proposed change | Decision rule | Potential / effort / compute |
| --- | --- | --- | --- |
| Selective Expert Iteration | [EI-01 and EI-02](pimc_expert_iteration.md) address the age and cost of combat search advice. Compare random roots with uncertainty, danger, model disagreement or past failures at equal search cost. [Bounded reuse](search-reuse-v21618.md#current-teacher-on-earlier-questions) cut CPU seconds by 13% on archived questions. In a [larger archive](pimc-closeout-v21618.md#which-questions-produced-confirmations) 7 of 31 eligible boss questions produced confirmed advice versus 21 of 153 ordinary and 0 of 14 elite questions. Test boss selection against random allocation on fresh games at equal CPU cost. In the [EI-01 replay](expert_bridge.md#ei-01-queue-results), priority cut wait 77% but a completed answer still waited 6.11 seconds for a poll. The selector excluded 11 of 20 policy passes. Test earlier polling before adding workers, and retain a random control to check whether excluded confident moves survive independent review. In the [EI-02 fixture](expert_bridge.md), rechecking against the current choice consumed 112 of 224 trees. Test whether skipping full fights after a failed four-turn check keeps the same accepted pairs while lowering CPU cost. Recheck drift and allow a third action to win. | Prefer a selector only if it yields more distinct, still useful corrections per lost training hour. Require stronger play without search before adoption. | High / medium / high |
| Practice by learning progress | Extend RL-01 only after measuring the true share of practice decisions. Compare a fixed mix with allocation by recent improvement on separate encounter and deck panels. Keep a uniform sample and full runs to detect neglect. | Drop adaptive sampling if gains vanish on new encounters or macro play deteriorates. Compare full wins at equal time. | High / high / high |
| Directed strategy exploration | [ARCH-08](schema13-strategy-history.md) found changes in skipping with inconsistent direction. Force a plausible rejected card in a small set of cloned runs, then let the player choose freely. Exclude forced choices from ordinary PPO policy updates. | Continue only if later play can exploit the card. Require better unforced outcomes on new offers before expanding. Card frequency alone is insufficient. | Medium / medium / high |
| Human suggestions | A player may notice useful alternatives outside the model's shortlist. A future dashboard could show a public decision and collect an optional choice, confidence and reason. Verify alternatives with the same paired continuations as machine suggestions. | Start with an offline sample. Build the interface only if suggestions surface useful choices missed by an equal-budget automatic selector. | Uncertain / medium / medium |

## Learning and retention

- **Transient recovery.** [REG-04](schema13-ppo-start.md) found a large gain from the paused EMA in both private continuations. Compare successive saved EMAs on a common panel before treating a single rebound as sustained learning. If the gain disappears, prioritize checkpoint selection and regression alarms.
- **Damage availability in long fights.** [Five capped games](schema13-ppo-start.md#five-capped-games) offered no attack card in their final 200 decisions. Trace the last damage sources, including potions and passive effects, before deciding whether policy training, state representation or simulator behavior needs attention.

Use the [outcome label audit](schema13-aux-coverage.md) to check which decisions have known outcomes before using completed returns. A missing win label is unknown. Treating it as a loss would change the comparison.

| Candidate | Evidence and proposed change | Decision rule | Potential / effort / compute |
| --- | --- | --- | --- |
| Longer strategic credit assignment | [REG-03](credit_trial.md) improved all-row agreement at lambda 0.99, but same-block rewards enter both the trace and the score. Without direct labels, both intervals included zero and variance ratios reached 2.54 and 2.94. | A shorter extension may limit variance. Fix a candidate before testing on new seeds in both lag directions. Require the original error, variance and Act 1 checks before a frozen optimizer comparison. Score any direct or delayed blend on independent games after fitting. | High / medium / low |
| Shared gradients and critic separation | [Critic refresh](schema13-critic-update.md) reduced value reversals but left large policy reversals. Measure gradient conflict on the shared transformer. If repeatable, test scaling only the critic contribution before separate upper layers or a dedicated critic. | Stop if interference is negligible. Include the cost of rollout values and bootstrap inference when comparing independent critics. | High / high / medium |
| Asymmetric critic | A training-only value estimator could use extra simulator information. First specify which pre-action information is allowed and whether it can be recovered at bootstrap boundaries. Keep privileged inputs out of the public policy, shared caches and search. | Reject any design that leaks private information, depends on future actions or invalidates the advantage estimate. Require lower held-out error and unchanged public-policy inputs before any training trial. | Uncertain / high / low |
| Retain older skills | [RL-04](regression_watch.md) flags possible losses. Use the [frozen comparisons](schema13-win-trend.md) to select varied positions by act and deck. Verify an older policy's advantage by continuations before trying a small distillation loss on those positions. | Recover the lost skill on held-out positions without sacrificing newer skills or fresh wins. Do not copy every historical preference. | High / medium / high |
| Specialist distillation | The [boss crossover](schema13-boss-crossover.md) found a zero average late-combat contribution across two backgrounds. It gives little reason to choose one of these two checkpoints as a boss specialist. Try existing teachers before training specialists. Use only independently verified advice with identical legal action bindings. | Require complementary strengths on unseen runs and a student that beats a single-teacher control at equal total cost. Otherwise keep one teacher. | Uncertain / high / high |
| Reward alignment | Check whether progress rewards and final wins disagree on matched fresh games. Separate ordinary deaths from timeouts and replay truncations. If disagreement persists, test one of reduced intermediate rewards, a win-only value estimate or potential-based shaping. | Require better final wins. Check terminal potentials, caps, stalling and incentives to delay. See [earlier failures](#earlier-negative-results) before changing any reward. | High / medium / low |

## Architecture and optimization

The [Schema 14 proposal](schema14_design.md) connects the [historical strategy tests](schema13-strategy-history.md) to candidate changes. The [AlphaDefect comparison](alphadefect-comparison.md) explains which results might transfer and where the measurements differ.

| Candidate | First check and decision | Potential / effort / compute |
| --- | --- | --- |
| Contextual deck queries and presentation order | On [55 independent offers](schema14_deck.md#neutral-start-and-order), all four order-sensitive EMA choices crossed the take/skip boundary, even without position costs. All four menus remained sensitive with fixed direct deck scores. Test removing indices from selectable records and candidate features separately on these offers before considering a larger deck read. Require independent paired win evidence before a port. | High / high / medium |
| Routes and action consequences | [ARCH-01, ARCH-04 and ARCH-05](schema13-followup-v17664.md) have prototypes. Measure natural collisions, missing forecasts and errors on unseen encounters before allocating training. | High / high / medium |
| Attack rounding and target identity | [ARCH-10](mechanic_audit.md) found five counterfactual Weak collisions. The four area menus in the same archive had equal hits. Check independent fights for ambiguous base values or unequal hits that change which threat survives. A paired difference beyond existing action previews would justify a model prototype. Otherwise keep the extra fields offline. | Uncertain / medium / low |
| Future effects and model depth | Audit distinctions absent from public inputs first. If capacity still limits learning, try two residual layers with initially zero output. Require initial parity and improved learning per hour. | Uncertain / high / medium |
| Effective batch and EMA | Revisit [AB-02 and EMA-01](experiments/README.md) separately. Compare update size at fixed data and optimizer before a new accumulation trial. Test longer shadow averages on the same weights, measured in decisions. | High / medium / medium |
| Muon with Adam | Check update size on identical saved batches using explicit parameter groups. Separate a cold start from a late switch. The [Regent and Silent evidence](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/main/docs/20_silent.md) does not isolate a causal benefit. | Uncertain / high / medium |

## Other hypotheses and reopening conditions

- **ARCH-03 · Menu order.** Does removing the position penalty improve exploration of later cards? Track upgrades, removals and transforms separately by menu size. Review the [position withdrawal](action-priors.md) and its observation window before activating the separate type stage.
- **ARCH-07 · Potion choices.** Verify that a legal action exists before attributing an error to the player. The [isolated host](../experiments/silent_online/public_ppo/potion_choices.md) still needs checks for direct event and relic gifts. Compare on the same host with the feature disabled.

- **Earlier training branches.** Check [the saved dependencies](schema13-checkpoint-retention.md#what-survives-at-v21618) before planning a comparison. With a missing behavior policy, a new collection step changes the starting conditions and requires its own control.

- **Which snapshot leads?** [Compare both weight types](schema13-checkpoint-comparison.md). A favorable EMA evaluation may coexist with a poor raw training policy. The last two raw snapshots give a check on sensitivity to one adjacent update.

- **Changes at rest sites.** HEAL as a share of HEAL and SMITH rose from 49.52% to 56.10% in the [raw comparison](schema13-win-trend.md#how-far-did-the-two-players-get). In a different [EMA pair](schema13-boss-crossover.md#changes-in-expected-choices), fixed offers showed an even larger preference shift toward healing than the players' own offers. Check the effect on winning before training against this behavior.

- **Delayed outcome labels.** [AUX-01](schema13-aux-coverage.md) found lower reconstructed coverage on early decisions in winning games. Actor totals matched by block at v21292. Compare shared gradients over all minibatches before testing a change in sampling. Keep pre-fight weighting separate.

- **Deck access.** [ARCH-08](schema13-strategy.md) separates the direct deck score from the complete policy. [Some apparent synergy effects changed with card indices](schema13-strategy-history.md). Consider a state-dependent query only if repeatable errors survive the presentation controls and a matched-capacity comparison supports the change.

- **Policy lag with smaller value changes.** The [last pair](schema13-critic-timeline.md) still disagreed on 9 of 118 non-forced combat probes. In the [two-epoch test](schema13-critic-update.md), compare against both the actor that supplied the data and the learner before fitting. [Sampling precision](schema13-critic-update.md#sampling-results) supports trialing a signed value gap on the first shuffled minibatch of each update. Group rarer macro choices over multiple updates.

- **Arrival quality versus boss play.** In the [Act 3 crossover](schema13-boss-crossover.md#what-the-players-brought-to-the-fights), the newer player entered the first boss with more HP and potions but 0.80 fewer upgrades on average. Test how earlier play changes the resulting decks and wins. Survival determines who reaches these fights, so resource counts alone cannot settle the question.

- **Value targets under overlap.** [REG-02](schema13-critic-stability.md) confirmed that target differences inherit much of the alternating value gap. [Local corrections](schema13-critic-refresh.md#held-out-result) recovered most of a full refresh of combat targets. The [first step](schema13-critic-step.md) also changed clipping of the policy gradient. The [48-step comparison](schema13-critic-update.md#two-complete-updates) confirmed a strong value effect at fixed advantages.

- **Adaptive depth.** Revisit only with evidence on batching and CPU costs after a reproducible plateau.
- **Cross-project evaluation.** Align game build, seed distribution, information boundary and time caps before comparing external results.

## Earlier negative results

The December 8 experiments combined abrupt preview scaling with higher macro entropy, and separately combined a death penalty with free timeouts. Both had serious regressions. Isolate variables and check for loops before revisiting either. Earlier prefix restoration and encounter prefetch trials faced throughput, memory and policy-lag costs. Require a new profile before repeating them. Historical numerical notes are in `git show aae9eae:docs/ideas.md`.

Batch, elite bonus and replay changes are in the [decision history](changelog.md). Verify current settings in [the run guide](../AGENTS.md).
