# Research backlog

The [register](experiments/README.md) tracks experiments and their status. This page explains the assumptions behind future trials. Use the [roadmap](roadmap.md) for ordering.

## Where should the next million decisions go?

**REG-01 · Rest versus upgrade.** Use the [same-menu comparison](schema13-boss-crossover.md#rest-preferences-at-high-hp) to distinguish changed preferences from a different distribution of arrival HP. Check useful rest effects before describing full-health decisions as errors.

**REG-01 · Starting point.** [The private loading test](schema13-resume-readiness.md) makes the first rollout explicit. For a test of the clipping rule, keep the same actor lag and seed replay state in both arms. Reserve the aligned start for a comparison that needs it.

**REG-02 · Delayed policies.** The [fixed learner reference](schema13-ppo-reference.md#results-of-the-matched-reference-trial) reduced policy reversal and total movement. Measure [time and policy movement](schema13-ppo-cost.md) before considering a test of learning per hour. Hold synchronous collection in reserve. Keep [critic target refresh](schema13-critic-update.md#two-complete-updates) separate so costs and mechanisms remain identifiable.

**RL-01 · Practice volume and selection.** The current encounter probability applies at episode start. One fight is much shorter than one run. Count decisions by origin. Start with an isolated control and a modest volume increase, for example three of 24 lanes, and measure realized share. Keep rewards and selection fixed. Compare full wins at matched time and at matched decisions. Monitor lost macro experience.

Only then test selection at equal practice volume. [AlphaDefect, sections 2 and B](https://arxiv.org/pdf/2611.31076#page=7) assigned half its engines to practice. It favored uncertain Act 3 pairs using a calibrated win probability, with weight proportional to `[p(1-p)]³`. It treated second bosses separately. Retain a uniform sample, refresh the pool and test calibration by encounter. A death-only pool may oversample unwinnable positions. The late Ironclad ablation in Table 5 found no clear benefit from continuing practice. That leaves early Silent training open.

**RL-02 · Easy fights.** Before skipping any fight, measure missed deaths and errors in HP and potion outcomes on unseen runs, including rare relic interactions. Validate downstream route and deck decisions. A high estimated win probability alone says little about resource loss. Keep this trial separate from practice allocation.

**RL-03 and RL-04 · Exploration and retention.** Compare old and new weights on identical positions before changing entropy. Include varied acts and deck archetypes. Record legal alternatives, action distributions and downstream outcomes. Use repeated probes for diagnosis and fresh games for promotion.

## Other hypotheses and reopening conditions

- **Earlier training branches.** Check [the saved dependencies](schema13-checkpoint-retention.md#what-survives-at-v21618) before planning a comparison. With a missing behavior policy, a new collection step changes the starting conditions and requires its own control.

- **Which snapshot leads?** [Compare both weight types](schema13-checkpoint-comparison.md). A favorable EMA evaluation may coexist with a poor raw training policy. The last two raw snapshots give a check on sensitivity to one adjacent update.

- **Changes at rest sites.** HEAL as a share of HEAL and SMITH rose from 49.52% to 56.10% in the [raw comparison](schema13-win-trend.md#how-far-did-the-two-players-get). Separate preference from opportunity with [identical campfires and card offers](schema13-boss-crossover.md#identical-campfires-and-card-offers) before considering a policy swap. A higher healing rate alone can reflect lower arrival HP.

- **Delayed outcome labels.** [AUX-01](schema13-aux-coverage.md) found lower reconstructed coverage on early decisions in winning games. Actor totals matched by block at v21292. Compare shared gradients over all minibatches before testing a change in sampling. Keep pre-fight weighting separate.

- **Deck access.** [ARCH-08](schema13-strategy.md) separates the direct deck score from the complete policy. [Some apparent synergy effects changed with card indices](schema13-strategy-history.md). Consider a state-dependent query only if repeatable errors survive the presentation controls and a matched-capacity comparison supports the change.

- **Policy lag with smaller value changes.** The [last pair](schema13-critic-timeline.md) still disagreed on 9 of 118 non-forced combat probes. In the [two-epoch test](schema13-critic-update.md), compare against both the actor that supplied the data and the learner before fitting. [Sampling precision](schema13-critic-update.md#sampling-results) supports trialing a signed value gap on the first shuffled minibatch of each update. Group rarer macro choices over multiple updates.

- **Arrival quality versus boss play.** Use the [Act 3 crossover](schema13-boss-crossover.md) to decide which phase to study. A decrease in conditional boss wins can arise from earlier choices, including the composition of the surviving group.

- **Value targets under overlap.** [REG-02](schema13-critic-stability.md) confirmed that target differences inherit much of the alternating value gap. [Local corrections](schema13-critic-refresh.md#held-out-result) recovered most of a full refresh of combat targets. The [first step](schema13-critic-step.md) also changed clipping of the policy gradient. The [48-step comparison](schema13-critic-update.md#two-complete-updates) confirmed a strong value effect at fixed advantages.

- **Deck flexibility.** Force one plausible rejected Act 1 reward on a cloned run. Pair continuations with fresh randomness. Check whether the player can use the card before incentivizing variety. Frequency alone cannot establish archetype strength.
- **Strategic value of potions.** Follow both branches past the fight to measure reachable paths and elite risk. HP saved is only an intermediate outcome.
- **Search allocation.** Compare random roots, uncertainty and predicted search value at equal cost. Reconfirm advice after policy drift. Track third actions preferred by the learner.
- **Model capacity and optimizer.** Consider two zero-output residual layers or a separate optimizer trial after measuring a reproducible plateau. Verify initial output parity and report wall time. Revisit adaptive depth only with evidence on batching and CPU costs.
- **Reward alignment.** A first-boss reward can favor a policy with fewer final wins. Inspect paired cases before changing progress rewards. Keep a specific test for intentional timeouts.
- **Cross-project evaluation.** Align game build, seed distribution, information boundary and time caps before comparing external results.

## Earlier negative results

The December 8 experiments combined abrupt preview scaling with higher macro entropy, and separately combined a death penalty with free timeouts. Both had serious regressions. Isolate variables and check for loops before revisiting either. Earlier prefix restoration and encounter prefetch trials faced throughput, memory and policy-lag costs. Require a new profile before repeating them. Historical numerical notes are in `git show aae9eae:docs/ideas.md`.

Batch, elite bonus and replay changes are in the [decision history](changelog.md). Verify current settings in [the run guide](../AGENTS.md).

**ARCH-03 - Menu order.** Does removing the position penalty improve exploration of later cards? Track upgrades, removals and transforms separately by menu size. Review the [position withdrawal](action-priors.md) and its observation window before activating the separate type stage.
