# Schema 14 from scratch

**ARCH-11 · 13 December 2026 · Primary development priority.** Build a new Silent A10 player with random initialization. Keep [Schema 13](../schema13/architecture.md) training during development. The first deliverable is an isolated CPU implementation of a public decision and a trainable policy. No switch of the live run, GPU booking or long training budget is implied.

See the [six implementation interfaces](schema14_interfaces.md) for module ownership, common fixtures and the first integration milestone.

[CPU integration](schema14_interfaces.md#cpu-handoff-on-13-december-2026) covers archived menus and synthetic updates. The [private pipeline](schema14_interfaces.md#private-pipeline) now connects the actor and learner. The [first simulator check](schema14_interfaces.md#first-fast18b-check) passed on four short games and a small native CPU update.

See the [first GPU check and pilot](schema14_interfaces.md#first-gpu-and-overnight-pilot) for device evidence and limits.

## What changes at initialization

Create a separate schema ID, vocabulary manifest, weight format, native ABI, output directory and evaluation namespace. Initialize raw weights from a recorded seed, EMA from those weights, optimizers with empty state, fresh game streams and empty practice and replay queues. Reject older checkpoints on resume. Reuse the simulator, legal command bindings, infrastructure, tests and evaluation tools where their contracts still hold. Old trajectories are permitted as offline fixtures. They supply no imitation targets or initialization state.

A fresh start removes inheritance as a dependency. A difference in win rate after changing the architecture and training recipe cannot tell us whether the old warm start caused a plateau.

## First CPU result

[RewardReference](../../../experiments/silent_online/public_ppo/schema14_reward.py) is a small standalone Torch module. It reads HP fraction, card identities, costs, upgrades and enchantment names and amounts. Command objects remain outside the forward pass. The deck is a set of individual card instances. Each choice including skip reads it with an HP-conditioned query. This narrow reference omits relics, card modifiers beyond the listed fields, alternative rewards and the full transformer.

On 13 December 2026 four [CPU tests](../../../experiments/silent_online/public_ppo/test_schema14_reward.py) passed. With random weights, all 552 display orders including originals across 86 ordinary v21293 menus matched remapped logits and values within 1e-5. A separate synthetic model trained for 60 steps at the original order chose A at 20% HP and B at 80% across all six orders with reversed deck order. This does not isolate the attention contribution because HP also enters the score directly. No gameplay strength was measured.

Run the test file using CPU Torch and one OpenMP thread. The archive test requires the local v21293 macro states and the certified ARCH-08 bridge. Next cover a combat turn with target bindings and a deck-dependent task where HP alone cannot solve the label.

## First implementation sequence

| Owner and handoff | Work | Evidence required to proceed |
|---|---|---|
| Astra, observation contract | Capture public observations, legal actions and their physical bindings separately. Start with rewards and one combat turn, then cover map, shop, event, rest, selection and potion actions. | Preserve duplicate instances, skip, targets and meaningful ordering. Fail explicitly on an unsupported menu. |
| Model implementation | Build a CPU Torch reference with a shared actor and critic trunk, individual visible entities and candidate attention over the deck conditioned on public context. Score legal candidates without fixed type or position offsets. | Solve controlled choices whose answer reverses with context on held-out permutations. Demonstrate finite gradients and a real update. |
| Runtime implementation | After the reference shapes are stable, port the encoder and native actor. Keep a slow reference. Profile sequence lengths and time by menu before optimizing padding, packing or caches. | On at least 512 frozen decisions require identical masks and bindings, probability error at most 2e-5 and value error below 1e-5 across reference, packed and native paths. Test cache invalidation and reload. |
| Learner and operations | Start a private fresh run only in a released window. Save and resume its own raw and EMA weights, both critics, optimizer, RNG, lagged actor, stream positions and queues. | Compare the next update against uninterrupted execution. Reject stale schema state, nonfinite losses, invalid actions, hidden input leaks or resource guard failures. |
| Astra, launch decision | Report measured decisions/s, peak RAM and commit, disk growth, native parity and resume results. | Agree on an acceptable training budget from measured cost before changing main. Keep Schema 13 recoverable. |

Until the contract is ready, use static inspection and short single-threaded CPU checks on existing fixtures only. Avoid timing windows. Defer private simulation and GPU work to a coordinated slot. A failure goes back to the responsible implementation stage.

### First acceptance fixtures

- Rotate a reward menu with duplicates, skip and an upgraded card. Undo the permutation using external bindings. Compare logits for distinguishable actions, aggregate probability for identical copies and the unchanged value estimate. Never sort by hidden IDs.
- Change only visible HP or the announced boss on a constructed choice. Verify the deck query can attend to different cards. A change in the attention weights alone does not demonstrate a better choice.
- Reproduce the [route collision](../schema13/schema13-strategy.md) and check reachable paths against enumeration on tiny maps. Keep shared resources feasible when previewing actions.
- Exercise [Test Subject](../schema13/mechanic_audit.md#test-subject-follow-up-at-v26805) through revival. Preserve visible form history, targetability and known powers. Audit legal potion discard separately against the game UI. Vary hidden draw order, future rolls and seed behind a fixed public history. Require identical policy inputs, logits and public values.

## Policy and critic capacity

[RL-01 routing](../../combat_practice.md#head-routing-at-v26450) already separates the two policy MLPs. **Require four separate MLPs** on the shared public transformer. Route combat to cand_mlp and value_mlp, macro to cand_mlp_m and value_mlp_m. Give each independent hidden and output weights. Use the 512-wide GELU design as the reference. Only the value path may use privileged features during training. Head width remains subject to cost measurement.

[Schema 13 continuation loss](../../combat_practice.md#head-routing-at-v26450) reaches the macro value projection from combat. If retaining this target, budget a separate continuation predictor for combat states and verify its rollout-cut bootstrap. Keep the macro decision value MLP free of direct combat loss. Do not silently drop continuation targets.

**Acceptance test.** Backpropagate combat policy, combat value, continuation and practice losses separately. Require zero direct gradient on both macro MLPs. Reverse the domain check for macro losses. With nonzero Adam history verify an isolated combat step skips inactive macro parameters including moments and weight decay. On mixed batches record per-domain trunk gradient norms and alignment before clipping, plus macro logit drift on fixed menus. Distinguish shared trunk effects and global clipping from direct head updates. Decision frequency cannot substitute for measured gradient contributions.

The isolated reward reference covers one domain. Compare 128-wide ReLU policy heads with the [Silent 512-wide GELU heads](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L115-L122) on actual menu sizes. Measure the value path separately. A trunk benchmark with Schema 13 output layers excludes these costs.

## Training-only information and macro credit

**Design decision, 13 December 2026.** The player remains public. Give the training critic a privileged branch. Use a public route summary for reachable paths. The [Silent configuration](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/tools/remote/silent/train_config.json#L89-L130) enables both route summaries and future content. Its [model](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L460-L484) computes policy logits before adding draw order and pre-generated content to the value path. This establishes an implementation precedent. The variance reduction in our game distribution is unknown.

- **Public deck access.** Compare the pooled control, one token per deck card on every decision, individual deck cards only on macro decisions and a separate critic read over the deck. Replace the deck pool alone and hold all other pools fixed. Preserve duplicate counts. Record true sequence lengths, masking, encoding, policy-only inference, rollout value costs and learner costs separately. Reading the player's deck does not require hidden information.
- **Private features.** Begin with already sampled, action-independent content visible to the simulator at the decision boundary, such as pre-generated encounter lists, bosses, events and Ancients. Test a separate draw-order summary. Never advance RNG to query features. Exclude realized choices, policy-dependent outcomes, reward labels and future actions. Audit each field against the runtime before enabling it.
- **Isolation.** Join the private vector to the public context only after computing the policy path. Keep it out of actor inputs, history, caches, action selection, evaluation, PIMC and exports. Keep value data consistent at rollout cuts, next-state bootstrap, local refresh and replay. Version the private record and test restores. Preserve a public value fallback for inference. Vary private inputs at fixed public history and weights. Require identical masks, policy logits and public outputs, with a responsive private value on a controlled fixture.
- **Decision test.** On matched unseen trajectories compare public and privileged value error against completed returns and variance of unnormalized macro advantages by act and horizon. Track bias, gradient norms, fresh macro choices per second and search-free public wins. A lower variance alone can reflect incorrect targets.

### Post-transformer value interface

The [CPU reference](../../../experiments/silent_online/public_ppo/schema14_heads.py) implements the post-transformer split. PublicPolicy takes only public candidate representations and domain flags. TrainingValue embeds pre-generated content and slots separately, averages valid item vectors and concatenates the projected private summary with the public context at the selected value MLP. The projection starts at zero as in [Silent](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L237-L242). No future records enter shared attention, pooling, sequence lengths or action masks. The reference covers scalar values and synthetic future records only.

**Execution contract.** Export only the public trunk and PublicPolicy for action selection. CPU actors must skip private neural computation. Ordinary evaluation needs no future records. For training, carry compact pre-generated IDs from the simulator outside the public observation, preferably once per episode with immutable references.

### Learner version and gradient contract

1. Keep the actual behavior version t-1 and selected action log probabilities for PPO ratios. Do not transport its 256-wide context for targets. Preserve raw public records, legal bindings and private value records for current and nonterminal cut observations. Check version, lane and trajectory identity.
2. Before any optimizer step, score these records in batches with learner t under no_grad, including both the public trunk and the training-only value path. Link within trajectories, explicitly evaluate nonterminal cut successors and use zero terminal bootstrap. Build detached advantages, returns and continuation targets once for both PPO epochs. This changes the advantage baseline relative to Schema 13 local refresh, which adjusts critic targets only. It does not eliminate off-policy sampling. Check drift separately.
3. On every PPO minibatch recompute the current trunk with gradients enabled. Share that live context between policy and critic. Do not detach the critic input. Use the private features only after the trunk. Keep the public fallback separate for consumers that require public values. Never expose private data to search.
4. Verify against an uninterrupted current-learner reference, including cuts, terminal states, lag and restores. Measure GPU prepass and memory separately. No speed claim follows from no_grad alone.

The CPU reference tests two domains with a real small Torch transformer. Changing the learner changes detached targets, the value loss reaches attention weights and an optimizer step changes predictions without mutating saved targets. Full rollout integration is pending.

[Five CPU tests](../../../experiments/silent_online/public_ppo/test_schema14_heads.py) passed on 13 December 2026. A synthetic Adam step activated private sensitivity in both domains while public scores stayed identical at fixed public inputs. AdamW steps left inactive head weights and moments unchanged in both directions. The transformer, simulator export, full learner, continuation predictor and native actor are outside this test. Repeat isolation tests from the raw simulator boundary before deployment.

### Independent GAE clocks

The [Schema 14 reference](../../../experiments/silent_online/public_ppo/schema14_credit.py) starts combat_lambda and macro_lambda at 0.95 each with gamma 1.0. Equal decays use one pass. Unequal decays select each domain from two passes of the same recurrence. Continuation targets stay unchanged. Log and checkpoint both settings when integrating the learner, including refresh and diagnostic calls. No change to Schema 13.

### How much macro evidence reaches one update

The 35 diagnostic rows in segment 83ec566361ce4eaba0ff40db815c4fec from v27696 through v28251 contained 89,045 multi-option macro decisions. Sum macro_choice_count and divide by 35 and 24 minibatches per epoch. This gives 106.0 choices per 1,024-row optimizer step on average. The second epoch reuses rows. Growing the rollout alone leaves the expected composition of each step unchanged.

The [macro recurrence](../../../experiments/silent_online/public_ppo/schema10_credit.py#L6-L42) accumulates intervening combat rewards without extra lambda factors. With gamma 1, lambda 0.95 and 50 macro transitions in one uninterrupted trace, a unit terminal reward has coefficient 0.95^50 = 0.076945 before standardization. Reproduce with 201 rows, macro at multiples of four, all values zero and only a final reward of four. The first advantage is 0.307780. Add a cut at row 102 with zero bootstrap and it is zero. In live training a bootstrap can still pass estimated value across a cut. This example neither measures actual card-to-boss distances nor attributes a fraction of total learning to the critic. Count distances, forced decisions and cuts on real trajectories before changing lambda.

## Proposed training recipe

The [AlphaDefect comparison](../../alphadefect-comparison.md) informs these candidates. A historical endpoint is not a starting schedule.

- **Capacity.** Use the same frozen menus and vary two factors independently. Cross pooled versus expanded entity sequences with four blocks at width 256 and FFN 512 versus six at width 256 and FFN 1,024, with eight heads for the smaller control and four for the Silent reference. Also measure the larger model with eight heads to isolate head count. Measure warm CPU forward time and p95 on identical hardware and report encoding separately. This isolates sequence cost from the combined depth and FFN cost. No CPU microbenchmark predicts end-to-end throughput by itself. Measure actual tokens per action and tail latency. Do not silently drop visible cards to meet a speed target.
- **Exploration.** Use the approved 0.05 macro and 0.01 combat entropy coefficients. Log observed entropy on genuine choices, offer counts, skip rates and diversity by act. A low pick rate alone does not establish a bad policy.
- **Updates.** Keep ordinary PPO and Adam as the reference. Replace the 48 small steps per 24,576 decisions in the candidate. First budget 4,096 effective rows per step with two epochs (12 steps, roughly 424 multi-option macro choices per step at the measured mix). Also price 8,192 rows (6 steps, roughly 848 choices). These sizes are proposals. Match EMA in decisions, average gradients before clipping once, and verify learning rate, optimizer moments, policy lag and fresh macro throughput before selection. Record rollout size, effective minibatch size, policy lag, gradient clipping, learning rate and optimizer steps per million decisions. Evaluate progressive batch growth separately from a Muon plus Adam comparison. [REG-07](../schema13/reg07-local.md) did not establish a benefit for simply enabling GA4.
- **Smoothing.** Keep raw actors. Specify EMA by a half-life in collected decisions. For a half-life H and D new decisions, apply 2^(-D/H) once per collection. Compare longer shadows on the same weight stream. This changes evaluation smoothing only.
- **Information and practice.** Use the training-only branch above with a public control. Support tagged [combat practice](../../combat_practice.md) with separate counters and fresh macro throughput. Start with practice disabled until ordinary rollouts and restores work.
- **Evaluation.** Compare search-free sampled and greedy EMA on the same unseen seeds and log raw results separately. Track wins per 100 million decisions and per training hour, boss entry HP, enemy mortality, card coverage and caps. Use matched game versions and distinguish fresh play from practice. Do not choose an endpoint after viewing wins.

### Scratch learning rate and rollout growth

**Start the first Adam-only candidate at 2e-4.** Include 3e-4 in the initial stability check. Never inherit the mature Schema 13 rate of 5e-5 on a fresh start. This is a proposed calibration for the new learner. No live flags changed.

The [Silent history](../../alphadefect-comparison.md) started Adam at 3e-4 alongside Muon at 6e-4 on selected matrices. It grew rollout targets from 32,768 to 65,536 and 131,072 while halving rates at both transitions. The effective minibatch remained 4,096 during those increases. The later change to 8,192 coincided with restoring EMA weights. Neither the speed of early improvement nor a safe rate for an all-Adam model follows from that comparison.

For the existing 24 lanes and 1,024 horizon, start with 24,576 collected decisions and 4,096 effective rows per optimizer step. With two epochs this gives 12 steps. The first proposed growth points are 49,152 then 98,304 decisions under a fixed behavior version within each collection, with Adam rates of 1e-4 then 5e-5 for the 2e-4 candidate. Check memory, policy lag and replay freshness before increasing collection size. Keep 8,192 effective rows as a separate choice. Report the rollout size and effective minibatch independently.

Use identical initial weights and frozen rollouts for short private rate checks. Compare policy KL against the starting learner and the behavior actor, clip fraction, relative parameter movement, value drift and entropy by decision domain. Reject nonfinite or unstable updates. Compare subsequent learning on fresh games per decision and hour before promoting a schedule. Review stage changes at sustained progress and stable updates, never a single win-rate spike. Store stage, current rate, optimizer moments and decision counter in the checkpoint. Resume must restore them without resetting to the scratch rate.

## Review decision

The independent review recommended retaining warm-start compatibility and testing training changes on Schema 13 first. The project will pursue a clean initialization to avoid inheriting behavior, without assuming that inheritance caused the regression. Keep the smaller trunk as a buildable fallback. If the larger trunk is too expensive for the agreed time budget, retain the public representation work and downsize before a long run. The subsequent user decision includes privileged critic inputs and larger effective minibatches. Defer optimizer family changes. Do not repeat the prior GA4 screen as a prerequisite.

## Historical Schema 13 fork proposal

The remaining sections preserve the December 12 evidence and migration design for isolated Schema 13 experiments. The transplant requirements, 95% speed threshold and multi-start adoption rule below apply only to that fork. ARCH-11 uses the scratch plan above. [ARCH-09](schema14_deck.md) remains an offline prototype.

## What the evidence supports

| Question | Observed in Schema 13 | What would justify another trial? |
|---|---|---|
| Can the policy tell two visible paths apart? | In [ARCH-08](../schema13/schema13-strategy.md), changing the minimum visible fights before the first elite from [0, 2] to [1, 2] left encoded inputs identical. All [16 frozen policies](../schema13/schema13-strategy-history.md) reproduced the collision. | Find natural decisions with this ambiguity and measure the cost of choosing the wrong branch. |
| Does the deck read adapt to HP? | With the candidate and deck fixed, the direct contribution stayed constant within 1e-5. The full policy already responds to context. Rotating reward indices reduced one EMA Finisher interaction from +0.109 to about +0.003. | The [paired pilot](schema14_deck.md#historical-continuations) flagged one early Echoing Slash decision. Require repeated errors across fresh seeds with the current continuation player. |
| Does presentation matter? | Reversing complete candidate rows passed all 224 fixed scores. Rebuilding offers with rotated indices moved probabilities by up to 0.297 total variation. [Position withdrawal](../schema13/action-priors.md) only addresses one source. | Identify interchangeable actions where a change of display affects the chosen card and downstream outcomes. |
| Are forecasts reliable? | [ARCH-04/05](../schema13/schema13-followup-v17664.md) matched direct damage in 109/112 tuning checks. On separate boards, 661/746 card actions had forecasts and 583/635 comparable final HP values matched. Only 54/137 potion actions had forecasts. | Measure false lethal, false survival and missing predictions on unseen fights, including revivals and conflicting uses of a card. |

Use the [fixed probes](../schema13/schema13-strategy.md) to reproduce behavior. Then sample untouched menus by seed, act and decision type. On a private copy, force alternate legal first choices and pair continuations under the same frozen policy with fresh randomness. Separate close decisions from saturated logits. Keep these exploratory seeds out of the final evaluation.

## Candidate changes, one at a time

### Make presentation irrelevant where the rules allow it

Start with ordinary card rewards. Carry physical indices and instance IDs through the command binding. Remove presentation indices from the model's offer records, candidate features, resolved history and position offsets together. Compare the [unordered reward prototype](../../../experiments/silent_online/public_ppo/schema13_features.py) with the original and a position-offset-only control. Hold type priors fixed. The [first pilot](../schema13/schema13-pilot-v17408.md) had one win in twelve for both unordered rewards and control.

After undoing a permutation, require matching probabilities per legal binding and unchanged values. Exercise duplicate cards, upgrades, enchantments and skip. For indistinguishable copies compare total probability as well. Preserve action chronology, explicitly known draw order, ordered selections, target identity, map connectivity and any physical slot that affects a rule. Test that changing meaningful order still changes its encoding. Never expose a hidden ordering by sorting on engine IDs.

### Let the candidate query the deck in context

The [current read](../../../experiments/silent_online/public_ppo/schema13_model.py#L137) projects the candidate alone into a rank-32 query. The shared transformer already receives pooled deck information. First restrict the change to existing eligible menus. [ARCH-06](../schema13/schema13-experiments.md) adds event and bundle coverage and needs a separate comparison.

For candidate `a` with existing query `q₀(a)` and the owning observation's public transformer context `h`, try

    q(a,h) = q₀(a) + q₀(a) ⊙ tanh(LayerNorm(h) W)

Initialize `W` to zero. Preserve deck keys, values, masking, output projection and base logits. This gives exact initial queries and allows HP or an announced boss to change which cards matter. Project once per eligible observation, then gather by tile owner in [Torch](../../../experiments/silent_online/public_ppo/schema13_torch.py) and by row in the [native actor](../../../experiments/silent_online/public_ppo/schema13_actor.c). At width 256 this adds 8,192 weights and one 256 × 32 projection per eligible observation plus elementwise work per candidate.

Compare against both unmodified Schema 13 and an equal-parameter candidate-only gate using the candidate embedding in place of `h`. Measure their actual costs separately. Require a learned deck-by-context effect on held-out controlled examples with opposite labels, stable under rotations. Reject the extra context if the simpler gate explains the gain.

### Show feasible consequences and routes

- **Combat.** Build on [public effects](../../../experiments/silent_online/public_ppo/schema12_effects.py). Compare end now with one legal play or potion followed by end turn. Encode immediate block, HP loss, incoming damage, final HP and HP saved with explicit validity and uncertainty. Distinguish zero HP, revival, death, a pending choice and an unknown next draw. Use [restored host checks](../../../experiments/silent_online/public_ppo/end_turn_projection.md) only for validation.
- **Hand conflicts.** Two [per-enemy maxima](../../../experiments/silent_online/public_ppo/hand_damage.md) may spend the same energy or card twice. Require one feasible sequence for a joint kill. Track consumed instances, energy, targets, discards and play order. Bound work per hand and mark incomplete searches unknown. Include two enemies killable separately by one card and a true multi-target counterexample.
- **Routes.** Extend the [public path summaries](../../../experiments/silent_online/public_ppo/map_context.py) to the policy through a separate input. At map choices bind summaries to legal destinations. At rewards, shops, rests and events summarize reachable branches from the current node. Preserve paths where a shop and rest can both precede an elite. Independent minima can combine incompatible branches. Keep Unknown rooms distinct from fights. Compare map-only, wider macro coverage and joint paths separately.

The [ARCH-01 follow-up](../schema13/schema13-followup-v17664.md) separated 71/71 constructed pairs but won **2/64 versus 8/64** after only 8,192 decisions per arm. Require those separations, agreement with exhaustive paths on small maps and a natural ambiguity estimate before revisiting it. A correct encoding alone cannot justify adoption.

### Audit content before adding capacity

Trace each visible card, upgrade, enchantment, relic, potion, power, enemy intent and announced boss from host export through vocabulary, effect calculation, wire encoding and candidate binding. Count missing IDs, collisions, stale values, truncation and unsupported interactions by frequency and consequence. Include preview changes after acquiring or upgrading a card. Validate the reference and [compiled encoder](../../../experiments/silent_online/public_ppo/_schema12_wire.pyx) on the same fixtures.

For future content retain only public facts and rule-derived possibilities. Exclude unrevealed encounters, generated rewards, hidden pile order, RNG, seeds and save internals from policy and critics. Vary private state behind identical public observations and require identical inputs and outputs. The privileged value input in [AlphaDefect](../../alphadefect-comparison.md) falls outside this design.

Only after a reproducible capacity limit, compare two additional residual blocks with zero-initialized output projections against the unchanged trunk and a cheaper targeted branch. Depth adds work to every decision. Keep optimizer, exploration and reward experiments separate.

## Proposed gates for an isolated fork

These are suggested thresholds for a future protocol. Freeze them, the endpoint, the training budget and seed allocation before looking at outcomes.

1. **Import and resume.** Follow the [Schema 13 migration precedent](../schema13/schema13_design.md). Pin the source boundary, vocabulary, schema, runtime and hashes. Copy raw and EMA separately, both critics, auxiliary heads, inherited optimizer moments and counters. Preserve the lagged actor, RNG and replay state in both arms. Initialize only new optimizer slots. Use a new ABI, DLL and directory. Append zero-output side branches outside existing attention and pooling. Keep legacy inputs and priors intact for parity, then change ordering only in its own arm.
2. **Prove equivalence and trainability.** On at least 512 frozen rows plus adversarial fixtures, require identical masks, bindings and top choices and maximum absolute logit and critic error below 1e-5 within each backend before and after reload. Activate nonzero branches and compare NumPy, CPU Torch, packed and padded learner paths and native batches of one to four. Require probability error ≤2e-5 and critic error <1e-5. Check finite gradients, a real parameter update, cache refresh, empty decks and large menus. Block any leak, invalid binding or failed parity check.
3. **Measure cost.** Alternate warmed control and candidate in both orders. Include encoding, transfer, actor and learner time, peak memory, p95 latency by decision and end-to-end decisions per second using [overlap timing](../schema13/schema13-ppo-cost.md). Reject a branch below 95% of control throughput or with new integrity failures before a strength trial.
4. **Test strength.** Compare one change per fork at equal wall time across at least three paired training starts. Evaluate fixed EMA endpoints on unseen paired seeds under the [same sampling protocol](../../evaluation.md), without search. [Size the test](../schema13/schema13-ppo-cost.md#sizing-a-possible-strength-test) for a one-point effect using pilot disagreement rates. Even 4,096 pairs can be underpowered. Report raw separately, per-start effects and uncertainty over starts and paired seeds. Propose adoption only for a mean gain of at least one A10 win percentage point, a paired 95% interval wholly above zero and a positive mean after removing any one start. Retain the control on a loss or inconclusive evidence. Recheck combinations against their strongest simpler control.
