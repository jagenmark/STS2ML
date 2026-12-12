# Schema 14 proposal for public decisions

**Start by finding decisions where the missing distinction changes outcomes.** A visible route collision is reproducible. The case for a more expressive deck query still depends on finding repeatable mistakes. Neither finding explains the [historical win decline](schema13-win-trend.md).

This is a design proposal as of 12 December 2026. [ARCH-09](schema14_deck.md) tested an isolated CPU prototype on 55 offers and linked 24 historical decisions to paired outcomes. The pilot closed without a native port. No new schema or migration is active. Follow the [experiment register](experiments/README.md) for existing trials and [Active Main Run](../AGENTS.md#active-main-run) for operating instructions.

## What the evidence supports

| Question | Observed in Schema 13 | What would justify another trial? |
|---|---|---|
| Can the policy tell two visible paths apart? | In [ARCH-08](schema13-strategy.md), changing the minimum visible fights before the first elite from [0, 2] to [1, 2] left encoded inputs identical. All [16 frozen policies](schema13-strategy-history.md) reproduced the collision. | Find natural decisions with this ambiguity and measure the cost of choosing the wrong branch. |
| Does the deck read adapt to HP? | With the candidate and deck fixed, the direct contribution stayed constant within 1e-5. The full policy already responds to context. Rotating reward indices reduced one EMA Finisher interaction from +0.109 to about +0.003. | The [paired pilot](schema14_deck.md#historical-continuations) flagged one early Echoing Slash decision. Require repeated errors across fresh seeds with the current continuation player. |
| Does presentation matter? | Reversing complete candidate rows passed all 224 fixed scores. Rebuilding offers with rotated indices moved probabilities by up to 0.297 total variation. [Position withdrawal](action-priors.md) only addresses one source. | Identify interchangeable actions where a change of display affects the chosen card and downstream outcomes. |
| Are forecasts reliable? | [ARCH-04/05](schema13-followup-v17664.md) matched direct damage in 109/112 tuning checks. On separate boards, 661/746 card actions had forecasts and 583/635 comparable final HP values matched. Only 54/137 potion actions had forecasts. | Measure false lethal, false survival and missing predictions on unseen fights, including revivals and conflicting uses of a card. |

Use the [fixed probes](schema13-strategy.md) to reproduce behavior. Then sample untouched menus by seed, act and decision type. On a private copy, force alternate legal first choices and pair continuations under the same frozen policy with fresh randomness. Separate close decisions from saturated logits. Keep these exploratory seeds out of the final evaluation.

## Candidate changes, one at a time

### Make presentation irrelevant where the rules allow it

Start with ordinary card rewards. Carry physical indices and instance IDs through the command binding. Remove presentation indices from the model's offer records, candidate features, resolved history and position offsets together. Compare the [unordered reward prototype](../experiments/silent_online/public_ppo/schema13_features.py) with the original and a position-offset-only control. Hold type priors fixed. The [first pilot](schema13-pilot-v17408.md) had one win in twelve for both unordered rewards and control.

After undoing a permutation, require matching probabilities per legal binding and unchanged values. Exercise duplicate cards, upgrades, enchantments and skip. For indistinguishable copies compare total probability as well. Preserve action chronology, explicitly known draw order, ordered selections, target identity, map connectivity and any physical slot that affects a rule. Test that changing meaningful order still changes its encoding. Never expose a hidden ordering by sorting on engine IDs.

### Let the candidate query the deck in context

The [current read](../experiments/silent_online/public_ppo/schema13_model.py#L137) projects the candidate alone into a rank-32 query. The shared transformer already receives pooled deck information. First restrict the change to existing eligible menus. [ARCH-06](schema13-experiments.md) adds event and bundle coverage and needs a separate comparison.

For candidate `a` with existing query `q₀(a)` and the owning observation's public transformer context `h`, try

    q(a,h) = q₀(a) + q₀(a) ⊙ tanh(LayerNorm(h) W)

Initialize `W` to zero. Preserve deck keys, values, masking, output projection and base logits. This gives exact initial queries and allows HP or an announced boss to change which cards matter. Project once per eligible observation, then gather by tile owner in [Torch](../experiments/silent_online/public_ppo/schema13_torch.py) and by row in the [native actor](../experiments/silent_online/public_ppo/schema13_actor.c). At width 256 this adds 8,192 weights and one 256 × 32 projection per eligible observation plus elementwise work per candidate.

Compare against both unmodified Schema 13 and an equal-parameter candidate-only gate using the candidate embedding in place of `h`. Measure their actual costs separately. Require a learned deck-by-context effect on held-out controlled examples with opposite labels, stable under rotations. Reject the extra context if the simpler gate explains the gain.

### Show feasible consequences and routes

- **Combat.** Build on [public effects](../experiments/silent_online/public_ppo/schema12_effects.py). Compare end now with one legal play or potion followed by end turn. Encode immediate block, HP loss, incoming damage, final HP and HP saved with explicit validity and uncertainty. Distinguish zero HP, revival, death, a pending choice and an unknown next draw. Use [restored host checks](../experiments/silent_online/public_ppo/end_turn_projection.md) only for validation.
- **Hand conflicts.** Two [per-enemy maxima](../experiments/silent_online/public_ppo/hand_damage.md) may spend the same energy or card twice. Require one feasible sequence for a joint kill. Track consumed instances, energy, targets, discards and play order. Bound work per hand and mark incomplete searches unknown. Include two enemies killable separately by one card and a true multi-target counterexample.
- **Routes.** Extend the [public path summaries](../experiments/silent_online/public_ppo/map_context.py) to the policy through a separate input. At map choices bind summaries to legal destinations. At rewards, shops, rests and events summarize reachable branches from the current node. Preserve paths where a shop and rest can both precede an elite. Independent minima can combine incompatible branches. Keep Unknown rooms distinct from fights. Compare map-only, wider macro coverage and joint paths separately.

The [ARCH-01 follow-up](schema13-followup-v17664.md) separated 71/71 constructed pairs but won **2/64 versus 8/64** after only 8,192 decisions per arm. Require those separations, agreement with exhaustive paths on small maps and a natural ambiguity estimate before revisiting it. A correct encoding alone cannot justify adoption.

### Audit content before adding capacity

Trace each visible card, upgrade, enchantment, relic, potion, power, enemy intent and announced boss from host export through vocabulary, effect calculation, wire encoding and candidate binding. Count missing IDs, collisions, stale values, truncation and unsupported interactions by frequency and consequence. Include preview changes after acquiring or upgrading a card. Validate the reference and [compiled encoder](../experiments/silent_online/public_ppo/_schema12_wire.pyx) on the same fixtures.

For future content retain only public facts and rule-derived possibilities. Exclude unrevealed encounters, generated rewards, hidden pile order, RNG, seeds and save internals from policy and critics. Vary private state behind identical public observations and require identical inputs and outputs. The privileged value input in [AlphaDefect](alphadefect-comparison.md) falls outside this design.

Only after a reproducible capacity limit, compare two additional residual blocks with zero-initialized output projections against the unchanged trunk and a cheaper targeted branch. Depth adds work to every decision. Keep optimizer, exploration and reward experiments separate.

## Proposed gates for an isolated fork

These are suggested thresholds for a future protocol. Freeze them, the endpoint, the training budget and seed allocation before looking at outcomes.

1. **Import and resume.** Follow the [Schema 13 migration precedent](schema13_design.md). Pin the source boundary, vocabulary, schema, runtime and hashes. Copy raw and EMA separately, both critics, auxiliary heads, inherited optimizer moments and counters. Preserve the lagged actor, RNG and replay state in both arms. Initialize only new optimizer slots. Use a new ABI, DLL and directory. Append zero-output side branches outside existing attention and pooling. Keep legacy inputs and priors intact for parity, then change ordering only in its own arm.
2. **Prove equivalence and trainability.** On at least 512 frozen rows plus adversarial fixtures, require identical masks, bindings and top choices and maximum absolute logit and critic error below 1e-5 within each backend before and after reload. Activate nonzero branches and compare NumPy, CPU Torch, packed and padded learner paths and native batches of one to four. Require probability error ≤2e-5 and critic error <1e-5. Check finite gradients, a real parameter update, cache refresh, empty decks and large menus. Block any leak, invalid binding or failed parity check.
3. **Measure cost.** Alternate warmed control and candidate in both orders. Include encoding, transfer, actor and learner time, peak memory, p95 latency by decision and end-to-end decisions per second using [overlap timing](schema13-ppo-cost.md). Reject a branch below 95% of control throughput or with new integrity failures before a strength trial.
4. **Test strength.** Compare one change per fork at equal wall time across at least three paired training starts. Evaluate fixed EMA endpoints on unseen paired seeds under the [same sampling protocol](evaluation.md), without search. [Size the test](schema13-ppo-cost.md#sizing-a-possible-strength-test) for a one-point effect using pilot disagreement rates. Even 4,096 pairs can be underpowered. Report raw separately, per-start effects and uncertainty over starts and paired seeds. Propose adoption only for a mean gain of at least one A10 win percentage point, a paired 95% interval wholly above zero and a positive mean after removing any one start. Retain the control on a loss or inconclusive evidence. Recheck combinations against their strongest simpler control.
