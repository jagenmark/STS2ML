# Silent card sequencing handoff

19 December 2026 · Schema 14 · Source review only · Local baseline a3680384

## Decision for the next owner

Start with the cost of each legal play **without the limited free-play effect**, plus the number of applicable charges. Keep the actual payable cost. Test this alongside a small, separately switchable set of explicit effect fields for Burst and Expose. Avoid a rule forcing expensive cards first. A cheap draw, lethal or a required setup can be better. No architecture change or training run has been approved by this review.

## What we measured

The [sequencing audit](../../ideas.md) used greedy EMA v28836 in full-game mode on 204 matched human inventories. These are reconstructed fight contexts, separate from the [natural draft panel](../../evidence/phase3/cards.md). The private Helmer file is `artifacts/human-decks/order-check-v28836.jsonl`. It does not travel in a Git pull.

- **Pounce.** 66 inventories, 75 plays. All 74 with a following decision showed Free Skill. The packed actor gets the power ID and amount. Eligible Skills show zero cost. Six discounts were consumed next turn. After excluding two ties and one stacked discount only three cases had differently priced Skills available together and both played. The more expensive one went first once. This is too little to estimate a preference.
- **Burst.** Only 3 of 13 plays were followed by a manually played Skill that turn. Nine were immediately followed by ending the turn. Check legal follow-ups, automatic plays and lethal before calling a mistake. Our projection retains ID and upgrade but drops the numeric variable `skills`. This alone cannot explain the sequencing.
- **Expose.** In 15 of 129 plays the agent had already attacked the same target without Vulnerable while Expose was legal. Compare net damage and the state after the sequence, including block, Artifact and any relevant triggers.

Trace [host export](../../../scripts/headless/ObservationExport.cs) through [card variables and player powers](../../../experiments/silent_online/public_ppo/schema14_public.py) and [candidate bindings](../../../experiments/silent_online/public_ppo/schema14_actions.py). Wraith Form loses `wraithformpower` while keeping Intangible. Acrobatics and Blade Dance have different IDs but both expose a base count of three without a shared operation label distinguishing draw from Shiv creation.

## What the public implementations do

### AlphaDefect

The [historical v0.111 card encoder][old] reads modified hand cost, writes up to two extra numbers beyond damage and block, and records selected local modifier expirations. Burst's skill count can fit in a generic numeric slot without a per-name whitelist. That slot does not identify the operation. [Candidate previews][cand] use play counts for damage and block. Local modifier expiration is a different mechanism from a limited player buff.

In v0.114 [power records][power] carry identity and amount. [CostNoFree and FreeLayersFor][free] retain other cost modifiers while excluding specific late free-play hooks and counting applicable charges up to three. [EndTurn][end] uses these values in a constrained hand calculation. This is evidence for a better estimate of what the hand can accomplish, not evidence that every candidate receives a dedicated price before the discount. [Silent defaults to format 23][fmt], where [F113 normally applies][gate]. [Format 29 recognizes Expose as a Vulnerable source][expose]. Do not attribute that branch to default Silent or infer the training settings of the historical checkpoint from current source.

### SpireNet

The [live card row][row] includes modified price, cost flags and display color. [Printed variables][var] have names, shown, base and enchanted values, with target previews where relevant. [The model][net] pools variables to their owners and matching actions. A separate [catalog cost][catalog] feeds the [static field schema][vocab] and [StaticPrior][prior] when a catalog is supplied. This is upgrade-aware nominal cost, distinct from the current cost with just one buff removed.

[The calculator][local] uses local cost as a fallback for eligible discounted cards, with special handling such as Corruption. [Within a subset][waive] it assigns limited energy waivers to the most expensive eligible entries. This estimates affordability and does not dictate play order. [Class mechanics][class] also distinguish Shiv generation and payoff.

[Silent S54][run] enables calc, structured observations, class and tactical mechanics, with ID dropout set to zero. [Burst replay accounting][burst] has its own [bit 19][bits], absent from the [listed reset mask 6939][mask]. Do not assume that optional branch ran from calc alone. This is a source and config audit, without runtime traces of either external model.

## Smallest useful follow-up

1. On frozen public states log current cost, upgrade-aware nominal cost, cost excluding only the applicable limited waiver, charge count and whether this play consumes one. Keep unknown, X and intrinsic zero distinct. Validate against engine behavior for stacked buffs, local discounts, expiration and free cards that still consume a charge. Never query hidden draw order.
2. Keep the existing hand and target references. Add a separate test for numeric repeat count, valid follow-up type and expiration, plus target-specific block removal and Vulnerable application. Check the actual patch rules. Test draw, discard and Shiv creation separately. Avoid importing the entire hand optimizer before measuring incremental benefit.
3. For an approved model change, zero-initialize the new output projection and verify unchanged initial logits, values and replay across Python, packed native, overlap and desktop paths. Preserve optimizer, EMA and checkpoint compatibility. Zero initialization tests migration only. Measure learned behavior on unseen matched starts after equal training budgets, with survival, HP, potions, sequencing and throughput. Cluster by source game. Keep draft transfer separate.

[old]: https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/Cards.cs#L32-L120
[cand]: https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/Candidates.cs#L58-L131
[power]: https://github.com/hmty-CHEN/AlphaDefect-Public/blob/e7b9e721301563f6058285f637e0052b7708c17e/game-v0.114.0/engine/Sts2Headless/Engine/Obs/Creatures.cs#L52-L86
[free]: https://github.com/hmty-CHEN/AlphaDefect-Public/blob/e7b9e721301563f6058285f637e0052b7708c17e/game-v0.114.0/engine/Sts2Headless/Engine/Obs/Gains26.cs#L91-L122
[end]: https://github.com/hmty-CHEN/AlphaDefect-Public/blob/e7b9e721301563f6058285f637e0052b7708c17e/game-v0.114.0/engine/Sts2Headless/Engine/Obs/EndTurn.cs#L446-L470
[fmt]: https://github.com/hmty-CHEN/AlphaDefect-Public/blob/e7b9e721301563f6058285f637e0052b7708c17e/game-v0.114.0/engine/Sts2Headless/Engine/Obs/Format.cs#L134-L141
[gate]: https://github.com/hmty-CHEN/AlphaDefect-Public/blob/e7b9e721301563f6058285f637e0052b7708c17e/game-v0.114.0/engine/Sts2Headless/Engine/Observation.cs#L102-L103
[expose]: https://github.com/hmty-CHEN/AlphaDefect-Public/blob/e7b9e721301563f6058285f637e0052b7708c17e/game-v0.114.0/engine/Sts2Headless/Engine/Obs/Gains29.cs#L264-L272
[row]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/SpireHost.Obs/Encoding/ObsEncoder.Cards.cs#L811-L856
[var]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/SpireHost.Obs/Encoding/ObsEncoder.Cards.cs#L904-L952
[net]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/spire/model.py#L873-L898
[catalog]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/SpireHost.Obs/Vocab/CatalogExport.cs#L96-L99
[vocab]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/spire/vocab.py#L151
[prior]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/spire/model.py#L285-L333
[local]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs#L1846-L1892
[waive]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs#L4217-L4268
[class]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/spire/class_mech.py#L155-L159
[run]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/configs/runs/S54-silent-19m-dread-v01140.json#L33-L69
[burst]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs#L1157-L1160
[bits]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/spire/schema.py#L409-L438
[mask]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/configs/runs/S54-silent-19m-dread-v01140.json#L268
