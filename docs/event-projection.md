# EVENT-04 · Public option consequences

The user expanded the [audit](event-audit.md) proposal to all event families. This is a separate, opt-in Schema 14 checkpoint contract. No production checkpoint, PPO objective, practice allocation, game rule or live sampling setting changed.

## Representation

The [rules](../experiments/silent_online/public_ppo/schema14_event_rules.py) cover 61 ordinary event menus, 101 observed gifts across eight Ancients, terminal Architect dialogue and the separate Fake Merchant shop path. The shop already exposes the actual listings and costs and retains its previous encoding. For choices with multiple pages, a page-specific rule takes precedence. Trial verdicts and the final Tablet of Truth upgrade are examples. Tinker Time rider sets identify the selected card type. Forced navigation remains a legal action.

The [host](../experiments/silent_online/public_ppo/patch-v0114/EventOffers.cs) reads existing offer variables, occupied slots and public deck predicates. The [projector](../experiments/silent_online/public_ppo/schema14_events.py) adds signed amounts, nominal balances, effective healing capped at missing HP, slot availability, gains, losses, random pools, counts, delays, triggers and target summaries to individual options. These describe the offer before downstream modifiers and player selections. They do not predict generated items, post-fight health, successful purchases or final deck strength. Target counts describe the current deck, including energy costs and existing modifiers. They do not simulate later rerolls or upgrades.

- At Ranwid, only Gold gets the price. Potion and Relic carry the sacrificed item, and Relic alone gets two random relics.
- The Future of Potions uses the actual belt slot for binding. The policy sees the item, displayed reward type and rarity. Physical position is excluded. Identical potions with identical offers may legitimately tie.
- Sapphire Seed, Wood Carvings and other enchants use engine eligibility, including the class restriction on Self Help Book. Slither exposes the range and the cost distribution without assigning a desirability score.
- The 45 previously omitted variable pairs include display data. The implementation uses decision amounts where applicable and derives Wongo points from the purchase. It excludes the arbitrary Trial entrant number, an energy icon prefix and post-purchase Wongo account counters. The rules do not invent values for unresolved or ambiguous displays.

## Migration and checks

A shared, zero-initialized item term connects the offered sacrifice and matching inventory row. Adding a live second actor reference would immediately feed a trained, nonzero vector into the policy. A shared tag keeps the original scores intact. Existing IDs and numeric coefficients remain unchanged. The [conversion](../experiments/silent_online/public_ppo/schema14_event_migrate.py) appends 1,833 vocabulary entries to 25,827, including item identities, and zero-extends the actor, shadows and Adam moments. It verifies the old active menu once per stream. The sidecar stays outside transcript hashes. The manifest includes the normalized projection source digest and the isolated host fingerprint.

Use CPU Torch and the pinned v29728 source from the repository root. The [rehearsal](../scripts/check_event_projection.py) uses temporary storage and never publishes to the main run.

```powershell
.venv/cpu/Scripts/python.exe scripts/check_event_projection.py artifacts/public-ppo-schema14-v114-main/train/v29728.pt --replay
```

The [tests](../experiments/silent_online/public_ppo/test_schema14_events.py) check all 273 archived option keys, duplicate items, belt gaps, locks, clipping, page-specific outcomes and target separation. A synthetic gradient test changes only two new potion embeddings. Swapping the buttons preserves the learned item preference. This tests learnability only.

## Observed results

The v29728 rehearsal checked 81 screens across all 71 classes, including follow-ups at Museum, Doll Room, Trial, Tinker Time and Tablet. Python and the compiled packer agreed. The native FP32 and BF16 actors each reproduced their original logits exactly on all 81 screens. All 24 inherited streams, including two practice streams and 9,807 recorded actions in total, passed two restoration cycles with no changed boundary menus. Separate direct probes reached 97 of the 101 recorded gifts across 40 seeds. A low-resource stress fixture with 3 HP, no gold, no potions and two basic cards packed all 60 returned event menus. Direct probes bypass entry requirements.

## Remaining evaluation

Direct entry bypasses normal route eligibility. Fixtures do not cover every randomized outcome, multiplayer variant or minigame. A change in preference or entropy alone cannot establish a win-rate gain. Before drawing strategic conclusions, use fresh seeds, unseen item combinations, matched continuations and a matched training budget. Compare boss survival and terminal wins grouped by seed, and monitor throughput and memory. Preserve rollback and the current checkpoint lineage for any future activation.
