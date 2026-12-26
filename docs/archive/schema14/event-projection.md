# EVENT-04 · Public option consequences

The user expanded the [audit](event-audit.md) proposal to all event families. The original offline extension became part of the active Schema 14 contract at v30096 with EVENT-06.

## Representation

The [rules](../../../experiments/silent_online/public_ppo/schema14_event_rules.py) cover 61 ordinary event menus, 101 observed gifts across eight Ancients, terminal Architect dialogue and the separate Fake Merchant shop path. The shop already exposes the actual listings and costs and retains its previous encoding. For choices with multiple pages, a page-specific rule takes precedence. Trial verdicts and the final Tablet of Truth upgrade are examples. Tinker Time rider sets identify the selected card type. Forced navigation remains a legal action.

The [host](../../../experiments/silent_online/public_ppo/patch-v0114/EventOffers.cs) reads existing offer variables, occupied slots and public deck predicates. The [projector](../../../experiments/silent_online/public_ppo/schema14_events.py) adds signed amounts, nominal balances, effective healing capped at missing HP, slot availability, gains, losses, random pools, counts, delays, triggers and target summaries to individual options. These describe the offer before downstream modifiers and player selections. They do not predict generated items, post-fight health, successful purchases or final deck strength. Target counts describe the current deck, including energy costs and existing modifiers. They do not simulate later rerolls or upgrades.

- At Ranwid, only Gold gets the price. Potion and Relic carry the sacrificed item, and Relic alone gets two random relics.
- The Future of Potions uses the actual belt slot for binding. The policy sees the item, displayed reward type and rarity. Physical position is excluded. Identical potions with identical offers may legitimately tie.
- Sapphire Seed, Wood Carvings and other enchants use engine eligibility, including the class restriction on Self Help Book. Slither exposes the range and the cost distribution without assigning a desirability score.
- The 45 previously omitted variable pairs include display data. The implementation uses decision amounts where applicable and derives Wongo points from the purchase. It excludes the arbitrary Trial entrant number, an energy icon prefix and post-purchase Wongo account counters. The rules do not invent values for unresolved or ambiguous displays.

## Migration and checks

A shared, zero-initialized item term connects the offered sacrifice and matching inventory row. Adding a live second actor reference would immediately feed a trained, nonzero vector into the policy. A shared tag keeps the original scores intact. Existing IDs and numeric coefficients remain unchanged. The [conversion](../../../experiments/silent_online/public_ppo/schema14_event_migrate.py) originally appended 1,833 vocabulary entries to 25,827, including item identities, and zero-extends the actor, shadows and Adam moments. It verifies the old active menu once per stream. The sidecar stays outside transcript hashes. The manifest includes the normalized projection source digest and the isolated host fingerprint.

Use CPU Torch and the pinned v29728 source from the repository root. The [rehearsal](../../../scripts/archive/schema14/check_event_projection.py) uses temporary storage and never publishes to the main run.

```powershell
.venv/cpu/Scripts/python.exe scripts/archive/schema14/check_event_projection.py artifacts/public-ppo-schema14-v114-main/train/v29728.pt --replay
```

The [tests](../../../experiments/silent_online/public_ppo/test_schema14_events.py) check all 273 archived option keys, duplicate items, belt gaps, locks, clipping, page-specific outcomes and target separation. A synthetic gradient test changes only two new potion embeddings. Swapping the buttons preserves the learned item preference. This tests learnability only.

## Observed results

The v29728 rehearsal checked 81 screens across all 71 classes, including follow-ups at Museum, Doll Room, Trial, Tinker Time and Tablet. Python and the compiled packer agreed. The native FP32 and BF16 actors each reproduced their original logits exactly on all 81 screens. All 24 inherited streams, including two practice streams and 9,807 recorded actions in total, passed two restoration cycles with no changed boundary menus. Separate direct probes reached 97 of the 101 recorded gifts across 40 seeds. A low-resource stress fixture with 3 HP, no gold, no potions and two basic cards packed all 60 returned event menus. Direct probes bypass entry requirements.

## EVENT-05 · Independent review and offline experiments

The revised host is `perf06-events-v3`. The revised event contract has 27,634 terms (1,807 additions). It removes unsigned gift duplicates, applies max-HP gain or clamping before HP loss, corrects the Pael enchant amounts and Golden Fysh continuation, and binds the card already shown by Slippery Bridge with its upgrade level. Ambiguous item names and wax prefixes still do not identify hidden inventory instances. Resume requires a matching `event-start.json` with version, manifest and terms, after the curse boundary on a 16-grid. Publish after four updates at that boundary. The revised contract repeated the 81-screen parity check with both native actors and both passes over 24 streams (9,807 choices, no menu changes).

### Sharing trained item identities

The [offline probe](../../../experiments/silent_online/public_ppo/schema14_event_probe.py) maps all 1,426 offer identity terms to existing actor ID rows and scales their input coefficients. Inventory already carries those IDs and is left alone. Zero uses the migrated batch unchanged. Positive gains replace the new identity on offer rows only. These are separate fixed tests at migration, not an online schedule. No optimizer step or reward label is involved.

In the [v29728 behavior actor probe](../../evidence/event-transfer.csv), 47 of 81 screens changed probabilities at full gain. Gains of 0.1, 0.25, 0.5 and 1 changed the first choice on 3, 4, 7 and 10 screens. Total variation is half the sum of absolute probability changes. At full gain The Future of Potions moved from a tie to 77.95% on the first button. Ranwid kept its first choice. Sapphire Seed has no named item to share. These constructed screens bypass route eligibility. None met the 99% exploration trigger with at least two buttons. Do not infer strategic gains or typical confidence from them.

### Exploration and matched continuations

The [route report](../../evidence/event-exploration.csv) takes the first multi-button event choice per ordinary visit on 192 archived v29440 greedy routes. It normalizes rounded probabilities. For a top probability of at least 99%, mix 90% of the original distribution with 10% spread uniformly over other legal buttons. This affected 434 of 1,172 visits across 44 of 60 observed event types. On these fixed menus expected non-top samples rise from 1.25 to 44.53. Greedy execution itself never samples. The test catches all 12 Sapphire Seed and 15 Wood Carvings visits but only 2 of 15 Ranwid visits. A stable ranking can coexist with substantial sampling. Measure coverage by menu and context on training rollouts before increasing exploration. Any online mixture would need consistent behavior and learner probabilities, entropy, replay and checkpoint handling.

The [runner](../../../scripts/archive/schema14/event_branches.py) replays each natural prefix, restores the same snapshot for every button and continues greedily including target choice. All 27 baseline terminal receipts matched. Across 69 continuations, Eat won 7/12 and Plant 6/12 (one rescue, two lost wins). Torus won 10/15, Bird 11/15 (two rescues, one lost win) and Snake 7/15 (zero rescues, three lost wins). Only the first button was forced. There is no controlled comparison of a chosen three-cost target. These small, potentially overlapping seed groups cannot establish which strategy is best. Blank wins denote unplayed branches. Keep evaluation seeds out of training.

Reproduce with CPU Torch from the repository root. The optional second argument of the branch runner reads completed files without running games.

```powershell
.venv/cpu/Scripts/python.exe scripts/archive/schema14/check_event_projection.py artifacts/public-ppo-schema14-v114-main/train/v29728.pt --replay --probe docs/evidence/event-transfer.csv
.venv/cpu/Scripts/python.exe scripts/archive/schema14/event_branches.py artifacts/event05-branches
.venv/cpu/Scripts/python.exe scripts/archive/schema14/event_branches.py artifacts/event05-branches docs/evidence/event-exploration.csv
```

## EVENT-06 · Training integration

The active event manifest from v30096 is `b55936d1d73b3ed431a05d3e3735f0bce3df7d1ca9b758939fd93a127fb044d4`. The migration at 1,500,512,256 decisions preserved 98 Adam entries and 702,336 optimizer steps. All 24 streams passed two restorations with 9,189 recorded choices and no changed menus. Keep `train/v30096.pin`, `train/event-start.json` and the original checkpoint, metadata and source revision in `artifacts/s14-rollback-curse-v30096`. The new [contract](../../../experiments/silent_online/public_ppo/schema14_events.py) fingerprints the transfer and exploration rules. The [migration](../../../experiments/silent_online/public_ppo/schema14_event_migrate.py) records the source version on each stream. Resume verifies that all 24 starts match the event receipt. Retain the original checkpoint and receipt for rollback.

- Training and evaluation use the same linear item coefficient, clipped to [0, 1], from (actor version minus migration version) divided by 256. This duration is a conservative implementation choice, not a measured optimum. At zero the old logits are preserved. Positive coefficients address the actual trained ID on option rows. The collector discards the old flat cache so the learner sees exactly the transformed terms. Evaluation uses the checkpoint version. The training actor can lag by one update.
- The approved restart uses [unshifted collection](../../../experiments/silent_online/public_ppo/schema14_collect.py) for all menus. The optimizer, sampler state, migration receipt and event contract at v30096 are unchanged. The shared input ramp restarts from zero. Keep the retired branch in `artifacts/s14-event06-exploration-retired` outside active statistics. Versions after v30096 are reused, so identify runs by segment as well as version.

### Retired exploration branch

- The original collector considered only the first multi-button menu per ordinary event visit in full-game training. The visit key includes trajectory, act, floor and event, and survives rollout cuts. Ancients, forced choices, practice mode and evaluation receive no exploration. The 99% trigger and 10% alternative mass follow EVENT-05. A single random draw samples the resulting distribution.
- The [shard](../../../experiments/silent_online/public_ppo/schema14_shard.py) stores sparse per-menu logit offsets in the event header only. For behavior logits z and desired sampling distribution q, freeze log(q) minus (z minus max(z)). The [learner](../../../experiments/silent_online/public_ppo/schema14_learner.py) adds these constants to its own logits for the initial target pass, both PPO epochs and entropy. At the behavior weights this recovers q. Holding the shift fixed allows substantial gradients on rare choices. It is an exploration policy conditional on the frozen behavior actor. Recomputing a constant probability floor at every step would strongly attenuate those gradients. No offsets enter public features or evaluation.

The v29728 CPU rehearsal repeated the 81-screen migration and all 24 stream checks. A separate fresh 128-decision BF16 native lane using full transfer hit one qualifying menu at Whispering Hollow. The packed CPU PPO backward pass on that menu produced finite gradients (embedding gradient norm 3.59). No optimizer update was applied. This checks execution, not improved decisions. The [fixture tests](../../../experiments/silent_online/public_ppo/test_schema14_events.py) also exercise restored visits, extreme confidence, packed and dense logits, and gradients into existing potion rows.

```powershell
.venv/cpu/Scripts/python.exe scripts/archive/schema14/check_event_projection.py artifacts/public-ppo-schema14-v114-main/train/v29728.pt --training --replay
```

## Live instability after v30096

The original gradient test did not cover large changes between consecutive actors. The [fixed-menu diagnostic](../../evidence/event06-drift.csv) uses the first direct fixture in [the rehearsal](../../../scripts/archive/schema14/check_event_projection.py) for each ordinary event and Ancient with at least two buttons (66 menus total). Only triggered ordinary menus appear in the CSV. For each checkpoint compare its frozen BF16 behavior actor with its raw actor run through the native FP32 path on the same inputs. Use the behavior gain (version minus 30097, divided by 256, floored at zero), and repeat at zero and one. The raw comparison is a CPU proxy, not a reconstruction of actual GPU minibatches. The precision column compares the same behavior weights in BF16 and FP32. Every probability column tracks the behavior favorite. Remixed means applying the original probability rule afresh to the raw actor, as a diagnostic only.

At v30144, v30208 and v30272 the scheduled gain triggered 5, 26 and 50 menus. The frozen shift drove the original favorite below 50% on 0, 0 and 22 respectively. At v30272 none fell below 50% without the shift or with a recomputed mixture. At zero transfer 20 of 48 still flipped with frozen shifts. This isolates an amplification mechanism, not the initial cause of logit growth. An inference ablation cannot remove the history of shared gradients. Compare a bounded training proposal with a consistent likelihood and entropy against a no-exploration control from the same pre-transition source before choosing a replacement.

Fresh training wins were 4,274/13,796 at updates 29968–30095 and 973/3,440 at 30288–30319. Exclude practice, seed replay and discarded tails from the two interrupted segments. Mean macro behavior KL jumped from 0.002603 to 0.252333 while combat KL fell from 0.007486 to 0.003987. These are exploratory windows, not paired evaluation. The diagnostic overflow fix does not address the sampling shift. The failed JSON field remains unconfirmed. Pinned v30144 and v30208 for diagnosis.

## Remaining evaluation

Direct entry bypasses normal route eligibility. Fixtures do not cover every randomized outcome, multiplayer variant or minigame. A change in preference or entropy alone cannot establish a win-rate gain. Before drawing strategic conclusions, use fresh seeds, unseen item combinations, matched continuations and a matched training budget. Compare boss survival and terminal wins grouped by seed, and monitor throughput and memory. Preserve rollback and the current checkpoint lineage for any future activation.
