# Research backlog

See the [roadmap](roadmap.md) for priorities. These questions carry no run approval. The [earlier backlog](archive/ideas-2026-12-26.md) preserves detailed protocols and deferred ideas.

## S15 learning efficiency

### Do long games receive enough supervision?

The [Schema 13 coverage study](archive/schema13/schema13-aux-coverage.md) found missing terminal labels. Measure current coverage by act, outcome, game length and rollout boundary before assuming the same failure. Check whether wins and long games are disproportionately missing.

If coverage is uneven, consider delayed supervision for eventual victory from the public actor context. Track labelled rows per hour, calibration, gradient scale, memory and fresh wins. Keep delayed observations out of PPO updates. Compare remaining-floor prediction separately.

### Does strategic credit end too early?

Count uninterrupted strategic decisions before a cut. [REG-03](archive/schema13/credit_trial.md) found variance ratios of 2.54 and 2.94 when increasing macro lambda to 0.99. Use this only as an offline reference.

Reopen if decisions without direct labels show systematic errors. Compare a shorter extension or variance-controlled blend on independent games with combat fixed. The earlier screen required a negative upper paired 95% bound on the change in mean squared error, a variance ratio at most 1.25 and no increase in Act 1 multi-choice error on two panels with opposite lag directions.

### Which choices get too few updates?

Separate rewards, shops, upgrades, routing, events, potions, removals and transformations. Count forced choices separately. Compare the frequency of meaningful choices with entropy, clipping, policy drift, advantage variance and critic calibration.

Consider strategic reweighting only if one category persistently learns poorly. Check gradient magnitude and direction first. A change that improves an isolated choice must also preserve combat and transfer to whole games.

### Is optimizer state responsible for a regression?

The [Adam comparison](evidence/adam01.json) and [trunk trials](evidence/trunk_ablation.json) concern a distilled starting point. Neither critic detachment nor the combined split-actor treatment preserved the initial raw result. The combined trial cannot separate the effects of shuffling and actor separation.

Reopen only for a reproducible regression under the current initialization. Match realized policy drift when comparing momentum settings. Hold epoch count fixed, then test it separately if needed. Preserve the [learner's starting policy probabilities](../experiments/silent_online/public_ppo/schema15/packed_learner.py) in any optimization.

### Is a new representation justified?

First identify repeated errors where two options with different consequences look the same to the policy. Check the [event audit](archive/schema14/event-audit.md), [card sequencing review](archive/schema14/card-sequencing-audit.md) and [migration audit](archive/schema14/schema14-migration-audit.md). Verify what survived in the current projection.

Possible probes include public afterstate changes, deck capability after an acquisition or removal, and an action-conditioned return estimate. Measure incremental prediction quality and collection cost separately. Revisit a new architecture only if the existing inputs cannot resolve the ambiguity.

## Transfer to complete games

- **Boss preparation.** The [paired boss study](evidence/phase3/boss-switch.md) stopped after 80 games. If late losses persist, compare interventions from identical openings before boss one. Charge each intervention for earlier deaths and displaced wins.
- **Potions.** An empty belt can reflect a weak deck or a necessary save. Use the [potion protocol](evidence/phase3/boss-potions.md) when comparable runs repeatedly reach boss two without resources. Confirm the player actually had a legal alternative.
- **Drafting.** Compare picks per offer on natural runs. [Reconstructed human decks](human-decks.md) can test combat skill but cannot establish whether the player would draft those decks. Check missing items, upgrades and patch identity before drawing conclusions.
- **Practice.** Monitor rejection rates and linked boss coverage. Reopen allocation questions when practice gains fail to transfer to fresh games. Use the [practice rules](human-practice.md) to distinguish retries and first attempts.
- **Search.** Use matched continuations when ordinary outcomes cannot distinguish plausible alternatives. Revisit [PIMC scaling](archive/pimc/pimc-scaling.md) only after host parity and restoration are verified. Include failed searches and all simulation time.

## How to turn an idea into a decision

1. Find the closest [registered result](experiments/README.md). Explain which limitation or new observation justifies more work.
2. Define a falsifiable prediction, a matched control, one primary metric and a stopping rule. Estimate storage and compute. Separate exploratory screens from confirmation.
3. For an approved trial, record the protocol and evidence in the register. Compare the same action selection and weight type on paired seeds. Include uncertainty and the cost of data collection.
4. Keep a question here only if a concrete uncertainty remains. Link to the result and state what would reopen it.
