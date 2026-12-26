# ARCH-13 · Public map, rest and unknown room features

Compare the existing combat-v2 policy with a compatible continuation using
[the macro projection](../../../experiments/silent_online/public_ppo/schema14_macro.py).
The motivating [RL-06 audit](../../alphadefect-comparison.md#rl-06--macro-choices-at-v9152)
found low elite selection even after an HP edit. This does not establish a cause.

## Observation contract

The [map reference](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/Map.cs)
uses twenty route statistics. Compute them backwards on the public DAG.
Include the destination and stop before the boss. Report row distance,
log2(path count + 1), maxima for monsters, elites, unknowns, shops and
fires, minima for monsters, elites and fires, most elites preceded by a fire
since the previous elite, most elites when every elite has that coverage,
maximum fires conditional on 0, 1, 2 or 3+ elites, nearest fire and shop,
and minimum elites and fights before the next fire or boss. Missing distances
and impossible constraints use -1. Preserve existing exact joint prefixes.
Each reachable node also gets membership bits for up to seven sorted roots.
At other macro menus append summaries of the visible child branches.
These are printed edges, not a prediction of changes to the map or extra
travel permissions. No route tokens enter combat.

Reconstruct the public question-mark history from map selections. Reuse
[room_distribution](../../../experiments/silent_online/public_ppo/public_odds.py)
for Monster, Treasure, Shop and residual Event probabilities with shop blocking,
Juzu Bracelet, Golden Compass and Lantern Key. Omit uncertain estimates when
the history is unavailable or Dowsing progress is ambiguous. These are public
estimates for normal Silent A10, not the host RNG, hidden outcomes, first-run
tutorial or arbitrary modifiers.

The [campfire reference](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/Events.cs)
separates nominal and actual healing, side effects, upcoming healing and
marginal benefit after that healing. Account for Regal Pillow, Blood Vial,
Fake Blood Vial and active Pantograph. Preserve Dream Catcher, Tiny Mailbox
and Stone Humidifier rests. Suppress HEAL only in the policy menu when actual
healing is zero, no side benefit is visible and SMITH is legal. The simulator
still sees original action identities and indices. SMITH receives the fraction
of upgradeable cards. A zero marginal benefit alone never suppresses HEAL.

## Compatibility and checks

The extended contract appends 74 embedding rows. The
[offline converter](../../../experiments/silent_online/public_ppo/schema14_macro_migrate.py)
accepts a source checkpoint and a new destination outside the active run.
It zero-extends the raw, EMA and lagged embeddings and both Adam moments.
It checks each original stream hash, preserves the environment replay and
marks the legacy menu for one verified restore. Checkpoints then use the new
menu digest. New route records can change attention immediately, even with
zero new embedding rows. Old checkpoints retain the original projection.
Evaluation separates journal signatures by contract and carries public map
memory into counterfactual valuation.

Run [the CPU fixtures](../../../experiments/silent_online/public_ppo/test_schema14_macro.py)
with the existing Schema 14 CPU suite. On 340 archived map menus the new fields
covered 508/508 choices including Ancient and boss endpoints, and 99/99
question marks received estimates with empty history. These isolated states
test term coverage only. Use replay to test cross-room history.

On 2026-12-15 a private v9776 conversion loaded all 24 streams and 25,794
terms on CPU. One combat-v2 host with the map save adapter restored the 24
original streams, saved each again and reproduced each new checkpoint exactly.
Four separate greedy EMA games on the first four S14_EVAL seeds with opt3
produced 1,840 decisions, 159 non-map menus with routes, 34 room estimates
and 24 campfire menus. Five menus lost the redundant HEAL action. Four
campfire replay restores matched records, bindings and native FP32 logits
exactly. These games check integration only. The targeted CPU suite passed
62 tests with five optional host fixtures skipped. The scheduled v9728
evaluation predates this projection.

Keep the learning rate, entropy, practice ratio, reward and critic unchanged.
The approved migration at v9824 preserved 371,982,336 decisions. The original
checkpoint and both pointers were copied and SHA-256 verified before staging.
The supervisor, engine pool and watcher had exited under the owned STOP.
The new checkpoint was validated on CPU and installed with matching protocol
and latest pointers before the supervised full-speed restart. On recovery use
the [active contract](../../windows-workstation.md#run-settings). The first 32 updates ended at v9856 with 373,555,200 decisions, all 24
streams and zero remaining legacy menu markers. Each of the 37 new presence
embeddings had nonzero weights. Across the 31 intervals between update
completions the rate was 4,238 decisions/s, excluding startup and publication.
Minimum free RAM and commit were 7.32 and 11.48 GiB. There were 15 rejected
practice starts. The preceding 96 updates had 34. No causal inference is
possible from these short windows.

Compare actual HEAL opportunities, mixed elite forks and
act clears in later paired EMA panels. A shift in the chosen routes alone
does not establish stronger play.
