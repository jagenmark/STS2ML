# ARCH-15 Silent sequencing

Compare the [handoff](../handoff.md) proposal against the unchanged Schema 14 public encoder at 4a7608f. Use a single CPU worker, synthetic menus and short isolated v0.114 fights only. No live checkpoints, GPU, training or watcher changes. Require unchanged actions, existing IDs, matching initial outputs and successful scripted effect checks. A failed gate blocks adoption. Inconclusive evidence stays offline.

## Interface and scope

Use [schema14_sequencing.encode](../experiments/silent_online/public_ppo/schema14_sequencing.py) on an offline host response and its exact legal action objects. It returns fresh public and menu dictionaries for the existing tensor and packed encoders. Use the module's `vocabulary()` for all ablations. The `groups` keyword accepts any subset of the four groups below. An empty set gives the original reference projection. The module adds no rows, action priors or commands. It does not import the runner or change macro decisions.

| Group | Added fields | Meaning |
| --- | --- | --- |
| energy | `cost_without_free`, `free_charges`, `consumes_free`, `grants_free_skill` | On playable hand cards keep the payable cost and exclude only the matching Free Attack, Skill or Power late hook for the second cost. Count applicable charges and flag whether this play spends a charge. Pounce grants one per resolution. |
| repeat | `grants_skill_replays`, `replay_expires_eot`, `affordable_skill_followups`, `play_count`, `consumes_skill_replay` | Burst shows the number of eligible Skills per resolution and its end-of-turn expiration. Action rows carry the engine's target-specific play count including enchantments and a flag for an active Burst on a Skill. |
| target | `block_removed`, `artifact_removed`, `vulnerable_applied` | For Expose, use the referenced enemy's visible Block and Artifact once. Multiply the card's Vulnerable amount by the play count. These are direct effects before other reactions. |
| cards | `draw_count`, `discard_count`, `shivs_created`, `dex_loss_per_turn` | Per-resolution printed amounts for the 12 cards listed in `_OPERATIONS`. Wraith Form retains Intangible. Draw, discard and Shiv amounts describe requests before limits, modifiers and triggers. |

The [offline C# helper](../experiments/silent_online/public_ppo/patch-v0114/OfflineSequencing.cs) supplies the optional hand `sequence` object. It queries cost and play-count modifiers without executing commands. The helper is included only by the disposable test build. Old observations omit unavailable counterfactuals and repeat counts. X costs retain their own flag. Missing fields are distinct from numeric zero.

Burst follow-ups count distinct other Skills in the current legal menu, each priced individually against energy after Burst. A repeated Burst can spend multiple Free Skill charges. The count excludes future draws and does not simulate other triggers. Omit the estimate for ambiguous prices, X or star follow-ups, Void Form and recognized play caps. Check engine outcomes on new combinations before extending this estimate. No hidden pile order or private critic fields enter the projection.

## CPU checks

The [projection tests](../experiments/silent_online/public_ppo/test_schema14_sequencing.py) use synthetic public states and seeded weights. From the repository root with CPU Torch, NumPy and pytest installed, run the following in a shell with one CPU thread.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p=experiments/silent_online/public_ppo
PYTHONPATH="$p" python -m pytest -q "$p/test_schema14_sequencing.py" "$p/test_schema14_sequence_engine.py" -rs
```

For the optional FP32 test, set `S14_SEQUENCE_NATIVE` to an absolute path to the standalone non-mode panel actor (tested on Linux ABI 4). For the [paired engine tests](../experiments/silent_online/public_ppo/test_schema14_sequence_engine.py), provide a .NET 9 SDK on PATH and three absolute directories.

- `S14_SEQUENCE_SRC` contains the private patched headless source folders `Sts2Headless` and `GodotStubs`, before adding the helper. Tested RunSimulator.cs SHA-256 was `db6c8c2146e046b72d53ff7a42a0bd1eda5fb67089ad63313bac0eeba13e736e`. The two insertion points must be unique.
- `S14_SEQUENCE_LIB` contains the v0.114 game DLL and dependencies. The fixture verifies the game hash before building.
- `S14_SEQUENCE_LOC` contains the pinned English localization JSON files.

These inputs are local. Pytest copies them into temporary storage. The same deterministic opening, optional stacked power setup and commands run with and without the preview. Require identical combat responses after removing only the added preview. No engine binaries or private traces are committed.

## Results and next decision

All 25,794 baseline IDs stayed fixed. Appending 32 presence and number terms adds 8,192 weights at width 256. On the synthetic case, zero extension preserved CPU policy logits and both HL-Gauss expectations within 2e-6 absolute error. All 32 added rows received finite nonzero gradients. Packed inputs matched dense inputs. The Linux FP32 panel test uses 1e-5 absolute tolerance.

- Pounce made Burst cost zero while its price without Free Skill remained one. The predicted four affordable follow-ups matched the four Skills in the next hand. Replayed Expose applied four Vulnerable.
- With two Free Skill charges, active Burst, 12 Block and two Artifact, intrinsic-zero Expose spent both charges. It removed all Block and Artifact and applied four Vulnerable.
- On end turn the temporary local discount and Burst expired while both Free Skill charges remained. The underlying Burst price returned from zero to one.

The independent review identified follow-up overcounts for Void Form and unavailable targets. Regression tests also cover target index aliases and play caps. A separate approval is needed before any learning comparison. First verify checkpoint and optimizer migration including EMA, behavior and streams, production packing, BF16, overlap and desktop parity, plus throughput. Then compare equal budgets on held-out matched starts grouped by source game. Measure survival, HP, potions and sequencing separately from draft transfer.
