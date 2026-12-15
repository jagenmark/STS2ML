# ARCH-14 · Public full-game and practice context

## Decision

Separate the two objectives with a trainable two-row table in the public trunk. Keep the existing routing by combat versus macro. A full-game combat uses the same mode as a full-game map choice. A practice fight uses the other mode even when its deck came from a human or its encounter continues into the second boss. This is a conditioning change. Its effect on wins is unknown.

The pinned AlphaDefect reference supplies the [episode mode convention](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/features.py#L166-L179), [per-trajectory collection](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/actor.py#L848) and [post-transformer placement](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L368-L408). Schema 14 uses its existing normalized CLS as the global context. Zero initialization preserves the previous outputs and consumes no extra initialization randomness.

## Data path

- The collector reads active practice at observation time, including nonterminal bootstrap cuts. A reserved lane that starts a fresh game after a missing or rejected ticket uses 1. Active practice uses 0. Standalone historical menus default to a full game. The evaluator selects full-game mode explicitly.
- The dense collator and packed encoder attach one int64 mode per observation. The S14D numeric frame uses bit 0 for macro and bit 1 for mode. The packet CRC covers both. Successor checks reject mode changes inside a trajectory. Decoded cuts follow the decisions in the flat batch. Both compiled and reference slice paths index the mode by the same observation indices used for public data.
- After final normalization, the selected row of actor.trunk.mode_emb.weight is added to CLS once. This feeds candidate queries, the policy tail, both value heads and combat continuation, including target recomputation and PPO. Reference tokens and KV stay unchanged. Only the learner concatenates private features.
- Native panel ABI 5 appends an unpanelled FP32 table and accepts the mode in shape field 10, counting from zero. The overlap module supplies the same field on each call. The desktop broker appends a CRC-protected mode trailer to unforced public menus. The pinned gfx1201 program adds one 256-element row to each CLS using a single block of add_read after KV and before gather. At most 62 of 64 command slots are used. Forced choices retain their sampling draw. Large menus use the same mode in the existing native path.
- The launcher and EMA reader select the DLL from the checkpoint manifest. Pre-switch EMA weights still use the legacy ABI. No simulator, action, reward, credit, PPO, sampling, practice allocation or learning-rate rule changed.

## Deployment and recovery

See [Active Main Run](../AGENTS.md#active-main-run) for current artifact paths, restart instructions and rollback set. The switch adds shape.mode_emb=true and binds the separate DLL digest. Older manifests are unchanged. Keep both sets of binaries. The opt4 packer needs its own build because its source key includes schema14_tensor.py. Never rebuild a loaded binary.

For an offline rehearsal, use the CPU environment, one thread and an isolated destination. The source must be a complete ARCH-13 phase 2 vN.pt. Run schema14_mode_migrate.py with the source path and a new destination outside the active run. It validates contract and stream hashes, inserts independent zero tables for raw, pending behavior and EMA, remaps Adam IDs by registered name and leaves the new table without moments until the first step. It restores through Pipeline on CPU and checks the full serialized state exactly. The migration never publishes files or touches the watcher.

At the approved boundary preserve the original checkpoint, protocol.json and latest.json with their digests before replacing any member. A mismatch or incomplete publication requires review. Follow the [recovery watch](schema14_interfaces.md#recovery-watch) for routine restarts. Never repeat the conversion on resume. Any separately approved rollback must restore the three matching files together with compatible code and artifacts.

## Evidence and limits

The release gate required zero-initialized parity, independent gradients, a complete offline restore and a single healthy supervisor after activation. Stop on mismatches, ownership conflicts or resource guards. Only short one-core CPU checks on saved or synthetic data were used during training.

The v12352 rehearsal retained all 24 streams, 496,238,592 decisions, 242,304 optimizer steps and 85 existing Adam entries. Eight archived combat menus in both modes and eight full-game reward menus gave 24 cases for each of raw, pending behavior and EMA. Native contexts, logits, greedy and sampled indices and sampled log probabilities were identical before and after conversion. Raw and EMA values and continuation were also identical using fixed private fixture inputs. Nonzero tests separated policy, value and continuation gradients, tested packed and reference GAE with cuts and checked restored active practice in the compiled worker loop.

Use test_schema14_mode.py with S14_TEST_CPU_BUNDLE, S14_MODE_SOURCE and S14_MODE_COPY set to the matching packer, original checkpoint and converted checkpoint. For legacy tests set S14_TEST_DLL to the original vector DLL. Set S14_TEST_GFX to the verified desktop bundle for test_schema14_gfx.py. The desktop tests check the installed binaries, actual packet codec and launch arguments on CPU. They do not execute device inference. Evaluate strength separately on the scheduled paired full-game EMA panels.
