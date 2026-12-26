# ARCH-15 Silent sequencing

Compare the [handoff](card-sequencing-audit.md) proposal against the unchanged Schema 14 public encoder at 4a7608f. The initial pilot used a single CPU worker and short isolated v0.114 fights. The initial follow-up used a private checkpoint copy and one exclusive GPU parity window. Neither pilot activated the fields in training. Require unchanged actions, existing IDs, matching initial outputs and successful scripted effect checks. A failed gate blocks adoption. Inconclusive evidence stays offline.

## Coordinated transition with AUX-02

The user approved a single coordinated transition on 19 December. The AUX-02 owner controls the pause, rollback copy, publication and verified restart. See [Active Main Run](../../windows-workstation.md#run-settings) for live status. The [combined migration](schema14-aux234.md#joint-deployment-and-rollback) installs both changes at the same boundary. Ordinary resumes never perform a conversion.

- `SEQUENCE_MANIFEST` in [schema14_main.py](../../../experiments/silent_online/public_ppo/schema14_main.py) binds the existing mode architecture to 25,826 vocabulary entries and the new host package. Preserve the hashed launch plan and the effective post-polish settings separately. Both native and desktop collection bind the sequenced lane. The [paired evaluator](../../../experiments/silent_online/public_ppo/schema14_eval.py) selects the host and projection from each checkpoint, including historical backfills. The [hybrid evaluator](../../../experiments/silent_online/public_ppo/schema14_hybrid.py) requires a matching manifest in the paired baseline and archived model. Its protocol also records sequencing source hashes for the new manifest.
- [schema14_sequence_bundle.py](../../../experiments/silent_online/public_ppo/schema14_sequence_bundle.py) builds a separate preview host and synchronized save helper from the verified combat-v2 and perf06-map-sync1 inputs. The Windows build takes a new directory ending in `perf06-sequence-v1`. Copy the complete verified package under `artifacts/` on the target machine. Verify with `schema14_save_bundle.verify` before launch. The package digest also covers localization and the adapter input record. A different digest requires a fresh review. Preserve both original bundles for rollback.
- Preserve the original checkpoint bytes, publication JSON and matching source revision before publishing. On a private copy, apply `schema14_sequence_migrate.change(state)`, save to a fresh file, then `reload(path, state)` with the converted state. The converter returns the pre-AUX pipeline. The joint migration must add AUX state and validate the final checkpoint before publication. Verify all 24 streams, the first publication and new metrics including `sequencing=true` and the matching save bundle. Keep old EMA journals separate. Reverting requires the matching original checkpoint, metadata and source together.
- Staged test on Helmer using a private v29120 copy and the new package. CPU reload retained 86 Adam entries. Frozen CPU outputs matched on 116 legal actions. Both restores verified 7,060 choices across 24 streams and 88 boundary play counts. Sampled and greedy EMA receipts matched for one seed before and after extension with 1,980 calls to the new projection and none on the historical route. The test did not publish an evaluation or train. A joint transition cannot isolate the effect of this representation on learning.

## Interface and scope

Use [schema14_sequencing.encode](../../../experiments/silent_online/public_ppo/schema14_sequencing.py) on an offline host response and its exact legal action objects. It returns fresh public and menu dictionaries for the existing tensor and packed encoders. Use the module's `vocabulary()` for all ablations. The `groups` keyword accepts any subset of the four groups below. An empty set gives the original reference projection. The module adds no rows, action priors or commands. It does not import the runner or change macro decisions.

| Group | Added fields | Meaning |
| --- | --- | --- |
| energy | `cost_without_free`, `free_charges`, `consumes_free`, `grants_free_skill` | On playable hand cards keep the payable cost and exclude only the matching Free Attack, Skill or Power late hook for the second cost. Count applicable charges and flag whether this play spends a charge. Pounce grants one per resolution. |
| repeat | `grants_skill_replays`, `replay_expires_eot`, `affordable_skill_followups`, `play_count`, `consumes_skill_replay` | Burst shows the number of eligible Skills per resolution and its end-of-turn expiration. Action rows carry the engine's target-specific play count including enchantments and a flag for an active Burst on a Skill. |
| target | `block_removed`, `artifact_removed`, `vulnerable_applied` | For Expose, use the referenced enemy's visible Block and Artifact once. Multiply the card's Vulnerable amount by the play count. These are direct effects before other reactions. |
| cards | `draw_count`, `discard_count`, `shivs_created`, `dex_loss_per_turn` | Per-resolution printed amounts for the 12 cards listed in `_OPERATIONS`. Wraith Form retains Intangible. Draw, discard and Shiv amounts describe requests before limits, modifiers and triggers. |

The [C# helper](../../../experiments/silent_online/public_ppo/patch-v0114/OfflineSequencing.cs) supplies the optional hand `sequence` object. It queries cost and play-count modifiers without executing commands. Only the sequence bundle and isolated tests include this helper. Old observations omit unavailable counterfactuals and repeat counts. X costs retain their own flag. Missing fields are distinct from numeric zero.

Burst follow-ups count distinct other Skills in the current legal menu, each priced individually against energy after Burst. A repeated Burst can spend multiple Free Skill charges. The count excludes future draws and does not simulate other triggers. Omit the estimate for ambiguous prices, X or star follow-ups, Void Form and recognized play caps. Check engine outcomes on new combinations before extending this estimate. No hidden pile order or private critic fields enter the projection.

## CPU checks

The [projection tests](../../../experiments/silent_online/public_ppo/test_schema14_sequencing.py) use synthetic public states and seeded weights. From the repository root with CPU Torch, NumPy and pytest installed, run the following in a shell with one CPU thread.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p=experiments/silent_online/public_ppo
PYTHONPATH="$p" python -m pytest -q "$p/test_schema14_sequencing.py" "$p/test_schema14_sequence_engine.py" -rs
```

For the optional FP32 test, set `S14_SEQUENCE_NATIVE` to an absolute path to the standalone non-mode panel actor (tested on Linux ABI 4). For the [paired engine tests](../../../experiments/silent_online/public_ppo/test_schema14_sequence_engine.py), provide a .NET 9 SDK on PATH and three absolute directories.

- `S14_SEQUENCE_SRC` contains the private patched headless source folders `Sts2Headless` and `GodotStubs`, before adding the helper. Tested RunSimulator.cs SHA-256 was `db6c8c2146e046b72d53ff7a42a0bd1eda5fb67089ad63313bac0eeba13e736e`. The two insertion points must be unique.
- `S14_SEQUENCE_LIB` contains the v0.114 game DLL and dependencies. The fixture verifies the game hash before building.
- `S14_SEQUENCE_LOC` contains the pinned English localization JSON files.

These inputs are local. Pytest copies them into temporary storage. The same deterministic opening, optional stacked power setup and commands run with and without the preview. Require identical combat responses after removing only the added preview. No engine binaries or private traces are committed.

## Results and next decision

All 25,794 baseline IDs stayed fixed. Appending 32 presence and number terms adds 8,192 weights at width 256. On the synthetic case, zero extension preserved CPU policy logits and both HL-Gauss expectations within 2e-6 absolute error. All 32 added rows received finite nonzero gradients. Packed inputs matched dense inputs. The Linux FP32 panel test uses 1e-5 absolute tolerance.

- Pounce made Burst cost zero while its price without Free Skill remained one. The predicted four affordable follow-ups matched the four Skills in the next hand. Replayed Expose applied four Vulnerable.
- With two Free Skill charges, active Burst, 12 Block and two Artifact, intrinsic-zero Expose spent both charges. It removed all Block and Artifact and applied four Vulnerable.
- On end turn the temporary local discount and Burst expired while both Free Skill charges remained. The underlying Burst price returned from zero to one.

The independent review identified follow-up overcounts for Void Form and unavailable targets. Regression tests also cover target index aliases and play caps. The next checks use a private copy of post-polish ARCH-14. Require exact old/new forward outputs on the same backend, intact queues and streams, and evidence that nonzero rows affect the actors. Stop on any mismatch or resource conflict. Timing on a busy host is descriptive only.

## Private checkpoint rehearsal

Use a trusted offline copy named `vN.pt` outside the main tree. On the pinned Windows setup, with the PPO directory on the Python path and a single CPU thread, run these modules with the CPU virtual environment.

```text
schema14_sequence_migrate.py v29120.pt candidate.pt
schema14_sequence_replay.py candidate.pt
schema14_sequence_check.py v29120.pt nine.json
```

Generate `nine.json` in a fresh private directory by setting `S14_SEQUENCE_PANEL` to an unused path and running the engine test above. The panel includes the initial fight, Pounce, Burst, Expose, a stacked opening, end of turn and Shiv creation. For the [private host regression](../../../experiments/silent_online/public_ppo/test_schema14_sequence_host.py), set `S14_SEQUENCE_CANDIDATE` to the absolute path of the converted copy. Run that pytest file alone in a fresh CPU process. Use a new, empty pytest scratch directory outside the repository. The test hashes the combat-v2 C# inputs and libraries, builds a disposable host with the preview call and generates the synchronized save adapter for that host. It checks the original bundle and the private build fingerprints on each launch. Only the test process selects the new helper.

The Windows tests require both verified mode DLLs, the compiled projection, CPU packer, overlap and desktop bundles. Replay also requires the production save adapter and combat-v2 runtime. No game files, checkpoint or panel are committed.

- [Migration](../../../experiments/silent_online/public_ppo/schema14_sequence_migrate.py) verifies the source identity and vocabulary, preserves the effective plan, and zero-extends the feature table in raw, EMA, lagged behavior and both Adam moments. It reloads the CPU pipeline and compares the full checkpoint before creating a new file. The converter only writes outside the active run.
- [Replay](../../../experiments/silent_online/public_ppo/schema14_sequence_replay.py) uses one host with fresh lane objects, replaying each snapshot again after conversion. The first restore verifies the original menu and bindings before computing the extended menu. Subsequent checkpoints drop the transition marker. [SequenceLane](../../../experiments/silent_online/public_ppo/schema14_sequence_lane.py) separates derived hand previews from the command transcript. The paired engine test checks the legacy snapshot and enriched menu on all nine decisions. A regression test also strips nested hand previews from combat selection prompts, a replay hazard found in independent review. Use `--deployed` for the pinned sequencing host. Omit it only for a controlled comparison with the original adapter.
- [Parity](../../../experiments/silent_online/public_ppo/schema14_sequence_check.py) checks all 32 IDs, Python vs compiled inputs, FP32 and BF16 actors, overlapped scoring, framed rollout transport and packed raw and EMA forward passes. Both decision modes use the same nine public positions with empty private inputs. The temporary nonzero probe copies existing embedding rows without training. GPU mode additionally exercises the desktop trunk and BF16 learner forward path. It requires a coordinated, drained main run, a matching ARCH-15 STOP digest passed as `--gpu-stop-sha256`, and the exclusive CPU lock. The pause owner must check for conflicting jobs, verify publication, resume with the original settings and verify three updates. Never start GPU mode alongside a learner.

### Findings on 19 December 2026

The v29120 copy retained 678,912 optimizer steps and all 86 Adam entries. All 24 streams round-tripped, including 23 active episodes and three in active practice. Replay verified 7,060 choices. The old host supplied enough data to change 18 menus. Its missing previews remain unknown.

Default dense FP32 summation shifted raw and EMA logits by up to 4.77e-6 on the first diagnostic sample. Inserting zero terms among sorted features changed the reduction order. The extended factory now restores the original order and padding width before adding the new sum in the dense reference. The packed paths already preserved the results. On the final 18 menus with 116 legal actions, all CPU deltas were zero.

On Helmer the pinned combat-v2 and separately compiled preview host both restored all 24 lanes twice. The second restore checked the newly written menu digests. Both verified the same 7,060 historical choices on each pass. The preview host supplied 88 action play counts at the restored boundaries. The test ran against the private v29120 copy. It did not issue new policy decisions or write any practice data.

The exclusive GPU check used frozen v29120 after a clean main publication at v29216. The exit check initially saw the retiring trainer and its launcher. The test waited for their actual exit and rechecked the same owner marker, published contract, checkpoint ZIP integrity, process list and locks. Desktop logits and packed GPU raw and EMA logits, values and continuations matched exactly before and after extension. Desktop vs FP32 native differed by at most 4.77e-7, including the nonzero sensitivity probe. The GPU process ran for 7.6 seconds without sampling or optimization.

The owner resumed the original run from v29216 and verified a single watcher, a single supervisor and updates through v29219 with unchanged settings and zero rejected practice starts. A subsequent AUX234 pause belonged to that separate task.

The private source SHA-256 was `24c309fa23d1461230ce881f2d92f75f5ecbf64a8297f00ccbba52a3c716c8ae`. Two independent conversions produced SHA-256 `eafc685ca31db913ccbd32cbc0b340087805f9299a90ab6a8343a23f7d49d565`. The rehearsal used temporary local files on Helmer. Do not rely on retention of the v29120 source or converted copy for a restart.

### Initial performance pilot

| Offline measurement | Original | With sequencing |
| --- | ---: | ---: |
| Median BF16 projection, packing and scoring per menu | 370.1 µs | 440.3 µs |
| Framed bytes across 18 combat menus | 39,364 | 47,020 |
| Two restores of all 24 streams | 23.266 s | 37.341 s |

The BF16 microbenchmark alternated order over 64 measured sweeps per side after two warm-ups. The replay timing used one low-priority thread during other work, pinned host first, one run per host. It excludes compilation and host launch. Both sides used the extended encoder. The timings cover different work and cannot be added or used to estimate live decisions per second.

### Matched CPU follow-up on Helmer

The initial timings above came from a small panel and one ordered pair of restores. To test whether they generalize, run one idle-priority CPU thread alongside main. Keep the v29120 behavior weights frozen and use the native BF16 actor. Stop for divergence, a reservation or memory pressure. No GPU work, optimization, sampling or writes to live state.

Use the 20 active full-game prefixes from the private checkpoint, excluding the three active practice streams and one inactive stream. Start the pinned and preview hosts once, warm both on the first prefix, then alternate which host runs first for each lane. Reverse that order on the second pass. For each of 7,024 choices per pass, verify the state and ordered menu digest, project with the compiled encoder and macro memory, apply the optional sequencing fields, score with singleton bypass and execute the recorded choice. Check the final digest. Logits matched byte for byte. Of 14,048 decisions per side, 11,018 had combat play menus and 12,224 required scoring.

| Serial test | Original | With sequencing | Elapsed change |
| --- | ---: | ---: | ---: |
| Score and advance, pass 1 | 16.8744 s | 17.6704 s | +4.72% |
| Score and advance, pass 2 | 14.0256 s | 14.2994 s | +1.95% |
| Score and advance, combined | 30.9000 s | 31.9698 s | +3.46% |
| Advance only, separate single pass | 7.0224 s | 7.1077 s | +1.21% |

The combined difference was 76 µs per decision. Summed process CPU time rose from 26.59 to 27.83 s. Paired resampling of the 20 lanes with both passes kept together gave a descriptive 95% interval of +1.38% to +5.71% for elapsed time. The separate pass without scoring included the extra frame integrity check used in restore. Its interval spanned −2.02% to +4.29% (5,000 draws each, seed 15). These intervals capture variation across lanes only. Scheduling, cold starts and the mix of games may change the result. The serial loop excludes worker overlap, rollout transport and the learner.

| Mean per decision across both scored passes | Original | With sequencing |
| --- | ---: | ---: |
| Public state and action projection | 258.38 µs | 266.40 µs |
| Attach previews and enrich rows, including timer overhead | 0.26 µs | 20.52 µs |
| Pack or validate forced action | 155.73 µs | 158.74 µs |
| Native scoring and logit fingerprint | 614.19 µs | 628.89 µs |
| Advance simulator and process reply | 1,169.13 µs | 1,199.38 µs |
| Decode within previous row | 38.24 µs | 39.86 µs |
| Incoming simulator bytes | 5,079 | 5,275 |

The simulator replies grew by 3.9%. The earlier 19% measured a different channel, the packed rollout frames on a combat-only fixture. In a separate repeat on nine combat states in both modes (128 alternating pairs after two warm-ups), median native inference was 331.86 vs 331.58 µs. Median total projection, packing and inference was 461.84 vs 484.36 µs. The paired median difference was 29.15 µs with quartiles −13.47 and +72.90 µs.

A separate private instrumented build toggled previews inside one simulator for two unscored passes. Across 14,048 decisions, 38,126 cost queries including allocation averaged 2.88 µs **per decision** in aggregate. The 45,228 play-count queries including target lists added 3.62 µs per decision. Splitting previews from historical state in Python took 17.15 µs per decision. Writing the reply averaged 314.48 vs 333.16 µs including serialization and pipe waits. This run was sensitive to order (elapsed change −10% vs +27% by first host setting). Use the direct timers to locate work. Do not sum timings from different runs.

### Replay and adoption

[Environment restore](../../../experiments/silent_online/public_ppo/schema14_env.py) reconstructs an interrupted episode from its seed and chosen indices. It checks each regenerated menu before stepping. [Practice restore](../../../experiments/silent_online/public_ppo/schema14_practice.py) starts at a verified fight opening and replays its saved choices. [Workers](../../../experiments/silent_online/public_ppo/schema14_workers.py) do this before entering the collection loop when resuming a segment. Practice can also use a cached map save or a verified prefix to open a fight. Seed replay in the training mix is separate and lets the current policy make new choices on a reused seed. Saving a checkpoint alone does not replay the history. No new policy scores or optimizer steps are required for those historical actions. A second restore in this test checks compatibility after writing the new menu digest.

Repeat the original double restore of all 24 streams in A–B–B–A order using one persistent simulator per variant and fresh collectors. A is the pinned host and B adds previews. Each trial verified 7,060 choices twice. Both used the extended encoder. Elapsed times were 41.166, 30.015, 19.129 and 18.293 s. The first pair favored B and the second favored A. Summed host and Python process CPU times across the two trials per variant were 35.72 s for A and 37.05 s for B (+3.72%). The earlier 60% elapsed increase did not reproduce. Neither comparison estimates live restart latency across parallel groups.

### Python hand handling and parallel actors on Helmer

Keep all 16 fields. [SequenceLane](../../../experiments/silent_online/public_ppo/schema14_sequence_lane.py) now splits the hand after the environment has taken ownership of the public reply. Hand cards do not enter the shared row cache. Reuse the original hand for scoring, copy only cards with previews for the command transcript, and remove previews from nested prompts before hashing. The [projector](../../../experiments/silent_online/public_ppo/schema14_sequencing.py) now sums visible relevant powers once per hand and indexes enemies only when an Expose action needs them. Preserve these ownership rules if the wire format changes.

Use a frozen v29120 CPU comparison to check for regressions before considering integration. Compare the original model at 4a7608f, the initial 16 fields at 2e1f485 and the optimized branch. Require identical action transcripts and native logits across all three. Require identical framed rollout bytes between the two 16-field variants. Stop for divergence or resource pressure. Run at idle priority with no learner or GPU in the test. The first two measurements and the recorded response tests ran alongside normal training.

- **Real simulators, serial.** Repeat the two 20-prefix passes above against the pinned and private preview hosts. Capture their wire replies and row table at each prefix start on the first pass. Across 14,048 decisions per variant the baseline took 32.0653 s and the optimized version took 32.6217 s (+1.74%, lane resampling interval −0.48% to +3.79%). The first pass includes writing the recordings. All frozen logits matched.
- **Hand processing.** On the same 7,024 public states, time only separating the top-level hand and making it available for scoring. Alternate order over six repeats, exclude the common public projection and require equal transcript and scoring views. Mean time fell from 13.57 to 2.42 µs per decision. Nested prompts have a separate regression test.
- **Parallel actors.** Use eight persistent CPU worker processes with three streams each, compiled projection and group cache, shared native BF16 panels, singleton bypass and the production [interleaved queue](../../../experiments/silent_online/public_ppo/schema14_workers.py). Feed recorded responses into the wire decoder. Restore the row dictionary and advance to each starting offset outside the timer. Verify every recorded choice and boundary, score the legal menu, follow the recorded action and include cut observations and shard encoding. Use empty private inputs and a minimal stream header. This isolates actor costs. Running another 24 live hosts alongside main would compete for its CPU and memory. This test excludes simulator execution, pipe waiting, practice starts, the learner and transfers to it.
- **Panel.** Take the first 192 decisions from each of 18 full-game prefixes long enough, then the next 192 from the first six with at least 384 choices. This gives 4,608 distinct decisions including 3,562 combat menus. Reuse these exact windows for each variant. Keep timing data separate from training and discard the private recordings after checking the results.

[Measured passes](../../evidence/arch15-helmer.json) exclude 24 warm-up steps per stream. Each variant ran six full passes, once per permutation of the three variants, for 27,648 decisions per variant. The median time of the slowest group was 2.036 s for baseline, 2.305 s for initial and 2.076 s for optimized. Other work on Helmer caused large swings within the same variant. Framed bytes per pass rose from 26,510,376 to 27,176,688 (+2.51%). Both 16-field variants produced identical frames and all three gave identical logits.

To control for changing load, use four simultaneous pairs of groups. Each pair takes the same three streams. Swap the variants between workers, then repeat across both halves of the panel twice. Each comparison covers 18,432 decisions per side. Sum process cycles using QueryProcessCycleTime and sum group elapsed times separately. An initial warm-up caught different stream IDs in the shard headers. The paired test uses the same logical lane IDs on both sides and reruns the full comparison.

| Optimized relative to | Process cycles | Sum of group elapsed times |
| --- | ---: | ---: |
| Baseline | +1.74% | −0.24% |
| Initial 16 fields | −1.59% | −0.40% |

Cycles favored the optimized implementation over the initial version in all eight matched waves. The elapsed differences changed sign across waves. Neither measure predicts live decisions per second. A separate optimized preview host restored all 24 original streams twice and verified the same 7,060 choices per pass, including the three active practice episodes. It supplied 88 action play counts at the restored boundaries.

### Parallel test with 24 simulators

During the user-approved shared pause at v29392, the AUX-02 owner handled the stop and restart. ARCH-15 ran for about 42 seconds on CPU, then verified that all test processes and the CPU lock were gone before handing back the slot. The original checkpoint resumed unchanged. The watcher reported healthy and updates v29393–v29395 completed in full native BF16 mode with eight groups and overlap enabled.

Use the same panel and frozen actors as above. Start 24 isolated combat-v2 simulators in a private build. A switch in the test helper toggles the preview before each seeded reset, so all three variants use the same host binaries and processes. The baseline uses the original fields with previews disabled. Each of eight workers advances three independent games using the native overlap queue. Run a 24-step warm-up per stream and variant, then all six orderings of the three variants. Exclude host launch, reset, initial prefix positioning, and worker setup. Measure from the synchronized start of collection to the end of local shard encoding. Use the slowest group in each pass. This includes real host commands, simulation, pipe traffic, projection, BF16 inference and packing. The recorded choices keep later states identical. The panel omits practice starts and the learner.

| Variant | Median of six passes | Mean over passes 2–6 | Framed bytes per pass |
| --- | ---: | ---: | ---: |
| Baseline | 706.54 ms | 706.54 ms | 26,510,376 |
| Initial 16 fields | 695.43 ms | 713.28 ms | 27,176,688 |
| Optimized 16 fields | 720.86 ms | 719.71 ms | 27,176,688 |

All [18 measured passes](../../evidence/arch15-helmer.json) completed, each with 4,608 decisions. The first full baseline pass took 1.670 s despite the short warm-up. It remains in the median and the evidence. The second column of times omits the entire first block to show sensitivity to that unusually slow start. The optimized median was 2.03% above baseline and 3.66% above the initial pilot. The corresponding differences between means over the final five blocks were +1.86% and +0.90%. Both comparisons changed sign between passes. Scores matched exactly across variants, and both 16-field variants produced identical frames.

The pilot ended without activation. Hand processing costs less in isolation. These timings do not establish an overall speedup from the optimization or a change in training throughput. For a future learning comparison, use held-out starts grouped by source game. Report survival, HP, potions and sequencing separately from draft transfer.
