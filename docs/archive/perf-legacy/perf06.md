# PERF-06 · Schema 14 collection with practice

## Live at v4592

Phase 2, 14 warm intervals without drains, 2,812.5 to 3,651.1 unique decisions/s (+29.8%). Including the v4608 process recycle across 16 intervals, 3,152.1/s. Learner 12.378 s, total 13.462 s per generation. 0 rejected starts.

[Live evidence](../../evidence/perf06-live.json) uses the same phase, no saves and 688,128 decisions per window. Start-to-start intervals exclude process warmup for both warm windows. The separate 16-interval calculation uses 786,432 decisions divided by the elapsed learner_start difference from input v4593 to input v4609 in the next segment. The v4607 interval took 47.037 seconds across the v4608 checkpoint and 256-generation worker recycle. The next-generation policy lag and 24 updates per generation did not change. Different states, sequence lengths, load and selector coverage prevent a causal attribution to individual switches. The first short block has more frequent checkpoint overhead than a regular 64-generation block. No claim about full-game performance.

Run py -3.14 -B scripts/perf06_workers.py --window SEGMENT START END with the following inputs. The end row supplies the last timestamp.

| Segment | Start | End |
| --- | ---: | ---: |
| 78d9dbad76874acabe7e7960ce078594 | 4529 | 4543 |
| cdc0479fd3ca4322899bc288d3c226e6 | 4593 | 4607 |

The user approved combined activation at the next 16-update drain. The previous supervisor saved v4592 and stopped. The new supervised launch resumed the same checkpoint with [active settings](../../windows-workstation.md#run-settings). Keep both local bundles. Startup validates their hashes before dispatch. The packer and singleton optimization apply to collection only. Single choices retain their sampling draw and a full inference fallback outside validated bounds. Save-backed practice uses an ephemeral per-worker cache and retains prefixes on tickets. A cold queue can require prefix replay. An opening mismatch on the shortcut stopped the first post-v4608 segment after 18 unpublished updates. The supervisor resumed the immutable v4608 checkpoint. On a mismatched menu signature or opening type, discard the cached result and request the exact same ticket via the original seed and full prefix once. Run the entire opening, ordered menu, boss history and private binding validation again. The sampler cannot act on a mismatched state. An ordinary unverified new opening gets rejected. A required active restore remains strict. Changed ticket identity, engine errors and invalid proofs still fail closed. No extra queue draw or training label comes from the failed shortcut. The original source of the divergent state remains unknown. Enabled flags alone do not measure hit rates.

The two policy, two value and combat continuation MLPs run only the first 512-wide linear projection in BF16 on GPU. GELU and the final scalar linear layer remain FP32. This avoids changing stored keys, native weights, optimizer state and downstream loss precision. Run schema14_precision.py only with exclusive maintenance ownership and the SHA of the owned STOP. The v4592 probe used one unpublished 49,152-decision collection (6,144 practice rows). The trunk used the existing BF16 mode in both arms. Maximum absolute differences were 0.029980 logits, 0.0059923 probability, 0.0015333 value and 0.0018397 continuation. No nonfinite valid output was observed.

| Hidden projection | Update seconds | Loss | Peak gradient norm |
| --- | ---: | ---: | ---: |
| FP32 first | 12.7314 | 0.04935384 | 0.3284525 |
| BF16 | 10.1591 | 0.04935333 | 0.3283852 |
| BF16 | 10.0968 | 0.04935333 | 0.3283852 |
| FP32 last | 10.2825 | 0.04936066 | 0.3280317 |

Each update started from a separate copy. Warmup can inflate the first timing. The last control and the first control also differed slightly in loss. No claim of exact reproducibility, end-to-end gain from any individual switch or playing strength follows.

## Earlier private tests

**Initial decision, 14 December 2026.** Ship the [opening corrections](../schema14/schema14-migration-audit.md#practice-correctness) independently. The six warm replay comparisons saved 396 ms in total after capture costs. The CPU packer saved 10.4% on a separate frozen actor workload. Neither has a measured training gain. Keep both private. [Receipts](../../evidence/perf06.json) · [Active settings](../../windows-workstation.md#run-settings)

## First combat decisions

Commit `bb9873f` adds the worker option `STS2_S14_OPENINGS=first-choice-v1`. Commit `6a8e15a` selects it for the next supervised launch and explicitly clears `STS2_S14_SAVE`. The process used for the measurements below predates activation. A rule change affects which fights reach practice and fresh calibration. Its effect on strength is unknown.

- **Boss proof.** [Practice](../../../experiments/silent_online/public_ppo/schema14_practice.py) stores observed boss floors and first-boss payment on new boss tickets. Recheck the ordered opening digest, enemies, HP, group, prior acts and first-win evidence. Restore the verified history before taking another action. A legacy selector ticket with the verified group `[3, "Boss", 2, …]` recorded the fresh first victory, so it can recover that fact without claiming an observed floor. An older ticket without that evidence gains no credit. The terminal check still needs two distinct Act 3 boss entries. Fresh rewards and terminal validation are unchanged.
- **First choice.** At the transition into combat accept ordinary play or an in-combat `card_select` with a matching nested combat board. Retain the actual first menu, before any include/omit steps. Exclude out-of-combat and partial prompts. A later `combat_play` stays in the same fight. Only completed fresh outcomes update the existing worker-local selector.
- **Recovery.** Old active games, queues and history load with the new rule. Once a stream records `openings`, use the matching rule on every resume. No cache is required. A missing Shiv in a newly drawn full prefix follows the narrow rejection rule from `b0ea65b`. A cache error, active restore, or other simulator error remains fatal.

## Decision before timing

Starting at `ff1c790`, identify the slower side of overlapped collection with practice. Count completed unique decisions per wall second including drains. Measure learner time separately. Time elsewhere does not identify GPU idle time.

Read OS counters for about two minutes per window and use short, single-threaded BelowNormal CPU blocks on saved data. No GPU, pause or live changes. Require exact outputs and repeated paired gains before an integrated trial. Stop at conflicts or mismatches. Keep the control on inconclusive results. Two separate single-host checks were subsequently authorized for at most 60 seconds each.

## Training throughput

Each window spans 1,572,864 decisions from learner start to learner start, including one drain and checkpoint. Both used the uncertainty and HP selector before the opening change. Policy, combat mix and background load differ. Some probes overlapped training. These data cannot isolate a horizon effect.

| Versions, inclusive | Rows/update | Seconds | Unique/s | Seconds/update | Learner s | Actual practice rows |
|---|---:|---:|---:|---:|---:|---:|
| 4232–4295 | 24,576 | 587.62 | 2,677 | 9.18 | 6.04 | 196,608 |
| 4516–4547 | 49,152 | 577.64 | 2,723 | 18.05 | 12.39 | 185,724 |

At 49,152 rows, 3,500/s requires 14.04 s, a saving of 4.01 s/update. Perfect overlap at the observed mean learner cost caps throughput around 3,967/s. A target of 4,500/s requires 10.92 s for the entire update. No change in precision.

**Full checkpoint period.** Extending the same phase 2 window through v4579 covers one drain in 64 updates. This includes the first 32 observations. The rate was 2,765/s on 3,145,728 decisions over 1,137.66 s. Mean update time was 17.78 s, including 12.43 s of learner time. Reaching 3,500/s would require saving 3.73 s per update. Of 393,216 reserved decisions, 372,376 were practice (11.84% of all rows). All 20,840 remaining rows reconcile to 71 fresh episodes. Of those, 62 began in the final quarter of their horizon. No openings were rejected.

**Practice exposure.** The first 32 phase 2 intervals in the table used 11.81% of rows for practice. In 30 of 32 updates some reserved decisions were fresh. Joining zero-based episode offsets and lengths, including games crossing the window edges, explains all 10,884 rows with 37 fresh games on lanes 0–2. Zero openings were rejected. Of the 37 games, 34 began in the final quarter of their originating horizon. Siblings can finish before the reserved lane after repeated 12-round advances. An empty queue then admits a full fresh game. The time pattern supports checking that mechanism. The journal lacks queue occupancy at each draw.

**Worker balance.** Two 132-second OS captures sampled Python and its three child hosts per group every 200 ms. The latest host read belonged to a practice group in all 14 complete overlap intervals at v4201–4214 and all 14 at v4229–4242. Mean margins to the last fresh-only group were 1.50 and 1.49 s. Read times approximate worker completion. In the later capture, group 0 used 6.01 Python CPU seconds and 2.24/0.52/0.48 host CPU seconds per interval. Group 4 used 6.23 and 0.57/0.55/0.54. The first host includes ordinary steps and restores. Do not sum overlapping durations. Nonblocking stack sampling was unavailable. The opt-in profiler below measures the phases directly.

## Private map cache

[Map capture](../../../experiments/silent_online/public_ppo/schema14_save.py) runs after the policy selects a Monster, Elite, Boss or Unknown node and before the dispatch. The pinned combat-v2 host provides a continue save. An [isolated adapter](../../../experiments/silent_online/public_ppo/schema14_save_bundle.py) uses the existing clone code for short restore, all four raw unknown-room odds, ordered relic statuses and private melted counters. The ordinary executable alone does not provide this composite operation. Raw negative odds must survive. No new simulator binary replaces a live one.

Only a direct eligible opening stores the save. A worker retains up to 24 exact ticket references with a 512 KiB limit per save string. The original complete prefix stays on every ticket. Saves never enter training shards, model inputs or checkpoints. Missing, unsupported or oversized captures, indirect entries, eviction and cold restarts use full prefixes. Identity or parity contradictions halt the candidate. A save is consumed once. Cache changes preserve the existing 12-round order, ticket selection and RNG stream.

| Complete prefix length | Full start ms | Capture ms | Short start ms | Net ms saved |
|---:|---:|---:|---:|---:|
| 2 | 2.78 | 1.28 | 11.13 | −9.63 |
| 33 | 7.95 | 1.56 | 3.20 | 3.19 |
| 80, elite | 42.24 | 1.68 | 4.29 | 36.27 |
| 104 | 32.93 | 5.25 | 4.00 | 23.68 |
| 226 | 84.50 | 2.06 | 5.49 | 76.95 |
| 362, boss | 284.71 | 12.57 | 6.71 | 265.42 |
| **Sum** | **455.11** | **24.41** | **34.82** | **395.88** |

The confirmation excluded JIT warmup. Each full and short start timed the request and checked Python opening in both orders. Capture includes validation and was measured once per case. The totals assume one use per capture. The simulator used 1,196 million cycles for full starts versus 85 million for capture plus 130 million for short starts. The longest case accounts for two thirds of wall savings. Unused saves cost time, short histories can lose time and overlap can already hide some full replay. The 87% applies only to these six selected cases.

- v4352 pilot with fixed order and cold startup matched 37 states per path over four openings, including an unknown room. Retain that run for coverage only.
- v4416 confirmation matched 85 states per path for six fresh or active openings with full history. Three matched their cuts after 22, 21 and 12 choices. Compare full replay, original map action after capture and short replay. Check the entire public state, ordered commands, history, private IDs, snapshot, rewards, draw order, run/player/monster/encounter RNG state, room odds and relic bags. These [private witnesses](../../../experiments/silent_online/public_ppo/Perf06Audit.cs) apply to the observed states. They cannot establish all hidden effects or global randomness.
- Two older map-only fixtures separately matched 4 × 9 observations each. Gambling Chip led to the correct first `card_select` and the archived selection. The second Act 3 boss had two boss entries and four melted relic statuses. Those fixtures used missing private slots and map-only history. Their timings are excluded. Neither reached a terminal. Direct boss victory and death, loss of prior proof, cut inside a prompt and all seven melted counter types have synthetic coverage. No real nonzero melted turn counter was exercised in this confirmation.
- The second isolated host exited normally in 8.00 s. Combined peak estimate 226.4 MiB, log under 0.46 MiB. Both private PIDs were gone after the tests. On 670 older archived maps, 669 retained the complete save text and relic metadata. One lacked a required private counter and fell back. Median validation 0.161 ms, request encoding 0.048 ms, insertion 0.007 ms. The 24-slot rolling peak was 1.98 MiB of text per worker. This proxy excludes ticket references, temporary allocations and process overhead.

## Private actor candidates

The baseline already compiles public projection and writes packed rows. [The candidate](../../../experiments/silent_online/public_ppo/schema14_cpu.pyx) preindexes feature keys, preserves the existing row cache, accelerates history layout and compiles the action projector. Unknown or unusual terms delegate to the reference. The optional [single-choice path](../../../experiments/silent_online/public_ppo/schema14_cpu.py) validates tensors and bounded weights, consumes the same sampling draw and returns the same action and log probability. It omits network execution for a single legal training action. This loses the raw singleton score and could mask an internal network fault. Keep it separate from evaluation.

Three archived 1,024-decision lanes (0/8/16) used frozen behavior v5, FP32 and the same pinned native DLL. Repeated in opposite order within 32-row blocks, 192 pairs per comparison. Each row includes packed features, native inference, sampling and compacting. It excludes original public/menu projection, host work, transfer and learning.

| Pair | Reference wall | Candidate wall | Wall saved | Cycles saved | Faster wall blocks |
|---|---:|---:|---:|---:|---:|
| Packer | 5.992 s | 5.367 s | 10.43% | 10.97% | 177/192 |
| Packer with singleton bypass | 5.944 s | 4.774 s | 19.67% | 19.28% | 189/192 |

The ranges over the six paired passes were 7.82–12.89% and 17.33–21.08% in wall time. These repeated inputs are not independent game samples. Both runs retained the same batch bytes, actions, log probabilities, sampling state and three encoded shard hashes. All 14,804 logits matched for the packer. The second test matched the 14,404 remaining logits and skipped 400 forced choices. The two rows were collected during different main segments. A separate lane 4 pilot straddled a change to clear import-time garbage before both arms and ranged from −1.54% to +14.87%. It is excluded from the fixed comparisons.

On 586 older menus the public projection averaged 724k cycles and the action projection 87k without the simulator pile cache. The integrated worker test used synthetic replies and real native inference, interleaving, selector state and shared-memory transport. The initial lane 0 shard proxy cost 277M/99M cycles to encode/decode. It lacks a real practice checkpoint. A separate native probe attributed about 66% of cycles to the four trunk linear operations and 5% to the policy head. Combining those linears across three synthetic inputs with measured lengths saved 2.19% and 1.97% in reversed trials. This excludes scheduling costs. Do not change lane order for that result.

## Verification and next decision

First measure the cost of unused saves and time actually waiting in the corrected control. Then compare the private cache at the same weights, checkpoint, RNG, horizon, selection history and dispatch order. Record 14 warm collections and include a checkpoint in sustained timings. Reverse order for close results. Require equal decisions, accepted tickets, practice counts, menus, trainer shards and checkpoints. Stop on any unexplained difference or resource conflict. Check the crossover on short prefixes before filtering. Test the packer separately. Leave queue order, precision and practice share alone.

<details>
<summary>Local reproduction and controls</summary>

Use the project root and a coordinated single-CPU window. Journal summaries require Python and psutil. Other commands use the CPU venv, local v0.114 assets, Cython on Python 3.14, Rtools45, private archives and the pinned actor dependencies. The guards require fresh main receipts. None of these commands starts a game.

```powershell
py -3.14 -B scripts/perf06_workers.py --window 173127e41dd44f5483bdd1cd52c62b0c 4232 4296
py -3.14 -B scripts/perf06_workers.py --window 78d9dbad76874acabe7e7960ce078594 4516 4548
py -3.14 -B scripts/perf06_workers.py --window 78d9dbad76874acabe7e7960ce078594 4516 4580
$python = ".venv/cpu/Scripts/python.exe"

$private = (New-Item -ItemType Directory -Path "artifacts/perf06-local-$([guid]::NewGuid().ToString('N'))").FullName
& $python -B scripts/perf06_build.py $private
& $python -B scripts/perf06_compare.py $private 0
& $python -B scripts/perf06_compare.py $private 0 --reverse
& $python -B scripts/perf06_helper.py $private
& $python -B scripts/perf06_save_cost.py $private
& $python -B scripts/perf06_restore.py $private artifacts/perf06-map1/cases-4416.z --sha256 cbaa3481338b3485f5ccd462b302a34b33de66f5e637f9b2ffac40f2ef3204de --list-confirmation
```

- [Journal tools](../../../scripts/archive/perf_legacy/perf06_workers.py) can also summarize `counters.jsonl` and `select.jsonl` with `--summarize` in the local `artifacts/perf06-s14-20261214102324` folder. Replay [actor blocks](../../../scripts/archive/perf_legacy/perf06_compare.py) for 8 and 16 as for 0. Repeat all with `--single` for the separate bypass. [perf06_bench.py](../../../scripts/archive/perf_legacy/perf06_bench.py) reads hashed archive inputs and produces only aggregate diagnostics.
- The [case extractor](../../../scripts/archive/perf_legacy/perf06_save_cases.py) requires a retained completed checkpoint. The [adapter builder](../../../scripts/archive/perf_legacy/perf06_helper.py) verifies the combat-v2 identity. [Map costs](../../../scripts/archive/perf_legacy/perf06_save_cost.py) use the local Schema 13 archives. For [host verification](../../../scripts/archive/perf_legacy/perf06_restore.py), only after fresh authorization replace `--list-confirmation` with `--run-approved-confirmation`. This opens one private CPU host in a fresh directory, checks the six latest training receipts and current resources, and uses the [two special fixtures](../../../scripts/archive/perf_legacy/perf06_special.py). The confirmation required over 6.5/9.5/17 GiB free RAM/commit/disk at entry. Yield below 5.5/8.5/17, on interference, before 1 GiB memory or 100 MiB disk, or at the first discrepancy. Allow at most 60 seconds including shutdown. Do not repeat an approved test without new coordination.
- [CPU tests](../../../experiments/silent_online/public_ppo/test_schema14_cpu.py) need `S14_TEST_CPU_BUNDLE` pointing to the private build and `S14_TEST_DLL` to the absolute pinned actor DLL. [Opening tests](../../../experiments/silent_online/public_ppo/test_schema14_save.py) use injected replies. The targeted CPU suite passed 76 tests with the opt-in additional engine fixture skipped. Two [receipt tests](../../../tests/test_perf06_readout.py) cover cross-window games and paired restore accounting.
- The [profiler](../../../experiments/silent_online/public_ppo/schema14_profile.py) reserves `profile` in a fresh `artifacts/perf06-*` directory set by `STS2_S14_PROFILE`. It captures sequences 2–15 once per directory. [Summarize](../../../scripts/archive/perf_legacy/perf06_profile.py) that subfolder only after 126 files are complete. Parent wait overlaps worker times. Pipe time is inside receive. Host CPU is sampled from Windows process counters and can be coarse on short calls. A private worker harness can independently set `STS2_S14_CPU` to its [packer build](../../../scripts/archive/perf_legacy/perf06_build.py), `STS2_S14_SINGLE=1` with that packer, and `STS2_S14_SAVE` to its helper directory. The live launch at v4592 supersedes the earlier private-only restriction. Clearing the private cache switch restores full-prefix transport without altering the opening rule or persisted queues.

</details>
