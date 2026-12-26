# PERF-07 · Schema 14 full speed and desktop inference

2026-12-15 · After v12160 the first desktop retry began with 10.805 GiB available and hit 3.932 GiB during the second collection. Four groups can dispatch concurrently, but all 24 hosts persist. On the next launch Windows desktop workers request trimming after every acknowledged group, including those finishing above 6 GiB. This may incur page faults and cannot reduce committed memory. Verify minimum free RAM during collection and sustained progress with League, Firefox, Discord and Spotify open before claiming a sufficient margin.

### Desktop memory recovery at v6032

Two overlapping desktop retries hit 7.46 and 7.36 GiB free commit before their first update. A subsequent recovery reached v6036 but hit 3.93 GiB physical headroom before publication. Retain four active groups, eight resident workers and all 24 lanes. In desktop mode the next collection starts only after the learner and cache release finish. Freeze the same pre-update behavior policy for the next collection. Halve forward and target slices to 128 while retaining the effective batch and optimizer schedule. The CPU fixture compared three serial updates with the overlapping schedule including the complete checkpoint. GPU accumulation can round differently. Measure actual end-to-end speed including collection and learning.

The first live serial block published v6048 with 16 completed updates and 1,300 decisions/s across 15 intervals excluding startup and save. Sampled minima were 5.42 GiB physical and 10.69 GiB commit free. Other applications released memory during the block, so this does not establish a sustained gaming margin.

The watcher backs off for five minutes after repeated recognized memory trips and waits for four good samples again. It still checks STOP, locks, competing processes and the disk floor. Unknown errors and non-memory retries do not enter this loop.

See [active mode](../../windows-workstation.md#run-settings) for the GPU desktop recovery from v5952.

## Native resumption

At v5728 the user requested full speed again. Finish the desktop checkpoint before starting the native watcher. Keep the GPU learner and the shared practice bank. Use the [active run settings](../../windows-workstation.md#run-settings) for launch and recovery.

The first launch declined a process conflict. After it cleared, six consecutive updates from v5728 used eight native groups without rejected practice starts. The four intervals ending at metric rows v5730 through v5733 averaged 4,393 decisions/s, excluding startup and checkpoint overhead.

## Desktop memory recovery

At 18:12:11 CET on 14 December the revised watch launched GPU desktop from v5664 after its stability window. Segment 63cc19bb7c684ab1a7af5ca4cd22253c published v5680 with 16 low-memory updates, 256-row target and gradient passes, 24 Adam steps each and zero rejected practice starts. The 15 intervals between learner completions reached 2,098 decisions/s excluding startup and the final save. The minimum across free and min_headroom_gib was 4.66 GiB physical and 8.14 GiB commit free. This confirms one publication, not long-term stability or a matched estimate of memory savings.

At the user's request, the desktop restart gate now allows 1.5 GiB less free physical and commit memory than the former 12/22 GiB gate. The original gate prevented an attempt even after all trainer processes exited. Keep the four-sample stability window, operating guards and retry limits. This is a startup policy change, not measured memory savings. See [recovery watch](../schema14/schema14_interfaces.md#recovery-watch).

The first shared-bank desktop run to publish v5664 later tripped at 6.39 GiB physical and 7.45 GiB commit free after update 5679. The next attempt tripped after 5669 at 5.99 and 7.34 GiB. Those uncommitted tails are excluded. Trimming Windows working sets alone cannot return commit allocations.

Desktop now splits gradient computation into 256 rows instead of 512 and target evaluation into 256 instead of 1,024. The actor snapshot, PPO batch, optimizer steps and episode credit rules are preserved. Different floating point grouping can change gradients. Drop idle ROCm and supported pinned host caches after the update returns. Record desktop_released_bytes, optional desktop_host_released_bytes and desktop_trim_seconds. Released allocator bytes do not equal freed system commit. Use min_headroom_gib to assess pressure, and wall time across publication to assess speed. Desktop saves every 16 generations instead of 64 to limit lost progress. More cache allocation and drains may cost throughput.

Verify a clean save and advancing rows under the same desktop workload. Check the [active settings](../../windows-workstation.md#run-settings) before recovery. If pressure persists, investigate peak simultaneous generation buffers and simulator residency before further tuning. Do not turn off safeguards.

First concurrent GPU desktop trial at v5648 on 14 December. The 10 completed updates in segment 018d2a30b9ab4756b41c2c12af55411f yielded 2,066 decisions/s over nine intervals excluding startup. The RAM guard stopped the run at 3.9945 GiB free with 10.63 GiB commit free. None of those updates were published. On desktop Windows workers now request working-set trimming for themselves and their three owned hosts after shard acknowledgement below 6 GiB free. This can cause page faults and does not free committed memory. The watch supports -WaitForMemory on supervised resume, using the existing recovery thresholds. See [current settings](../../windows-workstation.md#run-settings).

## Decision and budget

Continue the [PERF-06 phase 2 run](perf06.md#live-at-v4592). The reference measured 3,651 unique training decisions per second warm. Aim for over 4,500/s over a complete checkpoint interval, with a separate figure for warm training. Use differences of learner start timestamps across consecutive published inputs and measure elapsed time across saves and process recycling. Count each decision once. Discard superseded rows. Do not mix evaluations, maintenance, simultaneous tests or profiling with clean warm measurements. This is a systems test. Playing strength is outside its scope.

Use the existing host, DLL, optimizer, 24 lane streams, selector order and [guards](../../windows-workstation.md#run-settings). Use short single-threaded CPU checks on frozen data when headroom allows. The sole GPU belongs to main. Any private GPU test requires an owned graceful drain with no competing evaluation, no publication and prompt supervised recovery. Bound the initial GPU screen to a few minutes. Stop on parity, state, resource or ownership failure. Compare a frozen public actor with matched native outputs, legal menus, sampled actions and RNG. Require finite FP32 scores within the native test tolerance and identical choices before promotion. Measure desktop CPU and memory separately. Keep full speed on the verified native path if GPU timing or parity is inconclusive.

## Recovery at v4736

The inherited v4688 segment hit the physical memory guard after v4728. A second attempt published v4736 and stopped after v4751 when a sibling lane failed to play a Shiv during the overlap of a practice restore. This was an ordinary action dispatch. Only the v4736 checkpoint was committed. Both failed tails remain in the journal and are superseded on resume. Between attempts the isolated learner reached 6.046 seconds in a separate microbatch screen. A speed from that screen excludes collection. Its printed gradients differed slightly across slice sizes.

The game assigns generated cards an ID through a pile callback. A missing ID prevents construction of the play action. The trace establishes the missing entry, without establishing why the callback or entry was absent. Only a complete, identity-checked matching error reply on a fresh play of the selected Shiv allows one clean simulator replacement per episode. Replay the entire seeded prefix through the normal snapshot verifier and check the ordered menu, state, selected binding and tracked commands before making the same play. The sampler has already drawn the action. Active practice, initial checkpoint restores, further failures and mismatches still abort. The separate rule for a newly drawn optional prefix is unchanged.

A local CPU test restored v4736 lane 9 at step 393. At step 422 it injected the exact error reply in place of a real Shiv play. The replacement and uninterrupted controls matched 600 decisions, all receipts, full private stream checkpoints and the 3,905,332-byte encoded shard (SHA-256 92d670dd9cd24c955fba2a478feb25d9919c32d237fc88cdb09d4d4d9b0b8311). Across 601 menus including the bootstrap cut, cached projection and all encoded input bytes matched the reference, as did 3,122 non-singleton logits against checked native forward. This tests the recovery procedure. It does not reproduce the original missing ID.

## Learner and transport

Workers publish numeric, CRC-checked lane frames. The learner uploads contiguous arrays once per generation to reusable device buffers and releases large CPU arrays after transfer. A compiled index builder prepares packed microbatches. The critic shares each private episode encoding within a target pass or a single Adam step. Training accumulates gradients back into that encoder before clipping and stepping. Private records never reach the public actor. Preserve the plan field for checkpoint compatibility and read effective slice sizes from new metrics. See [active settings](../../windows-workstation.md#run-settings). The compiled writer, public projection and slice builder have separate source-derived filenames. Build them in an exclusive window with the CPU interpreter and schema14_wire_build.py. Never replace a loaded extension.

## Measured CPU and learner overlap

The [published receipts](../../evidence/perf07-live.json) cover the opt2 segment resumed from v4736. After profiling, inputs v4752 through v4798 took 552.432 seconds for 2,310,144 decisions. This gives 4,181.77/s warm with 8.460 seconds per learner update. A 64-interval window from input v4752 to v4816 includes one checkpoint at v4800. It took 760.702 seconds for 3,145,728 decisions, or 4,135.30/s. No practice starts were rejected in either window. The [reader](../../../scripts/archive/perf_legacy/perf07_receipts.py) requires a published right endpoint, removes superseded tails and checks the schedule and guards. Run `py -3.14 -B scripts/perf07_receipts.py 4752 4816` from the root with the local training journal.

The separate 14-collection profile measured 11.893 seconds of parent time. Selecting the last group to send in each collection gave 11.827 seconds of worker time. The native call occupied 4.755 seconds, matrix encoding 1.220, public projection 0.915, action projection 0.111, sampling 0.174 and ordinary receive 2.553 including 1.534 waiting on the pipe. Garbage collections took 0.449 seconds across the other timers. Parent decoding took 0.326 seconds and overlapped ongoing work. Three practice groups finished last in ten collections. Both kinds of group can limit throughput.

## Memory recovery at v4864

The v4864 recycle completed. The following segment stopped after nine unpublished updates at 7.482 GiB free Windows commit, 4.511 GiB available RAM and 23.743 GiB disk. A bounded CPU test was concurrent and may have contributed. Its process was retired. The safety handler left the run stopped. The operational owner verified the publication, stage, all 24 streams, finite behavior, raw and EMA weights and exact shared panel bytes. Preflight found 16.62 GiB available, 29.46 GiB free commit, no other learner or reservation and no STOP. Keep discretionary tests out of small margins on this machine.

The next supervised launch pinned opt3. CPU actors read the dimensions from the checked public contract and borrow the CRC-checked FP32 panel. They no longer load Torch or allocate a template model. Checkpoint menu validation still checks references, feature expansion and history. The CPU packer uses a bounded FIFO with constant-time eviction, one key tuple per ordinary record and direct immutable byte buffers. The reader validates IDs, counts, references, ranges and history ordering before the compiled slice. The single-threaded DLL and the existing simulator identities are unchanged. Main used synchronous scoring from v4864 until the v5088 trial.

On the staged sources 249 CPU tests passed and 12 opt-in tests skipped. A synthetic host with ongoing practice, a choice prompt, forced decisions and three consecutive cuts returned identical shards and stream checkpoints across ordinary and overlapped scoring. There is no claim of bitwise identity between distinct GPU microbatch shapes.

## Published opt3 measurement

The v4992 publication covers the clean v4896–4960 interval. It includes a drain and checkpoint at v4928. The 3,145,728 decisions took 719.843 seconds, or **4,370.02/s**. Warm intervals on either side reached 4,435.19/s and 4,406.51/s. Collection averaged 11.109 seconds while the learner averaged 8.371 seconds. There were 374,906 practice rows, 12,937 selector draws and no rejections. Minimum recorded free physical memory, commit and disk were 7.075, 8.551 and 23.147 GiB. One learner cache release occurred. This window preceded the paired evaluator. The [receipts](../../evidence/perf07-live.json) include both timestamps in each journal digest and count only the left-hand updates.

The [frozen comparison](../../../scripts/archive/perf_legacy/perf07_compare.py) used the same private v4864 checkpoint, behavior v4863 and archived pre5 observations from lanes 0, 4 and 17. Each arm ran with its own matching source and compiled bundle. All encoded tensor bytes, 14,629 non-forced logits, sampled indices, log probabilities, final PCG64 states and encoded shards agreed across 3,072 decisions, including 413 singletons. Input fixtures and weights are local. For reproduction, retain byte-exact sources for opt2 (commit afa98ee) and opt3 (commit e907b56), including line endings, next to the corresponding artifacts. Pass the checkpoint and bundle and use `--source` to select the matching Python directory. Only run this CPU comparison if its live headroom checks pass.

The two restarts from v4864 also agreed on the first 267 completed fresh games before new learner weights entered collection. The printed PPO loss and gradient norms were slightly different even on the first update. Later outcomes diverged. That comparison mixes separately executed GPU updates and cannot establish reproducible learning trajectories. Frozen actor parity is a separate check.

## Private comparison rules

Use the same 24 saved streams with one public behavior for each arm. Hash all numeric rollout arrays and complete private stream receipts, including sampler state, selector decisions and terminal reports. Require equality at every cut. Exclude cold starts and the cost of hashing and report memory and CPU time separately from wall time. Compare a synchronous control, collection with the compiled public row cache, overlap with the original FP32 DLL and desktop scheduling. Prefer the simpler path when timings are within 2%. A speedup must be checked on the supervised full-speed run over another complete checkpoint interval.

For GPU inference, validate the public trunk on encoded fixtures before timing. Require native tolerances for candidate features, logits and probabilities, matching argmax and sampled actions, and matching RNG. Require bit-identical behavior logits and log probabilities before connecting the worker streams. Large requests use the same local FP32 actor. Invalid requests abort. Screen a single shared learner device with the ordinary phase 2 update as competing work. Report the two timings independently. A throughput extrapolation from the device kernels alone cannot establish a full-speed gain. Prefer native desktop inference when device work does not reduce host CPU per decision at usable throughput. Leave all private weights unpublished and return the supervised run to full speed.

## Matched worker trial

The [private receipts](../../evidence/perf07-trial.json) cover a single authorized stop at v5088, after the paired evaluator exited. The interval from the saved boundary to the supervised relaunch was about 4 minutes 46 seconds. No private learner published weights. The test reloaded a local copy of v4864 with public behavior v4863 for each arm. All 24 simulators, including practice, started from the same boundary. Each worker retained its original three streams. The three cuts contained 128, 512 and 1,024 decisions per lane. All completed cuts matched the synchronous control on every numeric array and the complete stream digest. This covers 39,936 matched decisions per complete arm and 15,360 for the shorter desktop GPU arm.

The first cut paid process startup. The second measured collection alone. On the third, each timed arm also trained an independent copy of the same model on the same separate 49,152-row batch from the control streams. It ran one phase 2 update on the same device, beginning with collection. It could finish before or after collection. The cold standalone update took 14.422 seconds. It included first-use work and used real rows. Its timing cannot be compared directly with the earlier warmed isolated screen.

| Third cut, 24,576 decisions | Collection/s | Update seconds | Worker and host CPU seconds | Private MiB at end |
| --- | ---: | ---: | ---: | ---: |
| Synchronous control with learner | 3,882 | 9.139 | 61.61 | 6,319 |
| Compiled row cache and deferred GC | 3,834 | 9.279 | 61.22 | 6,849 |
| Same cache and native overlap | 4,075 | 9.203 | 65.03 | 6,854 |
| Desktop native | 2,191 | 9.008 | 57.16 | 6,673 |
| Full GPU trunk | 2,288 | 10.303 | 36.28 | 6,923 |

These are single observations. The cache-only result was within 2% of the control. The combined native overlap path gained 4.96% in the third cut and 2.58% in the second, at higher CPU cost. Private memory is a snapshot of the entire process tree. Worker CPU seconds exclude the parent. The learner, collection and end-to-end live rates have different denominators. Do not extrapolate the table to live throughput.

## Device parity and throughput

The gfx1201 program follows the checked actor's FP32 operation order, including separate rounding of history products. The device reads public features and frozen trunk weights. The existing native DLL evaluates the final policy on each menu. Workers still sample, bind the command and own simulator and private state. Each worker has a single CRC-checked shared slot with a publication sequence and a monotonically increasing request number. Forced choices bypass the queue. Workers route menus above the tile limit to the checked local actor. A malformed packet, failed kernel or invalid output aborts the collection.

On the RX 9070 XT, all 768 menus matched the native candidate matrix, logits and sampled log probability bit for bit. There were 3,580 logits, 753 menus with history and 77 macro menus. Maximum probability difference was zero. Argmax, sampled choices and final PCG64 state agreed. This is coverage at one checkpoint. A changed binary, target or precision requires another comparison.

The isolated device service handled 741, 2,085, 4,081, 7,620 and 12,318 non-forced menus/s at fixed batch sizes 1, 3, 6, 12 and 24. This includes assembly, copies, kernels and synchronization. It excludes CPU policy heads, the simulator and training. In the loaded full-speed test the queue handled 21,082 menus in 3,126 batches, or 6.74 menus per batch. Device service occupied 9.342 of 10.741 collection seconds. The learner also slowed relative to the synchronous control. Keep full speed on native inference. The test provides no evidence for over 5,000/s sustained from moving inference to this GPU.

## Desktop collection

The supervised [mode procedure](../schema14/schema14_interfaces.md#recovery-watch) keeps the eight original groups. Up to four receive a publication at a time. The first dispatch also gates host creation. After warmup all 24 hosts persist to keep their simulator and restoration state. The desktop workers request idle CPU priority and the child .NET hosts conserve memory. Completion order cannot choose a ticket in another group. The learner still receives a full, lane-ordered rollout and the same effective Adam batches. Mode is operational and does not migrate a checkpoint.

The joint 220-second guard expired during the last desktop GPU startup. Some waiting workers reported an abandoned mapping during cleanup. The parent now signals cancellation before releasing a publication. The remaining two cuts ran under a separate 48-second limit within the same pause, against the saved controls. The 12,288-decision warm cut used 36.516 CPU seconds at 1,674/s with native inference and 28.969 CPU seconds at 1,485/s with GPU inference. That is **20.67% less total CPU time per decision at 11.25% lower throughput**. Average CPU use during collection fell from about 4.97 to 3.50 busy cores. The CPU arm retained learner allocations and the GPU arm ran in a new process. Their respective 6,167 and 3,878 MiB snapshots cannot establish a memory saving. There was no simultaneous learner in this matched desktop cut. Steady desktop training, UI responsiveness and memory peaks remain unmeasured.

## Native overlap in production

The supervised run resumed from v5088. A single producer in each worker can have one native FP32 score in flight while Python prepares the next sibling response. The Cython thread calls the original DLL without holding the GIL. It retains the public panel, inputs and scratch buffers until completion and joins before unmapping. Only the original lane generator samples. The worker flushes before a practice restore or a cut, keeps the deterministic dispatch sequence and runs cycle collection after the parent acknowledges all three shards. The compiled row cache uses the same templates as the reference reader.

The parent drops the worker reference on shutdown. It releases unused GPU storage between segments and before a large upload if inactive device storage is at least 10 GiB, or at least 6 GiB with physical headroom under 6 GiB or free commit under 11 GiB. Normal guard failures still halt the run. A cache release is a performance and memory management event. It cannot override a resource stop.

The [first published block](../../evidence/perf07-live.json) averaged **4,920.63/s** over 30 warm intervals from input v5089 to v5119. Use the same relative timestamps as the [PERF-06 comparison](perf06.md#live-at-v4592) for the shorter matched windows. The 14 warm intervals before the 256-update worker recycle ran at **4,877.42/s** from v5105 to v5119, up 33.6% from 3,651.08/s. Average wall time fell from 13.462 to 10.077 seconds and learner time from 12.378 to 8.520 seconds. The windows are equal in size and position relative to a recycle. Their decisions, simulator costs and machine load differ.

Extending the same window through input v5121 includes the v5120 checkpoint and replacement of all workers and hosts. Over 16 intervals this gave **4,296.63/s** against the earlier 3,152.13/s. The restart interval alone took 31.456 seconds against 47.037 seconds earlier. The short restart-heavy interval is below the target.

The full 64-interval window v5089–5153 including the same recycle reached **4,809.42/s** on 3,145,728 decisions. Mean collection took 10.051 seconds, including the first collection with the new workers. The learner averaged 8.466 seconds. Six cache releases occurred. Across 374,677 practice rows and 12,768 selection draws there were zero rejections. Minimum recorded free physical memory, commit and disk were 6.197, 9.490 and 23.381 GiB. The next 62 warm intervals v5121–5183 reached **5,050.70/s**, with 9.732 seconds of collection and 8.479 seconds of learner time. The two windows overlap. They are separate views of the same run.

The v5248 publication confirms the next measured checkpoint interval. Inputs v5121–5185 include the ordinary v5184 save. Their 3,145,728 decisions took 630.154 seconds, or **4,992.00/s**. Collection averaged 9.723 seconds and learner time averaged 8.464 seconds. This is just below 5,000/s over the complete interval.

The union of the two 64-interval windows contains **96 distinct intervals** from v5089 to v5185. It covers both saves and one worker recycle. Its 4,718,592 decisions took 971.774 seconds, or **4,855.65/s**. Average collection took 9.928 seconds and learner time took 8.462 seconds. The median start interval was 9.771 seconds and its inclusive 95th percentile was 10.544 seconds. Of the 96 intervals, 92 exceeded the rate target individually. This is one continuous run. Overlapping windows are not independent replicates.

Run `py -3.14 -B scripts/perf07_receipts.py 5089 5185 --terminals` for the combined [journal audit](../../evidence/perf07-live.json). The 31,779 terminal reports reconcile to 12,626 fresh receipts across all 24 lanes and 19,153 practice episodes. The selector made 19,154 draws, with 561,381 practice rows, no rejections and no fresh step limits. A draw can precede its episode end across a cut. Available physical memory, free commit and disk reached recorded minima of 5.576, 9.328 and 23.381 GiB. These are update samples, not continuous minima or a guarantee of overnight headroom. The interval ends before subsequent optional CPU tests.

## Verification scope

The staged CPU suite passed 264 tests and skipped 12 opt-in cases before deployment. After desktop wiring, 45 focused tests passed on the installed sources, including request corruption, bounded packet layout, device lifetime, publication counters during prefetch, cancellation, deployment hashes and the timing reports. A separate worker regression repeated the prompt cut and active practice restoration with the production cache, overlap and CPU bundle. Both shards and restored stream states matched. The watch self-test passed eight recovery decisions and four mode cases. The trainer rejected full-speed GPU inference before taking the CPU lock.

An optional archive run yielded to training at low physical headroom. The three archive-specific tests passed on a narrow rerun with the original offline encoder settings. All 11 report and maintenance-window tests passed after adding journal reconciliation. These focused results overlap the staged suite. Nine opt-in simulator cases were left out of the CPU rerun while training owned the host lock. The private comparison separately exercised the actual 24 hosts and learner. There was no second training pause.

The active supervisor and its watcher loaded the full-speed implementation at v5088. The subsequent desktop switches, per-batch device counters and improved cancellation apply at the next supervised launch. They do not change the running full-speed selection.

To reproduce the focused tests, use the CPU Python 3.11 environment with one BLAS thread, the PPO directory on PYTHONPATH and the three [active paths](../../windows-workstation.md#run-settings) in S14_TEST_DLL, S14_TEST_CPU_BUNDLE and S14_TEST_GFX. The first is a DLL file and the other two are directories. Leave all simulator opt-ins unset. Use a single low-priority CPU core outside a timing window with adequate headroom and yield to main under pressure. From the repository root in PowerShell, with the environment already configured, the following tests require no GPU.

```powershell
$ppo = 'experiments/silent_online/public_ppo'
.venv/cpu/Scripts/python.exe -B -m pytest -q -rs "$ppo/test_schema14_desktop.py" "$ppo/test_schema14_gfx.py" "$ppo/test_schema14_main.py" "$ppo/test_schema14_overlap.py" tests/test_perf07_receipts.py tests/test_perf07_window.py
.venv/cpu/Scripts/python.exe -B -m pytest -q -rs "$ppo/test_schema14_cpu.py::test_worker_and_replay"
pwsh -NoProfile -File scripts/schema14_watch.ps1 -SelfTest
```

## Reproduction and limits

The [joint log reader](../../../scripts/archive/perf_legacy/perf07_joint.py) runs offline with `py -3.14 -B scripts/perf07_joint.py <joint.jsonl> <desktop.jsonl>`. It checks per-cut fingerprints, process sets, training workload and the frozen parity gate. The original logs and checkpoint are private. The [live reader](../../../scripts/archive/perf_legacy/perf07_receipts.py) needs only the local journal and publication pointers. It includes a drain when two adjacent learner start times span a checkpoint.

Only repeat the [GPU trial](../../../scripts/archive/perf_legacy/perf07_gpu.py) in a separately authorized exclusive window. The [window guard](../../../scripts/archive/perf_legacy/perf07_window.py) requires the exact digest of the owner's unchanged temporary STOP, an ended segment, paused watch, published phase 2 boundary, free locks, no competing process and normal resource margins. The caller owns prompt supervised recovery. Use the ROCm Python environment with the matched sources, private v4864 copy, verified program folder and owned STOP digest, in that order. The `--joint` mode ends after the full GPU comparison. Its JSONL output supplies `--desktop-reference <joint.jsonl>` for the separate desktop collection. Both limits must fit the approved budget. Neither command changes STOP or saves a model. A failed gate ends the test.

The optional desktop deployment checks both source-derived filenames and recorded binary hashes in [schema14_gfx_build.py](../../../experiments/silent_online/public_ppo/schema14_gfx_build.py). The local artifacts are excluded from Git. In an exclusive build directory, `packer(folder, build=True)` uses CPython 3.11, Cython under Python 3.14 and Rtools45. `compile_program(folder)` uses the pinned local HIP runtime compiler. Only a verified pair can be used by the supervised entry. Keep the current files intact and never rebuild over a loaded module.
