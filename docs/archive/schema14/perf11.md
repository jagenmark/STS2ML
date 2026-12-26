# PERF-11 · Packed learner memory and indexing

Helmer, 2026-12-19. Reference 1d417804. The running process 8944 started before the patch. No pause, competing GPU work, flag change or checkpoint migration.

## Scope

* [Packed input](../../../experiments/silent_online/public_ppo/schema14_packed.py) expands one source minus destination delta per segment and adds the output position in place on fresh storage. This eliminates the two full-size segment gathers and a local-position array. Integer offsets remain int64, including gaps and reordered segments.
* Both uint16 ID columns share a maximum of 8,388,608 device elements (16 MiB) for conversion to int32, in order on the upload stream. Previously each column retained capacity for its whole input plus slack. The ID destination and values are unchanged. Extra copy launches may cost time. This is a device allocation bound, not a measured reduction in host RAM.
* Keep flat action references in their original int32 format. This avoids an int64 host temporary of 16 bytes per action. Absolute positions still use int64 CLS offsets. Release spent slice references before constructing the next slice. Integer successor indexing already owns the two bootstrap arrays, so terminal masking needs no second copy.
* No model math, effective batch, gradient order, objectives, scheduling or guard changes. A shared differentiable cast across microbatches could accumulate gradients in BF16 before conversion. That approach was excluded.

## Checks

One CPU thread, Torch seed 141. Run [the regression tests](../../../experiments/silent_online/public_ppo/test_schema14_perf11.py) with the CPU environment. The wider packed, AUX, mode, HL-Gauss, training, shard, heads, credit and PERF-09 suites passed 83 tests with three optional fixture skips. In separate processes compare the three original modules against current code with the AUX integration fixture, three updates each at micro sizes 1, 3 and 8. All nine reports and checkpoints matched bytewise, including controller, optimizer and EMA. Whole-process peak working set in those tiny tests was 295.0 vs 295.6 MiB, one observation per build. A packed versus unpacked tolerance failure also occurred on the baseline at mode embedding seed 883. Old and new packed targets matched exactly. No tolerance changed.

For the synthetic CPU benchmark use counts = arange(B) % 129 + 1600 and starts = reversed arange(B) times 1800. Compare the test reference and new gather after equality checks. Eight ABBA blocks, 16 timings per implementation, median milliseconds at B=512 were 4.482 and 1.677, at B=1024 8.815 and 3.352. In four fresh processes (ABBA), measure peak working set growth above startup after allocating the input vectors, uploading 640,000 pairs of negative int32 references to a CPU pool and doing five 1024-row gathers. Both baseline runs grew 62.82 MiB and both revised runs 31.65 MiB. CPU measurements do not predict GPU speed or production system RAM.

## Live verification

Use the next normal learner process, with eight groups, same manifest, 512/1024 slices and no eval or pressure. Match process age and exclude startup, saves and reloads for warm intervals. Compare private allocation, available RAM, commit, loss and clipping, 12 gradient samples and 24 steps. Include interrupted work when reporting publication wall time. Revert on a reproducible host memory increase or correctness regression. [PERF-10](perf10.md) measured only 0.76 s of training slicing per instrumented update, so the end-to-end speed opportunity is limited.

## PERF-12 measurements on Helmer, 2026-12-19

Use the published train/metrics JSONL segments 85e1474b630742f68e5aae3231a03bc3, 0ef3be42010e4d5da5068b718255c633 and 57d43fc03fd54142957618a257684903. Divide 98,304 times the input version difference by elapsed learner_start seconds. Full native, curse manifest, AUX, 512/1024, gap-v4. The v29824 to v29888 process change block and v29888 to v29952 same-process reload block gave 4,342 and 4,359 decisions/s. These include different transitions. Warm v29825 to v29887 and v29889 to v29951 gave 4,719 and 4,713/s (62 intervals each). Mean gpu_allocated_bytes dropped from 1,697 to 1,455 MiB, minimum available RAM from 6.81 to 6.73 GiB. Different process ages prevent attribution of host memory changes.

In the latter block, update_seconds exceeded the following collection_seconds in 62/62 interior pairs (means 20.807 and 19.655 s). Apply the [overlap model](perf10.md) to those pairs only. A 5% faster learner in time saves 58.5 s, a 10% time cut saves 71.4 s. Neither is measured. At the v29952 grid the same PID 32464 rebuilt all groups. watch-memory.jsonl shows 0, 7, 13, 19 and 24 hosts at 20 s intervals from 17:49:15 UTC. The completion gap was 122 s including 22.76 s collection and 21.14 s learning. About 78 s remain for all other work. Saving 30 s at this transition would give 4,452/s for this block, about 0.55% over 256 updates if it happens once. First time [within-group seed overlap](perf08.md) against identical frozen restores under a separate approved resource window. Require unchanged replay and no higher peak host memory.

Run the [offline probe](../../../experiments/silent_online/public_ppo/schema14_perf12.py) with the CPU Torch environment and one thread. Three synthetic AUX updates, separate backward calls, cast cache cleared after targets and before each optimizer step. All 18 gradient receipts and the reports and checkpoints matched (combined SHA256 5d84188f871763a1ad3f18df56b7f11ffdb50d31837953cece435c8ef299dd63). Parameter casts fell from 2,970 to 354. Median ms for 16 forward/backward pairs after two warmups per arm, six retained ABBA observations per arm, rows by inputs by outputs:

| Shape | Original | Reuse |
| --- | ---: | ---: |
| 512 x 1024 x 512 | 74.752 | 72.119 |
| 3200 x 1024 x 512 | 418.571 | 406.982 |
| 33000 x 256 x 768 | 2238.996 | 2268.244 |

No live activation. CPU parity cannot establish GPU correctness, memory or throughput.
