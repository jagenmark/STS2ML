# PERF-11 · Packed learner memory and indexing

Helmer, 2026-12-19. Reference 1d417804. The running process 8944 started before the patch. No pause, competing GPU work, flag change or checkpoint migration.

## Scope

* [Packed input](../experiments/silent_online/public_ppo/schema14_packed.py) expands one source minus destination delta per segment and adds the output position in place on fresh storage. This eliminates the two full-size segment gathers and a local-position array. Integer offsets remain int64, including gaps and reordered segments.
* Both uint16 ID columns share a maximum of 8,388,608 device elements (16 MiB) for conversion to int32, in order on the upload stream. Previously each column retained capacity for its whole input plus slack. The ID destination and values are unchanged. Extra copy launches may cost time. This is a device allocation bound, not a measured reduction in host RAM.
* Keep flat action references in their original int32 format. This avoids an int64 host temporary of 16 bytes per action. Absolute positions still use int64 CLS offsets. Release spent slice references before constructing the next slice. Integer successor indexing already owns the two bootstrap arrays, so terminal masking needs no second copy.
* No model math, effective batch, gradient order, objectives, scheduling or guard changes. A shared differentiable cast across microbatches could accumulate gradients in BF16 before conversion. That approach was excluded.

## Checks

One CPU thread, Torch seed 141. Run [the regression tests](../experiments/silent_online/public_ppo/test_schema14_perf11.py) with the CPU environment. The wider packed, AUX, mode, HL-Gauss, training, shard, heads, credit and PERF-09 suites passed 83 tests with three optional fixture skips. In separate processes compare the three original modules against current code with the AUX integration fixture, three updates each at micro sizes 1, 3 and 8. All nine reports and checkpoints matched bytewise, including controller, optimizer and EMA. Whole-process peak working set in those tiny tests was 295.0 vs 295.6 MiB, one observation per build. A packed versus unpacked tolerance failure also occurred on the baseline at mode embedding seed 883. Old and new packed targets matched exactly. No tolerance changed.

For the synthetic CPU benchmark use counts = arange(B) % 129 + 1600 and starts = reversed arange(B) times 1800. Compare the test reference and new gather after equality checks. Eight ABBA blocks, 16 timings per implementation, median milliseconds at B=512 were 4.482 and 1.677, at B=1024 8.815 and 3.352. In four fresh processes (ABBA), measure peak working set growth above startup after allocating the input vectors, uploading 640,000 pairs of negative int32 references to a CPU pool and doing five 1024-row gathers. Both baseline runs grew 62.82 MiB and both revised runs 31.65 MiB. CPU measurements do not predict GPU speed or production system RAM.

## Live verification

Use the next normal learner process, with eight groups, same manifest, 512/1024 slices and no eval or pressure. Match process age and exclude startup, saves and reloads for warm intervals. Compare private allocation, available RAM, commit, loss and clipping, 12 gradient samples and 24 steps. Include interrupted work when reporting publication wall time. Revert on a reproducible host memory increase or correctness regression. [PERF-10](perf10.md) measured only 0.76 s of training slicing per instrumented update, so the end-to-end speed opportunity is limited.
