# PERF-09 · Reduce learner dispatch and flat host copies

## Baseline

On Helmer before this patch, the full BF16 block v29504 to v29568 had 63 warm intervals at 4,733 unique decisions/s. Take metrics rows with pre-update version in [29504, 29568), divide 63 × 98,304 by the last minus first timestamp, and pair each learner with the **following** collection. The learner ended last in 59 pairs (learner_end versus collection_group_times.end_ns / 1e9). Mean update and following collection took 20.733 and 19.773 s. Minimum reported free RAM was 7.32 GiB. Keep eval, pressure, saves and supervised restarts separate. This block predates the curse vocabulary migration.

## Changes and invariants

- Skip unused entropy only when preparing fixed targets. Gather behavior and start probabilities once per loss. Check the same finite outputs and losses together, still before every optimizer step.
- Compute both HL-Gauss losses in a single row batch. Softmax still operates on each row independently. Mask macro continuation exactly as before. Split auxiliary output columns once and evaluate the two damage regressions together. Preserve per-component scales, probe selection and per-row addition order.
- After lane validation, retain history counts and scales without copying raw ages into another int32 vector. This removes four host bytes per public record from the assembled batch. The lane wire, CRC, cuts, private records and stream accounting stay unchanged. No new persistent caches. The joint critic operation temporarily concatenates two logits tensors (224 KiB at 512 rows in FP32 on the learner device).
- No changes to scheduling, optimizer, RNG, precision, model, sampling, guards, checkpoint format or recovery.

## CPU evidence

Run the [receipt](../experiments/silent_online/public_ppo/schema14_perf09.py) using the CPU Torch environment with one thread. Use the same script against the previous implementation at 3230e3a2 and the patched modules. The 24-row fixture uses two updates with 48 microbatches each, three sampled probes across both updates and six Adam steps per update. Torch 2.14.0+cpu reported 94,910 versus 87,635 dispatcher calls (−7.7%). The complete stats and checkpoint fingerprints matched at both boundaries.

- First update `cfceebc2a7c9861792ff542223bb9787b7143b71427d834d987648f6b72b8cb7`
- Second update `73b8386ec56aa458bcdf02ecb7d1b233607cc6acb59e2d8f7081a58f5d38ae9d`

The [regression tests](../experiments/silent_online/public_ppo/test_schema14_perf09.py) include 512-row gradients, masked rows, infinite targets and both history groups. Disjoint split backward can preserve negative zero in a masked gradient. Require zero numerical tolerance there. Both full checkpoint comparisons also passed bytewise. The separate timing loop uses three-row microbatches and is sensitive to concurrent load. Baseline then candidate took 132.7 and 104.6 ms per update. Reversing the order gave 65.9 ms for the candidate and 66.3 ms for the baseline. Do not extrapolate these timings. Neither CPU timing nor dispatcher counts measure GPU kernels or live speed.

The final CPU suite passed 125 tests with the FP32 mode DLL and archived v14592 EMA, plus nine legacy pipeline tests with their non-mode DLL. On random width-256 CPU inputs at 256 and 512 rows, all three AUX loss vectors and 14 input and parameter gradients matched bytewise (seed 141). No competing GPU job ran.

## Verification boundary

The v29600 curse migration restarted before these edits reached the learner process. Compare full native blocks with the same vocabulary and controller after a normal supervised reload. Record decisions per second, learner and next-collection overlap, minimum free RAM and commit, clipping, task coverage and finite metrics. Count only published new decisions for rotation rates. A first post-migration segment cannot independently identify the performance effect. Stop short of changing gradient probes, microbatch sizes, compute precision or memory guards for speed.
