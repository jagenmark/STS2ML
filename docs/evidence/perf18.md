# PERF-18 · Lower precision on the Ryzen 7 9800X3D and Radeon RX 9070 XT

Keep the live actor and learner in BF16. The most promising candidate for a separate collection test is INT8 in the two feedforward projections of each encoder block. The current FP8 implementation adds time and changes policy gradients.

The [measurements](perf18.json) include paired CPU samples, GPU timings, distribution errors, component hashes for the probe build and restart evidence. The [reproduction guide](../../scripts/precision15/README.md) describes the standalone build, inputs and timing boundaries.

## Frozen CPU actor

The isolated DLL with quantization disabled matched every production BF16 logit exactly. The INT8 kernel passed 32 independent integer reference cases. Each measured round ran every configuration in randomized order on the same prepared inputs. Values below are medians over eight rounds after warmup. Speedups use paired ratios, so they can differ slightly from ratios of median rates.

| Projections converted | 1 worker menus/s | 8 workers menus/s | 8-worker speedup | Mean KL | 99th percentile KL | Changed top actions |
|---|---:|---:|---:|---:|---:|---:|
| BF16 reference | 2,914 | 12,177 | 1.000× | 0 | 0 | 0 |
| First feedforward layer | 3,161 | 13,272 | 1.092× | 0.000134 | 0.001063 | 0 |
| Both feedforward layers | 3,486 | 14,755 | 1.215× | 0.000205 | 0.001569 | 0 |
| Encoder attention | 3,253 | 13,726 | 1.126× | 0.000265 | 0.002409 | 2 |
| Entire encoder | 3,962 | 17,084 | 1.404× | 0.000486 | 0.005226 | 2 |
| All eligible projections | 4,131 | 18,022 | 1.478× | 0.000675 | 0.006642 | 6 |
| All with symmetric activations | 4,153 | 17,971 | 1.477× | 0.000857 | 0.008208 | 2 |

KL is measured from the raw v4096 BF16 policy to the candidate on 328 combat and 38 macro menus. All top-action changes were in combat. Feedforward INT8 won all eight paired rounds at eight workers. Although the top choices matched, the average total variation distance was 0.00506 and the maximum per-menu KL was 0.00634. Stochastic behavior can therefore change. The four recorded trajectories averaged 23.27 board tokens per scored decision, versus a median of 36.53 tokens per decision across live updates v4032–4095. The sample gives limited evidence about late-game and rare actions.

In that earlier live segment, collection ran longer than the overlapping learner in 62 of 63 intervals. The median durations were 27.16 and 24.13 seconds. If all other costs held fixed, the feedforward result would close this gap only if actor inference accounted for about 63% of exposed collection time. That fraction is unknown. A follow-up should measure actual collection with the native queue, cache, simulator and learner running together, and test policy drift on a broader set of observations.

## GPU policy

Both PyTorch scaled matrix APIs accepted E4M3 activations and weights and mixed E5M2 gradients on gfx1201. FP32 outputs matched multiplication of decoded operands to relative L2 error below 0.000001. At 18,688 tokens and 256 input by 768 output channels, a forward product took 0.135 ms in BF16 and 0.101 ms in FP8 with prepared operands. Including the activation cast and dynamic scale changed the times to 0.194 and 0.237 ms. For forward and both backward products together, casts, scaling and transposes brought the totals to 0.600 and 1.150 ms.

| Packed public policy | Forward ms | Forward and backward ms | Mean KL | Relative gradient L2 error |
|---|---:|---:|---:|---:|
| BF16 repeat | 17.29 | 80.39 | 0.000006 | 0.59% |
| FP8 feedforward | 17.60 | 82.79 | 0.002388 | 15.39% |
| FP8 encoder | 17.78 | 84.14 | 0.006631 | 20.88% |

The policy test repeated recorded observations to 512 rows and 11,872 board tokens. It used the same centered random gradient on legal logits for every pass. A second BF16 repeat had 0.69% relative gradient error. These are sensitivity measurements for one input and gradient direction. No PPO loss, optimizer update or win-rate test was performed.

Eight CPU workers scored 2,928 prepared decisions while the GPU ran five policy forward and backward passes. Median wall time was 400.0 ms for BF16, 400.3 ms for CPU feedforward INT8 with GPU BF16, 413.5 ms with both feedforward conversions, and 421.9 ms with all eligible CPU projections and the FP8 GPU encoder. GPU work determined elapsed time in this replay. It excludes simulation and the other learner work, so it cannot establish a full training speedup.

## Operations

Two simulator failures from v4096 preceded the window. The supervisor retried automatically after a missing Assassinate ID and a failed Shiv replay. The successful attempt drained to v4100 on the planned stop. The supervisor exited with code 0. The v4100 receipt, checkpoint and component digests passed before and after the probes. The recovery agent acknowledged the independent watchdog test. The operator rearmed the guard and released the evaluator pause after memory preflight.

The first clean update finished 262.768 seconds after requesting the stop. Updates v4101 and v4102 retained six practice lanes, gap-v7, 4,096 effective rows, both learning rates at 0.00015 and overlap enabled. The [evidence](perf18.json) records fresh, practice and seed replay rows separately. The frozen benchmarks added no games or training rows.
