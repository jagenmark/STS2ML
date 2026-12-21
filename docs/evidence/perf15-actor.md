# PERF-15 · CPU actor attribution before contextual attention

**Price reuse against the scorer’s exposed wait.** On this recorded workload, 34.81% of forward CPU was in stages that could contain reusable work through the first query, key and value projection. This is a deliberately generous bound. It assumes every such operation disappears, including some accumulation that a cache would still need. A single repeated token cannot avoid subsequent contextual processing when other board tokens change. The production 24-lane measurement supplies the actual overlap and repeat frequencies.

## Measured component costs

The [probe](../../experiments/silent_online/public_ppo/schema15/perf15_actor.py) used the four pinned [replay](../../experiments/silent_online/public_ppo/schema15/route_replay.py) trajectories and [private route-only projection](../../experiments/silent_online/public_ppo/schema15/route_odds.py), pass-6 weights and the 4 × 256 × 768 BF16 actor. The Ryzen 7 9800X3D ran one calling thread with no GPU, game host or other collector. Across 405 decisions, 39 single-choice menus would skip inference. The 366 scored observations contained 2,083 logits. Mean input size was 224.76 forest records including nested children and actions, and 23.27 board tokens including the class token and pooled history. The seed mix and board lengths differ from online collection.

I bound the same staged input objects to the existing production DLL and to a temporary build of [the actor](../../experiments/silent_online/public_ppo/schema15/schema15_native.cpp) with cycle counters. Each call scored one observation. The production DLL’s SHA-256 matched the private build’s uninstrumented DLL. No published binary or qualification proof was replaced. One warm pass and 20 alternating-order measured passes checked logits, probabilities and legal masks byte for byte after **every pair of passes**. All matched. The route replay also checks the reference path, packed bytes, sampled action, log probability and RNG state. Its transcript matched PERF-14 at `c6bd457b2c5b0a6fc08713a12a886a7a73817b140f2192394d96695220e98c10`.

| Per scored observation | Thread CPU µs | Elapsed µs |
| --- | ---: | ---: |
| Production DLL | 422.64 | 428.17 |
| Diagnostic DLL | 437.59 | 437.15 |
| Measured difference | +3.54% | +2.10% |

The isolated clock includes the prebound Python call. Staging, queue handoff, output comparison and setup are outside it. Windows thread CPU time has coarse resolution, so the small excess of probe CPU over wall time is rounding. The [ledger](perf15-actor.json) contains the raw pass totals. Within the diagnostic DLL, non-overlapping boundaries use `QueryThreadCycleTime`. The table apportions the production thread CPU average by the diagnostic cycle fractions. The phases include clock overhead, and the binding overhead is spread proportionally. These estimates serve as relative prices for the overlap model.

| Exclusive scope | Cycle share | Estimated CPU µs/score |
| --- | ---: | ---: |
| Validate owner and CSR, workspace checks | 0.95% | 4.02 |
| Clear tag scratch and sum ordered embeddings | 0.48% | 2.03 |
| Tag projection | 5.74% | 24.27 |
| Sparse-to-dense numerical expansion | 3.21% | 13.59 |
| Numeric projection and addition | 11.58% | 48.92 |
| Both static-prior projections, GELU and addition | 3.94% | 16.65 |
| Recursive fusion, target additions and normalization | 4.00% | 16.91 |
| Gather, class token, history weighting and accumulation | 0.32% | 1.37 |
| Per-history projection and GELU | 2.05% | 8.64 |
| First board normalization | 0.19% | 0.81 |
| First board query, key and value projection | 3.62% | 15.29 |
| First attention through final board block | 55.90% | 236.24 |
| Final normalization, mode, action attention and scoring | 8.02% | 33.90 |

## What survives a transition

[The BF16 export](../../experiments/silent_online/public_ppo/schema15/export.py) uses reduced operands for allowlisted linear layers. Embedding summation, numerical projection, static-prior projection, fusion and history projection still use FP32. Every cached result must belong to one immutable actor export. Drop all weight-dependent entries on weight changes. Use only validated public staged inputs. Preserve the exact row order, precision, accumulation order, signed zero, duplicate tags and action bindings.

- **Existing reuse.** The actor retains its packed weights and worker scratch. Embedding lookup already reads a table. Staging coalesces identical frozen priors within an observation and the actor projects those unique rows once before adding them to the owning records. Previous Python record or CSR hits do not skip native forward math. This actor does not remember the previous score’s embeddings.
- **Tag and numeric branches.** The ordered tag tuple determines each tag result. The layout, flags, ordered ordinals, exact FP32 values and scales determine numerical expansion and projection. These branches can hit independently, even when a parent or target changes. On a hit, retain the original arithmetic order for the tag-plus-numeric sum followed by prior addition. Storing only an entity ID would be unsafe. For the numeric branch, an ideal lookup must cost less than the saved expansion and projection after accounting for the shortened matrix calls.
- **Frozen priors.** Across observations an unchanged prior can avoid its two projections and GELU. Per-owner addition remains. Count potential hits only among the existing unique projected rows.
- **Fused records.** Reuse requires equality of the local basis, resolved enemy target content, and ordered child subtrees and edge weights. Mutable combined buffers are overwritten by the forward pass. A cache needs an immutable copy or equivalent ownership. A fused hit overlaps savings from the underlying tag, numeric and prior paths.
- **History and initial attention.** History projection precedes timed weighting, but it still depends on the exact fused history input. Pooled histories depend on group membership, weights and order. The first per-token normalization and query, key and value projection can use exact gathered token equality. The next attention result depends on the entire board. A surviving enemy can therefore require a fresh attention result even after an exact local hit. The final scorer also depends on mode, references, sibling actions and bias.

## Padding and batching

[The queue](../../experiments/silent_online/public_ppo/schema15/native_actor.py) accepts one observation per submit with the exact menu width. The actor validates a complete input and processes its own forest, board and action lengths. The general multi-input ABI still loops over individual policies and fills unused **output** slots. Simply raising the input count does not batch the matrix products. In production the queue has one outstanding score per group. Waiting to collect more inputs could consume overlap or change decision scheduling.

The native linear kernels have distinct implementations for one through twelve rows. Across 366 observations, **9,325 of 33,588 panels were short, with zero synthetic linear rows**. Short panels amortize the weight reads over fewer tokens. I calibrated 15 projection shapes using the actor’s own matrices and a fixed strip of embedding-channel inputs. Each shape and length had four warm calls plus 64 measured calls in each of seven repetitions. The model uses median cycles. It prices `n = 12q + r` rows at `q × cost(12) + cost(r)` with zero cost for an empty remainder.

| Projection | One row, cycles | Twelve rows, cycles | Relative cost per row at one vs twelve |
| --- | ---: | ---: | ---: |
| Tag | 1,444 | 5,915 | 2.93× |
| Numeric | 3,005 | 11,508 | 3.13× |
| History | 6,861 | 23,492 | 3.50× |
| First query, key and value | 13,296 | 35,864 | 4.45× |
| Action query | 21,615 | 47,694 | 5.44× |

For the recorded sizes, pricing every row at the full-panel average would save **2.07% of modeled linear projection cycles**. This assumes free compaction and rearrangement. It excludes queue delay, cache effects and attention work. A separate `price` calculation values projected misses from the consecutive-lookup histogram with the same curves. It applies the two prior projection costs together. Extra GELU, residual and addition work sharing a measured phase makes proportional savings optimistic.

Attention uses actual query and key counts. The exponential approximation uses masked groups of 16 keys within 64-key tiles. The replay masked **27.28% of exponential lanes**. The weight sums and value accumulation iterate over real keys. A separate calibration of the common exponential path at every length from 1 through 64, using the median of seven 4,096-call loops, prices that whole operation at 1.98% of scorer cycles. Pricing partial vectors at a proportional fraction of the nearest full-vector call gives **0.60% of scorer cycles** as modeled tail overhead. This calibration omits rare slow-path exponentials and cannot establish realizable batching speedup. The `live_price` helper accepts measured joint size histograms, retaining the replay’s full-score reference for the exponential ratio.

## Reproduction

Use an idle CPU timing window. The [private package instructions](perf14.md#reproduction-on-helmer) explain how to prepare an isolated build with route kernels. The recorded experiment used the retained package below. The probe compiles its own DLL in a temporary directory, runs on the CPU and emits JSON. Timing fields vary between runs.

```powershell
$ppo = (Resolve-Path experiments/silent_online/public_ppo).Path
$b = (Resolve-Path artifacts/s15-phase2b-qual/perf14verified).Path
$env:PYTHONPATH = "$b;$ppo"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
& .venv/cpu/Scripts/python.exe "$ppo/schema15/perf15_actor.py" --passes 20
```
