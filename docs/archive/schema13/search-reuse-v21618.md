# Bounded reuse in combat search

**PERF-02 · 12 December 2026.** Keep two opt-in paths for one-lane PIMC. The bounded combination increased simulated work per CPU-second by 9.03% on the same host and 14.93% on a separate teacher panel relative to the default host. Neither the saved PPO run nor the teacher service was switched. [Numerical record](../../evidence/search-reuse-v21618.json) · [Earlier reader trials](paired-throughput-v21618.md) · [Concurrent cost](shared-panels-v21618.md).

## Decision and method

The decision was whether to reuse part of feature encoding and the native transformer result when different sampled worlds show identical inputs. Keep the budget, games, actions, scores, restores and random worlds fixed. Reject any discrepancy. The primary comparison was the group prototype plus native reuse (Q) against O. Prefer the bounded implementation (T) if its measured rate is within 2% of Q and it improves on native reuse alone (P). Retain the control if timing is inconclusive.

These two independent CPU panels used Windows, a Ryzen 7 9800X3D, CPython 3.14 and FP32. We warmed one below-normal worker with a game engine per variant. One was active at a time. We rotated the order inside each question and reversed it on the second pass. No learner ran. Throughput divides total work by total time. CPU includes Python and the engine. Wall time excludes worker initialization. Private memory is a sampled peak per worker including its engine. Measurement at question boundaries can miss transients. The startup audit verified the actual reader and row protocol outside timing.

Each 95% interval below resamples whole games 8,192 times, preserving both passes and all paired variants. It describes variation across games on one machine. Separate load checks retain eight-question blocks with at most two other busy logical cores per arm and a maximum spread of 0.75. Do not pool these results with the [loaded screens](learner-overlap-v21618.md#search-preparation-under-desktop-load).

## Fixed-budget combat search

All six variants used fast18b, direct replies, inline saves and public row references. The [historical panel](paired-throughput-v21618.md#integrated-pimc-reader) retained its v18063 EMA, original menu policy and search budget. Each variant completed 192 searches on 96 roots from 75 games, 4,700 restores and 54,566 steps. **All 1,152 complete results matched** the saved hashes, including scores and worlds. Action, reason, step and restore counts also matched.

| Variant | Steps/CPU-s | Steps/s | Searches/s | Median ms | p95 ms | MiB |
|---|---:|---:|---:|---:|---:|---:|
| O, baseline | 685.6 | 666.0 | 2.343 | 413 | 693 | 262 |
| M, public group prototype | 724.2 | 696.2 | 2.450 | 396 | 679 | 283 |
| P, native only | 717.8 | 697.3 | 2.454 | 388 | 667 | 281 |
| Q, prototype and native | 760.7 | 734.6 | 2.585 | 372 | 629 | 303 |
| N, bounded public frames | 721.8 | 692.0 | 2.435 | 398 | 648 | 281 |
| **T, bounded frames and native** | **747.5** | **729.2** | **2.566** | **374** | **644** | **304** |

Q gained 10.96% per CPU-second (8.37% to 13.46%). T gained 9.03% (6.40% to 11.52%) and 9.49% per wall second (7.45% to 11.65%). The CPU gains by order were 9.12% and 8.94%. In the 11 of 24 blocks passing the load check, O and T reached 684 and 736 steps/CPU-s and 658 and 708 steps/s. Minimum available RAM was 14.12 GiB.

T added 4.13% over P (2.47% to 5.83%). It was 1.73% slower than Q by the point estimate, satisfying the selection rule. The interval for that difference spans −2.99% to −0.44%, so a gap above 2% remains possible. M and Q keep intermediate Python objects under a count limit. T caps payload bytes and uses the existing encoder. This makes its memory cost easier to control.

Feature time fell from 20.78 to 17.58 seconds and inference time from 13.71 to 10.08. Engine step time was 22.78 and 22.60 seconds. Restore time was 6.42 and 6.35. These are elapsed subtimers. Including warmup, T reused 12,957 of 38,519 eligible public frames and 13,702 of 40,926 eligible transformer calls.

## Current teacher on earlier questions

The [teacher](../../../experiments/silent_online/public_ppo/expert_search.py) used v21618 EMA and the current committed upgrade menu. We took the first 96 files in SHA-256 order of file name from the local `schema13-pilots/feedback-v17920/inputs2` question set. These are 77 games. One eligible warmup from the opposite end was excluded. Each request rebuilt its inputs and ran `teach(..., prune=True)` with four proposals, two worlds, a two-turn horizon and four independent confirmation worlds for a surviving locked pair. The service queue, archive read, worker initialization and model refresh are outside timing.

All **768 calls** agreed on question and owner identity, gate, winner, target, job inputs, world seeds, scores and counts. Each arm saw 192 requests. Of those, 58 were ineligible and 134 began a search. The 134 produced 106 screen rejections, 20 confirmations, six reversals and two weak gains. Each arm did 1,284 restores and 12,208 steps. The repeats test reproducibility. Only ten distinct questions produced a confirmation.

| All requests | Steps/CPU-s | Steps/s | Requests/s | Median ms | p95 ms | MiB |
|---|---:|---:|---:|---:|---:|---:|
| D, default fast16 and direct replies | 622.6 | 617.5 | 9.71 | 97 | 266 | 215 |
| O, fast18b with rows | 652.2 | 639.0 | 10.05 | 96 | 257 | 221 |
| P, O with native reuse | 692.0 | 684.0 | 10.76 | 87 | 247 | 251 |
| T, O with both paths | 715.5 | 701.3 | 11.03 | 78 | 251 | 265 |

| Searches only | Steps/CPU-s | Steps/s | Searches/s | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| D | 626.1 | 622.9 | 6.84 | 118 | 275 |
| O | 659.9 | 645.0 | 7.08 | 115 | 261 |
| P | 698.2 | 690.4 | 7.58 | 110 | 256 |
| T | 722.1 | 708.1 | 7.77 | 105 | 261 |

For all requests, T gained 14.93% per CPU-second over D (11.28% to 18.97%) and 9.71% over O (6.19% to 13.82%). Against D, CPU work fell from 19.61 to 17.06 seconds and elapsed work from 19.77 to 17.41 seconds. T gained 12.03% and 18.33% per CPU-second by order. Across 19 of 24 blocks passing the load check, D and T reached 630 and 727 steps/CPU-s. Minimum available RAM was 14.99 GiB. P had a slightly lower observed p95 than T. Prefer P if the extra public payload is unwelcome.

This measures the cost of processing saved questions. It leaves concurrent PPO cost, advice freshness, usefulness per training hour and unassisted win rate open. The [previous four-process overlap](shared-panels-v21618.md) used different workers and budgets. Measure the actual queue only when a specific training decision depends on its cost.

## Implementation and reproduction

- [Public frames](../../../experiments/silent_online/public_ppo/pimc_bodies.py) belong to one lane and clear on a new root. Only eligible Schema 13 combat play uses them. The lookup covers the ordered public observation, typed macro context and ordered legal actions with their arguments. Rebuild the old command records and latest token with current ages. Copy priors and action documents. Bind a fresh legal-action handle. Each lane limits retained payload to 16 MiB plus Python overhead.
- [Native reuse](../../../experiments/silent_online/public_ppo/schema13_token_memo.h) requires a packed, bound, single combat row of width 256 with at most 40 tokens. A CRC selects one of 64 sets of four entries. Every pooled token byte must match before reusing normalized transformer output. Recompute history, context and heads each time. Weight rebind invalidates all entries. Lazy backing storage takes at most 20 MiB per workspace plus bookkeeping. A failed allocation falls back to normal computation. Multiple workers or threads multiply these costs.
- The private native checks made 3,540 bitwise comparisons including changes to history, priors, batch size and weights. An earlier frame audit compared all 1,362 hits with fresh encoding. The two DLL builds have identical executable section hashes. The committed tests include [frame and eviction checks](../../../experiments/silent_online/public_ppo/test_pimc_bodies.py) and [native rebind tests](../../../experiments/silent_online/public_ppo/test_schema13.py). The CPU runs passed 36 tests with two shared-panel skips and 91 with one optional snapshot skip. The two suites overlap.

For an isolated build with the local Rtools toolchain and the existing OpenBLAS archive, choose a new output file outside training and the runtime directories.

```powershell
$p = 'experiments/silent_online/public_ppo'
$dll = Join-Path (Resolve-Path artifacts) 'pimc-boards-private.dll'
if (Test-Path -LiteralPath $dll) { throw 'Choose an unused output path' }
& "$p/build-schema10-actor.ps1" -Schema 13 -Target SKYLAKEX -Prepack -TokenPanels -ReuseBoards -ReuseOpenBLAS -Output $dll
```

For a separate current-policy search process, set `PUBLIC_COMMIT_SMITH=1`, omit the one-time migration variable, and set `PUBLIC_PIMC_BODY_CACHE=1`. For the fast18b host set `PUBLIC_SCHEMA13_ROW_REFS=1`. Pass `--actor-dll` with that file to [pimc_v2.py](../../../experiments/silent_online/public_ppo/pimc_v2.py) along with `--runtime artifacts/pimc-restore-fast18b-cards --workers 1 --lanes 1 --batch-size 1`, the checkpoint and a fresh output path. Use the existing fast wire and direct reader. The body cache is off by default. Omit the switch at build time for a DLL without transformer reuse. The [offline teacher](../pimc/pimc-teacher-fast18b.md#using-the-separate-teacher) now stages its own copy, checks the host and actor against the service protocol and verifies both caches. The ordinary service clears inherited options on launch and remains unchanged.

Local records under `artifacts/throughput-v21293` include `plan30b.txt`, `teacherplan32.txt`, `p30quiet-metrics26.json`, `p30quiet-cost30.json`, `teach32a.jsonl`, `teach32a-metrics26.json` and `q30a.log`. Historical raw timings are in `artifacts/throughput-v18063/p30quiet.jsonl`. Binaries, saved games, panel scripts and models remain local.
