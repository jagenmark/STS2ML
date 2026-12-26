# ARCH-11 · Cost before choosing a trunk

**13 December 2026 · Recommendation for the first private GPU comparison.** Start with four blocks at width 256, four heads and FFN 512. Give macro decisions one token per deck card and keep combat pooled. Use independent combat and macro policy and value MLPs with 512 hidden units and GELU. Try a separate rank-32 deck read for the training critic. Use a [current-learner prepass](../schema14/schema14_design.md#learner-version-and-gradient-contract) before GAE. The stored-context estimates below are historical sensitivity cases. The relevant modeled range for four blocks with macro deck expansion is 3,539–4,268/s. GPU timing remains unmeasured.

The [FFN follow-up](arch11-ffn.md) measures four and five blocks without actor context export. Use its estimates for the current training plan.

The original public CPU prototype with this layout took **2.424 million thread cycles per decision** against **1.987 million** for the paired Schema 13 control. The historical control sustained **4,726 unique decisions/s**. The earlier **3,943–4,451/s** calculation assumed context transfer and is superseded. We have no measured Schema 14 training rate, gameplay result or approval to change main. Read the [paired measurements](#public-policy-only), [learner assumptions](#overlapped-pipeline) and [minimum GPU trial](#next-decision). The [machine-readable evidence](../../evidence/arch11-cost.json) includes the smaller checks, repetitions, timing tails, input hashes and residual risks.

## Decision and protocol

Choose the smallest useful first implementation for the [public scratch player](../schema14/schema14_design.md). The engineering target is 3,500–4,000 unique decisions/s with overlapped training. It is a guide. No speed measurement here decides playing strength or switches the live model.

Use the 512 frozen decisions from the v9345 migration fixture. Keep the original legal menus, priors, action addresses and history. Cross the full-speed Schema 13 control (4 blocks, width 256, 8 heads, FFN 512), the Silent v26428 dimensions (6, 256, 4, 1,024) and the original eight-head proposal (6, 256, 8, 1,024) with pooled and expanded inputs. Include a macro-only expansion and a smaller intermediate trunk if informative. Keep Schema 13 input and output layers fixed and use seeded random weights. Report packing separately. Measure single-decision CPU forward and p95, then check the observed batch mix. Alternate the order on the same fixtures.

Use only short BelowNormal single-threaded CPU blocks with memory headroom during ordinary full-speed training. Stop on a conflicting job, a failed input check, invalid output, a mismatch with the NumPy reference or insufficient resources. Use a private, ABI-incompatible FFN build. No engines, live weights, new GPU jobs or training pauses. Estimate full-pipeline sensitivity from a fixed historical overlap trace and distinguish it from measured CPU time. If the range straddles the target, reserve the choice for a separate, approved GPU comparison.

## Which Silent model?

The [comparison](../../alphadefect-comparison.md) pins AlphaDefect-Public at `51b6ccba61d181740a040be0d76874a8f72ad544`. The [release manifest](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/weights/MANIFEST_v4.json#L2-L77) gives the same dimensions for raw and EMA Silent v26428, observation format 23, 2,286 vocabulary entries in use and **19,408,136 parameters** each. The 681,002-parameter combat-outcome file is separate. Its [HP and potion heads](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L628-L644) read a detached global vector. The [Silent run configuration](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/tools/remote/silent/train_config.json#L114-L139) agrees. This is v0.111.0. No AlphaDefect model, weights or gameplay traces are used by the local probe.

- **Trunk.** Six pre-LN encoder blocks, width 256, **four** heads of 64, ReLU FFN 1,024, zero dropout, final normalization and no learned sequence positions. See the [constructor](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L104-L141) and [model description](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/docs/04_observation_and_model.md#L75-L81). The blocks account for 4,738,560 parameters including biases and their two norms. Ten separate 4,096 × 256 embedding tables alone account for 10,485,760. The total parameter count is a poor proxy for arithmetic per step.
- **Representation.** Sum ID, auxiliary, kind, zone and numeric/content projections with contextual additions. [Feature routing](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/features.py#L23-L64) and [aggregation](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L330-L381) attach powers and move previews to their owners. Each of draw, discard, exhaust, deck and owned relics gets one summary slot. Records pass through a residual MLP before averaging, with slot and log-count signals. `macro_attend=false` disables the [expanded path](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/features.py#L281-L307). The [general scale note](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/docs/04_observation_and_model.md#L13) estimates about 12 core records plus five slots in combat, 7–16 records outside combat and 60–80 for maps. The implementation also mentions maps above 80. The 12/24/48 core buckets have an overflow group. These are neither hard limits nor measured v26428 quantiles.
- **Policy and values.** The [forward pass](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L464-L517) scores each legal candidate using two entity references, the action representation and pooled global context including decision and mode. Separate combat and macro MLPs use 1,024 → 512 → 1 with GELU. Core references use contextual vectors and others can use their own embeddings. Separate scalar and [128-bin](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L65-L80) critics read global and privileged summaries. The configuration enables future content, distributional values and combat auxiliaries. True draw order, pre-rolled encounters and future content can enter the critic. The oracle option defaults off. ARCH-11 keeps the actor public and joins any private information only in the [training value path](../schema14/schema14_design.md#post-transformer-value-interface).
- **Backend.** The [Silent report](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/docs/20_silent.md#L15-L21) names a single RTX 4090. The [job settings](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/tools/remote/silent/train_config.json#L3-L23) specify CUDA on both sides, eight actors × 42 environments, one CPU thread per actor, 2 ms inference wait, 131,072 steps, minibatches of 4,096 and accumulation by two. [Actor inference](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/actor.py#L569-L601) permits [TF32](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L698-L702). The learner enables [dynamic compilation](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/train.py#L566-L570) and [packed attention](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L387-L423). [BF16 defaults on](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/config.py#L104-L109) in the [CUDA autocast path](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/train.py#L1069). The sources provide settings and code. Per-kernel precision and timing for the final update remain unknown.

## What the CPU probe measures

The local v9345 migration archive is an older public wire capture accepted by the current Schema 13 encoder. It has eight lanes × 64 decisions, 2,642 candidate rows, 426 combat-domain decisions (410 ordinary combat, 16 selections) and 86 macro decisions. The macro subset has only **12 reward menus**. An alternate input for each decision preserves the candidate bytes, priors, history, target and card addresses. The control is the [current actor ABI](../../../experiments/silent_online/public_ppo/schema13_native.py) and the existing shared-panel DLL with seeded weights. No live weights were opened. The proxy uses our embeddings, context, pools, actions and public history. Matching Silent trunk dimensions leaves out its content table, additional embeddings, residual pool networks, private fields and other heads.

Windows, Ryzen 7 9800X3D, Python 3.14, one BelowNormal thread on logical CPU 15, FP32 AVX-512 and single-thread OpenBLAS 0.3.29 SKYLAKEX. A [private build](../../../scripts/archive/perf_legacy/arch11_native.py) changes FFN dimensions, arena and packing offsets, including sparse down-projection strides. The network has a distinct ABI and mapping namespace. The 64-channel attention path uses generic BLAS where the 32-channel implementation can use a special value kernel. The [public variant](../../../scripts/archive/perf_legacy/arch11_policy.py) changes the selected policy MLP, removes both value calculations and exports 256 floats per row. All variants keep the same board processing and random seed 4911. The native Schema 13 deck residual starts with zero output. Its preparation can still run when a deck pool exists.

For each pass, warm with 24 calls, interleave variants in chunks of 24 calls, rotate the first condition and reverse that order in pass B. Capture one row per call for latency. For the throughput proxy interleave the eight lanes and send 346 singles, 68 pairs and 10 triples (424 calls, 512 decisions), matching the observed full-speed call fractions. Each aggregate uses both passes. `QueryThreadCycleTime` counts thread cycles. Wall times include preemption and Python/native dispatch. Different CPU contention across runs can move both metrics. No conversion of cycles to seconds is assumed. The first unpaired pilot showed long scheduling tails and was excluded before the paired measurements. Main training ran throughout. Treat small differences across separate tests as uncertain. This is inference alone, excluding simulation, observation construction, sampling, transport and learning.

### Size versus length

The [capacity grid](../../../scripts/archive/perf_legacy/arch11_cost.py) keeps both Schema 13 critics and its selected 128-wide ReLU policy. Each cell gives **million cycles per decision in the mixed plan / p95 ms per single call**. The first row uses the verified Silent dimensions.

| Blocks × width / heads / FFN | Original pools | Extra entities at macro only | Extra entities everywhere |
|---|---:|---:|---:|
| 6 × 256 / 4 / 1,024 | 4.326 / 2.53 | 5.369 / 4.07 | 14.972 / 9.39 |
| 4 × 256 / 8 / 512 control | 2.090 / 1.34 | 2.498 / 1.80 | 7.025 / 3.93 |
| 6 × 256 / 8 / 1,024 | 4.434 / 2.86 | 5.389 / 3.51 | 15.469 / 10.43 |
| 5 × 256 / 4 / 512 | 2.442 / 1.52 | 2.989 / 2.34 | 8.378 / 5.72 |
| 4 × 256 / 4 / 512 | 2.006 / 1.12 | 2.375 / 1.69 | 6.697 / 4.32 |

At fixed short length the larger trunk cost 2.07×. With the original control trunk, exposing every listed entity cost 3.36×. The combined cost was 7.17×. Changing only head count on the large trunk moved the point estimate by 2.5% on pooled inputs. Do not treat this as a reliable head-count advantage.

The broad expansion appends singleton views of deck and pile cards, relics, potions, powers, intents, macro options and route rows when present. It keeps existing summaries and does not replicate the Silent encoder. Its extra records and extra attention make it a stress case. The [deck-only probe](../../../scripts/archive/perf_legacy/arch11_deck.py) instead replaces exactly the deck root and its one attention summary with the original card instances. All other groups stay byte-identical. No candidate points at or after either removed position in this archive. The script refuses archives requiring an address remap. A general encoder will need explicit remapping. The original deck has 13–31 cards, mean 20.97, p95 28. Duplicate cards are retained.

| Layout | Mean tokens | p95 | Max | Uncompressed board MiB for 512 |
|---|---:|---:|---:|---:|
| Pooled | 16.81 | 22 | 34 | 45.25 |
| Deck cards only at macro | 19.81 | 27 | 60 | 45.06 |
| Deck cards everywhere | 35.78 | 46 | 60 | 44.14 |
| Broad macro expansion | 21.60 | 41 | 70 | 47.96 |
| Broad expansion everywhere | 63.39 | 89 | 109 | 71.59 |

The wire already contains individual cards. Replacing two summaries reduces wire bytes while increasing the contextual sequence. Python reframing alone averaged 38–68 µs per decision for all deck replacements and 49–59 µs for broad expansion over the two runs. Broad macro-only reframing averaged 6–12 µs, including unchanged combat rows. The deck-only macro variant selects existing replacements and leaves combat untouched. Full game-to-wire encoding and shard compression were outside the timed forward. On the 12 reward menus the deck replacement changes 10 tokens to 27 on average. For the smaller integrated policy their single-call wall means were 0.40 and 0.61 ms pooled, 1.11 and 0.69 ms with cards at macro. The sample is too small to rank reward subtypes.

### Deck-only cost at fixed heads

A separate paired series isolated replacing the two deck summaries. The figures include the current Schema 13 public critics. These are **million thread cycles per decision** under the mixed plan. The matched control was 2.039.

| Trunk | Pooled | Deck only at macro | Deck everywhere |
|---|---:|---:|---:|
| 4 blocks, 4 heads, FFN 512 | 1.946 | 2.205 (+13.3%) | 3.730 (+91.6%) |
| 6 blocks, 4 heads, FFN 1,024 | 4.301 | 4.969 (+15.5%) | 8.538 (+98.5%) |

### Heads and a separate value read

The [head probe](../../../scripts/archive/perf_legacy/arch11_heads.py) captured actual public pre-MLP activations from both seeded trunks. The [C kernels](../../../scripts/archive/perf_legacy/arch11_heads.c) grouped 2,323 combat and 319 macro candidates under the same 424-call plan. Each candidate evaluates one domain, as in [Silent routing](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L588-L594). The table shows medians across six alternating sweeps in **thousand cycles per original decision**, including decisions that require no extra continuation. Both columns run the same head shapes. Different timings and inputs confound the columns. Use the spread as an uncertainty indicator.

| Component | 4-block activations | 6-block activations |
|---|---:|---:|
| Current chosen policy, 1,024 → 128 ReLU → 1 | 44.1 | 33.6 |
| Chosen Silent policy, 1,024 → 512 GELU → 1 | 310.8 | 215.4 |
| Policy increment | 266.8 | 181.8 |
| Current two 59-bin public outputs | 16.5 | 9.8 |
| Selected scalar, 512 → 512 GELU → 1 | 81.2 | 51.8 |
| Selected 128-bin value with expectation | 109.5 | 72.7 |
| Additional scalar on combat rows | 61.8 | 39.3 |
| Additional 128-bin value on combat rows | 91.3 | 56.4 |
| Two-output auxiliary | 73.0 | 47.2 |
| Deck score head on global vector | 16.3 | 12.6 |

These warm standalone kernels use scalar `erff` for GELU and a synthetic second 256-vector for the value MLP. They exclude future-content encoding, the auxiliary outcome network and simulator export. The [upstream collection loop](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/actor.py#L894-L915) calls [forward_phi and forward_all](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L456-L468), computing more than is needed to choose an action. Its [easy-combat branch](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/actor.py#L1003-L1020) can do extra work at encounter entry. **Ordinary action selection only needs the public trunk, candidate features and selected policy.** Schema 14 PPO keeps the behavior log probability and computes values and nonterminal bootstraps with the current learner. The [new reference](../../../experiments/silent_online/public_ppo/schema14_heads.py) runs scalar private values separately. If combat continuation is retained, charge an independent continuation predictor. Keep direct combat loss out of the macro value MLP. The JSON section `counterfactual_actor_values` charges both scalar and 128-bin values to CPU collection under the older plan. The `public_budget` section preserves the historical transfer study. Use the [current projection](arch11-ffn.md#pipeline-projection-with-learner-t) for planning.

The additional critic-only read uses one synthetic private query joined to public context, 512 → 32, normalized public card embeddings projected 256 → 64 for keys and values, a scaled attention reduction and 32 → 256 output. It adds 40,960 parameters. Measured from pre-pool embeddings, fresh keys and values cost **44.6–44.7 thousand cycles/decision**. With precomputed keys and values the read cost **7.8–8.2 thousand**. The two paths agreed with NumPy to 1.44e-6 or better. Flipping only the synthetic private half changed the value-side vector. This subroutine accepts no policy output and returns no action scores. It cannot verify future simulator isolation or improve direct policy access to cards.

Use public embeddings already produced during the same forward. During pre-GAE scoring, raw public card rows plus pinned weights can recreate these embeddings separately. A cache needs identical card inputs including modifiers, the same normalization and projection, and the same weight version. The control captures only eligible candidate menus. It does not expose a universal free cache. Never retain private queries or responses in a public cache. A precomputed FP32 K/V buffer would cost 2.62 MiB for these 512 decisions or about 126 MiB per 24,576 at the same mix. Recompute during training when gradients are needed. The budget charges fresh projections on every row.

## Public policy only

The [integrated public path](../../../scripts/archive/perf_legacy/arch11_policy.py) changes the candidate MLP to 512 GELU, removes the two value calculations and copies the public context. Its control is the unmodified full-speed Schema 13 forward including both values. The control is specific to this experiment. The follow-up omits the copy. A context from the behavior actor is unsuitable for current-learner targets.

| CPU path | Mixed Mcycles per decision | Pass A / B | Single p50 / p95 ms | Mixed p95 ms per call |
|---|---:|---:|---:|---:|
| Schema 13 with values | 1.987 | 1.899 / 2.075 | 0.44 / 1.26 | 1.63 |
| 4 blocks, pooled | 2.118 | 2.118 / 2.119 | 0.49 / 1.58 | 1.59 |
| **4 blocks, deck at macro** | **2.424** | **2.459 / 2.389** | **0.53 / 1.60** | **1.95** |
| 4 blocks, deck everywhere | 3.875 | 3.785 / 3.966 | 0.87 / 2.41 | 3.18 |
| 6 blocks, pooled | 4.304 | 4.230 / 4.379 | 0.99 / 2.88 | 3.57 |
| 6 blocks, deck at macro | 5.070 | 4.941 / 5.199 | 1.08 / 3.10 | 4.72 |
| 6 blocks, deck everywhere | 8.407 | 8.259 / 8.556 | 2.06 / 4.82 | 6.62 |

The four- and six-block candidates in this table use four heads. FFN is 512 for four blocks and 1,024 for six. The recommended CPU path was 1.15–1.30× its paired control by pass. Mean, p50, p95 and per-menu times are available in the evidence where sampled. Single-call wall tails include contention. The overlap calculation below accounts for how much CPU work affects training time.

## Memory and checks

| Seeded proxy with original heads | Parameters including training auxiliaries | FP32 actor MiB | Shared panels MiB | Observed incremental private MiB |
|---|---:|---:|---:|---:|
| 4 blocks, 8 heads, 512 | 3,187,358 | 12.15 | 8 | 19.29 |
| 4 blocks, 4 heads, 512 | 3,187,358 | 12.15 | 8 | 19.27 |
| 5 blocks, 4 heads, 512 | 3,712,670 | 14.16 | 10 | 21.30 |
| 6 blocks, 4 heads, 1,024 | 5,810,846 | 22.16 | 18 | 28.73 |
| 6 blocks, 8 heads, 1,024 | 5,810,846 | 22.16 | 18 | 28.25 |

Private memory is a single process's Windows private-byte delta from immediately before weight construction to 24 warm calls. Allocator reuse affects it. Panels are content-addressed shared mappings, once per weight version. The public 512-GELU export would require about 15.04 or 25.05 MiB of FP32 actor tensors after dropping the critic arrays. The probe retains unused sentinel arrays to check isolation. These sizes exclude simulator processes, training optimizer state, any new embeddings and the Python observation archive. The largest observed deck timing process peaked near 395 MiB RSS while holding multiple variants. Guarded blocks saw at least 6.89 GiB physical, 9.37 GiB commit and 31.41 GiB disk headroom.

**Parity.** Each fixed-head shape covered 512 original and 512 expanded observations plus long, large-menu and rebind cases. We checked both deck replacements by composition from original and deck-everywhere rows, including a full native comparison on the latter. Maximum probability error across these tests was below 9.33e-7 and both value errors below 4.30e-6. All six integrated policy conditions compared every legal score distribution to NumPy at 512 decisions and 2,642 candidates each. Maximum probability error was 5.01e-7 or less. Public contexts agreed within 2.90e-6. Padding masks and command addresses were unchanged. Both order checksums matched for each condition. This verifies the private proxy. The future encoder, learned policy, gradient routing, simulator isolation, versioned bootstrap, cache reload and resume still need their own acceptance tests.

## Overlapped pipeline

The [replay calculator](../../../scripts/archive/perf_legacy/arch11_report.py) verifies the archived journal slice from learner start v27760 through learner start v28080 in segment `83ec566361ce4eaba0ff40db815c4fec`. These 320 completed full-speed intervals include saves, diagnostics and ten step limits, with zero restore failures. All checked rows used 24,576 unique decisions, one-generation lag, 48 optimizer steps, local critic refresh, eight shards, one panel publisher and seven readers. Measured totals were **7,864,320 decisions in 1,663.89 s**. Mean interval 5.200 s, learner 5.161 s, concurrent collection 4.907 s. The learner finished last in **239/320**. The target allows 6.144–7.022 s per update, an extra 0.944–1.822 s. This is a steady segment estimate including actual learner time. It excludes process startup and restart downtime.

For interval i, match learner i to collection i+1. Keep the actual dispatch offset and the residual after both complete. Recompute the maximum across the eight actors before taking the maximum with learner duration. The unchanged replay reproduces 4,726.47/s. The trace has 17.60 mean board tokens and 14.29% macro versus 16.81 and 16.80% on the small archive. Different deck lengths or a new strategy can shift the ratios.

- **Actor sensitivity.** Multiply each recorded forward duration by the paired mixed cycle ratio for that pass. The slower case adds every extra forward second. The faster case allows the observed inference idle time to absorb extra work down to zero additional cost. CPU scheduling, queue occupancy and simulator work are otherwise fixed. No sampling or CPU contention improvement is assumed.
- **Learner sensitivity.** For mean length T, mean squared length Q, width D, FFN F and block count L, the transformer proxy is `L × (T × (4D² + 2DF) + 2DQ)` forward multiply-accumulates. Add a selected 512-wide candidate MLP per legal option, a selected scalar MLP plus a separate scalar continuation on combat rows, a rank-32 deck read on every row and a synthetic 32-slot future projection (96 → 256 per slot then 256 → 256). Compare against the same formula for Schema 13 with its actual head shapes. Charge a separate frozen value forward before GAE, using two epochs of three forward-equivalents as the training denominator. Only the historical table below assumes a stored context. Budget no private calculation on actors.
- Scale **25% or 75%** of each recorded learner GPU-event interval by the resulting work ratio. These are explicit sensitivity endpoints. There is no measured kernel-time decomposition for the new model. The event spans waits and submissions. Fixed work includes much of observation packing, staging and optimization. New gather, gradient, transfer, private-field and synchronization costs could fall outside this interval. In particular this assumes a usable public card embedding path and does not price rebuilding embeddings from scratch for the private pass. The model omits strength, trajectory changes and any gain from larger optimizer steps.

| Superseded context-transfer scenario | CPU ratio | Learner work ratio | Estimated unique decisions/s |
|---|---:|---:|---:|
| 4 blocks, pooled | 1.07 | 1.11 | 4,400–4,626 |
| **4 blocks, deck at macro** | **1.22** | **1.29** | **3,943–4,451** |
| 4 blocks, deck everywhere | 1.95 | 2.25 | 2,506–3,661 |
| 6 blocks, pooled | 2.17 | 2.32 | 2,443–3,616 |
| 6 blocks, deck at macro | 2.55 | 2.72 | 2,132–3,358 |
| 6 blocks, deck everywhere | 4.23 | 4.85 | 1,264–2,170 |

These are scenario ranges, with no confidence level. The first six-block model remains a valid capacity comparison if it learns more per decision. In the superseded transfer layout a 256-wide FP32 context adds **24 MiB** per 24,576 decisions before extra bootstrap rows. Keep raw observations, legal bindings, behavior log probabilities and private value records for learner-side scoring. Check trajectory and version alignment before bootstrap. Repeating the public trunk once for pre-GAE values lowers the modeled range to **3,539–4,268/s**. In the obsolete transfer scenarios, omitting only the cross-read gives 3,970–4,462/s. With 8 or 128 synthetic slots the estimates are 3,985–4,469 or 3,777–4,378/s. Charging another unhidden 0.5 s per update to the slower primary case yields 3,652/s. A behavior context would mix weight versions if paired with current learner heads. Exclude it from the candidate.

**Memory sensitivity.** The historical allocator peaks were 2.75 GiB allocated and 7.06 GiB reserved. One FP32 FFN activation per layer at physical batch 1,024 represents 135 MiB for pooled control, 159 MiB for the recommended layout, 286 MiB for deck everywhere at four blocks and 403 MiB for the large pooled model. This inventory excludes gradients, attention buffers, other activations and allocator fragmentation. The GPU trial must measure the total. Keeping physical rows at 1,024 and accumulating to 4,096 or 8,192 effective rows leaves that activation term unchanged, producing 12 or 6 optimizer steps over two epochs. Directly enlarging the physical batch multiplies that term by four or eight. The measured Adam/EMA submission total was only 0.084 s on average across the timed minibatches. Do not equate fewer steps with proportional savings. Preserve the [approved macro entropy, separate heads and update study](../schema14/schema14_design.md#proposed-training-recipe).

## Next decision

**No compute reservation.** Request one private GPU at a time only after the actual model, input isolation and behavior-version checks pass. The pause owner must coordinate the [active run and restart contract](../../windows-workstation.md#run-settings). No change to production settings follows automatically.

1. **First gate, about 5–7 minutes including setup.** Compare current packed Schema 13 against four blocks with deck-at-macro and the selected 512 heads on the same saved menus and masks. Repeat the fixture to physical 1,024 with recorded lengths. Use deterministic FP32 and separate synchronized events for observation transfer, full current-learner no-grad value prepass, forward, backward, clipping and Adam. Record allocated and reserved peaks, signed context differences and held-out value/gradient checks. Use 8 warm microbatches and two reversed pairs of 16 measured microbatches per configuration. Within the candidate test 4,096 and 8,192 effective rows with mean gradients and one clip per optimizer step. Use identical public inputs with changed private placeholders. Stop for nonfinite outputs, parity or isolation failure, resource pressure, unexpected recompilation or an unsupported 64-wide attention kernel. If the private execution path is missing, report that gap and defer end-to-end timing.
2. **If gate one passes, about 10–14 more minutes including handoff.** Run isolated control and candidate in A/B then B/A order. Use the same topology, host, labels, public seeds and diagnostics. Each block needs three warm updates followed by 16 complete start-to-start intervals. Pin behavior log probabilities and verify current-learner targets at cuts plus critic gradients into the trunk. Record full wall and overlap rates, end-to-end p95, fresh macro decisions/s, board lengths, guard minima, shard bytes and VRAM. A true throughput measurement requires collection and learning together. Stop before any conflict or failed restore and leave time for verified restart. If the ordering flips, retain both designs pending a cleaner window. Keep wider capacity open for a later matched learning-per-hour trial. The 3,500–4,000/s target guides that decision without vetoing an otherwise stronger model.

## Reproduce the CPU study

Run the [offline tests](../../../scripts/archive/perf_legacy/test_arch11_cost.py) from the repository root with `py -3.14 -B scripts/test_arch11_cost.py -v`. The two archive tests require the local capture. Read [the summary](../../evidence/arch11-cost.json) without rerunning anything. Original raw receipts are local under `artifacts/arch11-shape-vr3435nl`. Their hashes and individual pass summaries are retained. The unpaired pilot is excluded.

For a new measurement, first coordinate a comparable CPU window. The probe expects this Windows workstation, AVX-512, Rtools45, the pinned single-thread OpenBLAS archive and shared-panel control, NumPy, psutil, the current host's vocabulary and compiled wire dependencies, and the trusted local `artifacts/public-ppo-schema12-v114-main/unblock-v9345/observations.pkl`. The summary also requires the retained v27760–28080 slice of `metrics-27696-83ec566361ce4eaba0ff40db815c4fec.jsonl`. A changed hash requires review. Only private DLLs are built in fresh output directories. No active binary is rebuilt.

Use PowerShell 7 with one block at a time. Stop if resource coordination changes. The default CLI guards require fresh main RAM telemetry, 24 existing hosts, no STOP, GPU reservation or handoff lock, and at least 5.5 GiB physical, 8 GiB commit and 15 GiB disk. A stopped block never changes the run. Keep one training segment and the same logical CPU across a comparison. The following commands show a complete sequence of short blocks. The helper stops on the first failure.

```powershell
function Invoke-Arch11Block {
    param([string]$Tool, [string[]]$Arguments)
    py -3.14 -X utf8 -B "scripts/arch11_$Tool.py" @Arguments
    if ($LASTEXITCODE -ne 0) { throw "ARCH-11 stopped at $Tool $Arguments" }
}
$lab = Invoke-Arch11Block cost @("build")
foreach ($model in "silent","s13","draft","mid","small") {
    Invoke-Arch11Block cost @("check",$lab,$model)
}
foreach ($pass in "a","b") {
    $layouts = if ($pass -eq "a") { "pooled","hybrid","expanded" } else { "expanded","hybrid","pooled" }
    foreach ($layout in $layouts) {
        $baseArgs = @("time",$lab,$layout,$pass)
        if ($pass -eq "a") { Invoke-Arch11Block cost $baseArgs }
        Invoke-Arch11Block cost ($baseArgs + "--mix")
        if ($pass -eq "b") { Invoke-Arch11Block cost $baseArgs }
    }
}
foreach ($model in "silent","small") { Invoke-Arch11Block heads @($lab,$model) }
foreach ($stage in "check","value") {
    foreach ($model in "small","silent") { Invoke-Arch11Block deck @($lab,$stage,$model) }
}
foreach ($tool in "deck","policy") {
    if ($tool -eq "policy") {
        foreach ($model in "small","silent") {
            Invoke-Arch11Block policy @($lab,"build",$model)
            foreach ($layout in "pooled","deck_macro","deck_all") {
                Invoke-Arch11Block policy @($lab,"check",$model,$layout)
            }
        }
    }
    Invoke-Arch11Block $tool @($lab,"one","a")
    Invoke-Arch11Block $tool @($lab,"mix","a")
    Invoke-Arch11Block $tool @($lab,"mix","b")
    Invoke-Arch11Block $tool @($lab,"one","b")
}
Invoke-Arch11Block report @($lab)
```

[Policy](../../../scripts/archive/perf_legacy/arch11_policy.py) and [deck](../../../scripts/archive/perf_legacy/arch11_deck.py) calls share the original CPU envelope. The [aggregator](../../../scripts/archive/perf_legacy/arch11_report.py) writes a new local `summary.json` and refuses to overwrite an existing one. The committed summary was regenerated from those receipts after adding the CPU identifier and segment. The combined head and read helper gained a fixed DLL base after the first head-only measurements. Recompiling that helper changes its file hash. Its head equations are unchanged.
