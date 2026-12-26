# ARCH-11 · FFN 768 with current-learner values

## Decision and protocol

Compare FFN 768 with 512 at four and five blocks, width 256 and four heads. Use a domain-selected public 512-GELU policy, individual deck cards only at macro decisions, no actor-side value evaluation and no exported actor context. Include the normal full-speed Schema 13 forward as a timing anchor. The aim is to pick a small set of candidates for a future GPU trial. Speed alone cannot decide playing strength.

Use the same 512 archived decisions, exact legal addresses, seeded FP32 weights and one-thread BelowNormal guards as the [initial CPU study](arch11-cost.md). Check every mixed-batch probability against NumPy before timing. Require identical masks, finite outputs and maximum probability error at most 2e-5. Take two balanced pairs of alternating-order CPU timings for singles and the historical batch mix, rotating which model is first. Report both order sensitivity and p95. Stop on any resource conflict or failed check.

For the pipeline estimate, charge the [learner t prepass](../schema14/schema14_design.md#learner-version-and-gradient-contract) on every observation and nonterminal cut successor before GAE, then recompute the trunk with gradients during both PPO epochs. Count zero terminal bootstrap and keep the original action log probabilities for PPO. No GPU trial, simulator start or modification of live training is part of this test.

## Result on 13 December 2026

**Use four blocks with FFN 512 as the speed control. Keep five blocks with FFN 512 and four with FFN 768 as a matched-cost capacity comparison.** Their mixed-cycle difference was 0.08% and changed sign in both pairs. At the same width, all four paired passes showed a cost for widening the FFN. Add the fifth block at 768 only if a learning experiment could justify the larger budget. No model was trained, no GPU was timed and no architecture was locked.

### Measured public CPU forward

All candidates have width 256 and four heads. The proxy uses the Schema 13 input and residual machinery, a separate 1,024 → 512 → 1 GELU policy per domain and one public deck token per card only on the 86 macro rows. The remaining 426 rows use pooling. There is no exported context or value decoder. The control is the unmodified full-speed Schema 13 forward with eight heads, pooled deck, selected 128-ReLU policy and both values. Relative FFN costs come from the candidate pairs. The control ties this measurement to the training trace.

| Blocks × FFN | Mixed Mcycles / decision | Four passes in order a, b, c, d | Single p50 / p95 ms | Mixed p95 ms / call | Single p95 Mcycles |
|---|---:|---|---:|---:|---:|
| Schema 13 | 1.829 | 2.001, 1.450, 1.874, 1.992 | 0.458 / 1.342 | 1.208 | 3.26 |
| 4 × 512 | 2.356 | 2.590, 1.815, 2.344, 2.675 | 0.561 / 1.618 | 2.020 | 4.19 |
| 4 × 768 | 2.774 | 3.089, 2.209, 2.735, 3.063 | 0.684 / 2.254 | 1.972 | 5.10 |
| 5 × 512 | 2.772 | 3.121, 2.174, 2.829, 2.962 | 0.685 / 2.273 | 2.126 | 5.24 |
| 5 × 768 | 3.387 | 3.725, 2.588, 3.474, 3.760 | 0.863 / 2.807 | 2.642 | 6.73 |

Going from 512 to 768 increased mixed cycles by **17.7% at four blocks** (individual passes +14.5 to +21.7%) and **22.2% at five** (+19.0 to +26.9%). Four blocks at 768 versus five at 512 ranged from −3.3 to +3.4%. For equal width D their linear projections both cost 40D² per token. Five blocks add a round of attention and residual processing. Four wider blocks need 20% more FFN activation storage. This offers a way to test an extra round of interactions against wider per-token processing at similar CPU cost.

The [fixture](../../../scripts/archive/perf_legacy/arch11_cost.py) contains 512 observations from eight lanes and 2,642 legal candidates. Public decks have 13–31 cards, mean 20.97. [Deck substitution](../../../scripts/archive/perf_legacy/arch11_deck.py) removes the pooled deck root and its attention summary before inserting individual cards. It preserves all other pools, history, priors and action addresses. Sequence mean increased from 16.81 to 19.81 tokens, p95 from 22 to 27 and maximum from 34 to 60. The archive has more macro decisions than the reference trace (16.80% versus 14.29%). These figures depend on deck lengths and decisions made by the player.

Each fresh process warmed the final 24 calls, then rotated the five models in blocks of 24 calls. Each order has a reversed partner. The second pair changed the neighbors. Each pass had 512 singles or 424 mixed calls (346 singles, 68 pairs and 10 triples). We total Windows thread cycles over all four passes and divide by 2,048 decisions. Wall percentiles pool individual calls across passes, including scheduling delays during full-speed training. The fast mixed pass b affected all models. For instance, single-call p95 for 4 × 768 varied from 1.64 to 2.98 ms. Use matched cycle ratios for planning. Encoding, sampling, simulation, weight publication and cold starts are outside the timed forward. Earlier runs with context export had separate controls and cannot isolate the cost of dropping that copy.

### Checks and memory

The [private actor](../../../scripts/archive/perf_legacy/arch11_policy.py) uses a separate ABI and shared panel namespace per FFN. All four models passed NumPy comparison on every mixed-batch menu with finite scores, exact legal masks, maximum probability error 3.71e−7 and maximum absolute logit error 1.72e−6 or less. Rebinding unused critic arrays from NaNs to ones and back left the three probe rows bit-identical. Both value placeholders stayed zero and no candidate exported a context buffer. Each model's timing checksum matched in all four passes within each batching mode. The checksum is a repeatability check on selected outputs. Numerical parity comes from the full mixed-batch reference. The three historical private builds still reproduce their source files.

| Blocks × FFN | Public parameters | FP32 weights MiB | Shared packed panels MiB | One FFN activation per layer, MiB at 1,024 rows |
|---|---:|---:|---:|---:|
| 4 × 512 | 3,943,458 | 15.04 | 8 | 158.5 |
| 4 × 768 | 4,467,746 | 17.04 | 10 | 237.8 |
| 5 × 512 | 4,468,770 | 17.05 | 10 | 198.1 |
| 5 × 768 | 5,124,130 | 19.55 | 12.5 | 297.2 |

The first three columns count tensors or derive bytes from their shapes. The last is a packed FP32 estimate at observed mean length. It excludes other activations, padding, gradients, optimizer state and fragmentation. No new VRAM measurement exists. Peak Windows working set of the largest process holding multiple variants was 309.23 MiB. The twelve check and timing blocks lasted 1.64–3.99 seconds each on logical CPU 15. Minimum sampled headrooms were 7.34 GiB physical, 10.06 GiB commit and 30.03 GiB disk.

### Pipeline projection with learner t

The only measured training rate here is **Schema 13 at 4,726.47 unique decisions/s** over [320 full-speed intervals](arch11-cost.md#overlapped-pipeline) from learner start v27760 to v28080. That is 7,864,320 decisions in 1,663.89 s. The learner finished last in 239 intervals. The [calculator](../../../scripts/archive/perf_legacy/arch11_ffn_report.py) adds 8,545 nonterminal successor observations (23–33 per update, verified against the journal), giving **7,872,865** rows in the hypothetical prepass. Cut successors add 0.109% to its row count. The expensive part is the trunk on all ordinary observations.

| Blocks × FFN | Mixed CPU ratio vs control | Learner work proxy | Estimated unique decisions/s | 50% scaling, no hiding | With 0.50 s extra in slow case |
|---|---:|---:|---:|---:|---:|
| 4 × 512 | 1.288 | 1.481 | 3,539–4,268 | 3,869 | 3,301 |
| 4 × 768 | 1.516 | 1.812 | 3,007–3,985 | 3,428 | 2,834 |
| 5 × 512 | 1.515 | 1.819 | 2,998–3,979 | 3,420 | 2,826 |
| 5 × 768 | 1.851 | 2.233 | 2,526–3,675 | 2,994 | 2,402 |

These are sensitivity scenarios. No confidence level or strength estimate applies.

1. Keep the actual behavior log probability from t−1 for PPO. Before the first optimizer step, learner t runs the complete public trunk and the training-only value path under `no_grad` for every row and each nonterminal cut successor. Use zero terminal bootstrap and link ordinary successors within their trajectories. Freeze targets for both epochs. In every PPO minibatch recompute the trunk with gradients shared by policy and critic. Private inputs join after the trunk. Transfer no actor context.
2. Let T and Q denote mean token count and mean squared count. Price public trunk A as `L × (T × (4D² + 2DF) + 2DQ)` forward multiply-accumulates. Add P for one selected 512-wide policy per legal candidate. V includes the [scalar value branch](../schema14/schema14_design.md#post-transformer-value-interface), separate combat continuation, a hypothetical rank-32 deck read for every value and 32 synthetic 96 → 256 private slots followed by one 256 → 256 projection. Both extra reads are cost allowances. The timed public DLL sees no private records.
3. Approximate two forward/backward epochs by six forward equivalents. Relative to the Schema 13 forward proxy, budget `A + P + V + (1 + cuts / 24576) × (A + V) / 6` in each interval. Cut rows use the ordinary mean length. Use 24,576 unique decisions, 1,024 physical rows and 4,096 effective rows (12 steps) as the first [training plan](../schema14/schema14_design.md#scratch-learning-rate-and-rollout-growth). Keep 8,192 effective rows separate. Credit no savings for fewer optimizer steps. The estimator holds packing and transfer overhead fixed and cannot predict attention kernel efficiency.
4. Replay learner i against collection i+1. Keep the dispatch offset, longest actor and measured residual. The slower case scales 75% of each recorded GPU event by the work ratio and uses the highest paired CPU ratio with no idle-time credit. The faster case scales 25% and absorbs incremental actor work only up to the recorded idle time at the lowest paired ratio. The middle scenario uses the aggregate cycle ratio. If every second of the GPU event scaled, 4 × 512 would fall to 3,260/s. Changing the private slot count to 8 or 128 gives 3,575–4,285 or 3,402–4,200/s at the original endpoints.

**A useful GPU budget.** Holding the mixed CPU ratio at its aggregate value with no idle-time credit, independently add constant wall time to each recorded learner interval. For 4 × 512, 4 × 768 and 5 × 512 the 3,500/s crossing is about **1.86 extra seconds per update**. For 4,000/s only 4 × 512 has margin (0.97 s). Under these assumptions the actors alone keep 5 × 768 below 3,500/s. These are replay bounds for the whole learner, including the prepass, transfers and synchronization. Actual collection or overlap changes would move them.

### Next decision

Use the [private GPU protocol](arch11-cost.md#next-decision) only after separate clearance and a working model. Start with the packed control and 4 × 512 in the 5–7 minute gate. Include the current-learner prepass, cut values, PPO gradients into attention and VRAM. If the measured margin justifies more capacity, try 5 × 512 first for its smaller FFN buffers. Compare 4 × 768 on the same fixtures if the GPU benefits from fewer attention layers or a width-versus-depth learning trial is planned. Keep 10–14 additional minutes for the paired collection-plus-learning check if approved. If the speed ordering stays unclear, retain 4 × 512 as control. Select a player on fresh wins per training hour after checking matched-decision strength. No GPU window is reserved.

### Reproduce

The [JSON summary](../../evidence/arch11-ffn.json) includes raw receipt hashes, the frozen trace identifier, build hashes, numerical maxima, cycle ratios and scenario inputs. The raw folder `artifacts/arch11-shape-6ufh_zyb` is local. For a fresh measurement first coordinate CPU access and satisfy the [Windows prerequisites and guards](arch11-cost.md#reproduce-the-cpu-study). The [runner](../../../scripts/archive/perf_legacy/arch11_ffn.py) requires a single full-speed segment, sets BelowNormal priority and one logical CPU and uses only new private DLL paths. Use PowerShell 7 from the project root. Stop on any conflict or failed check.

```powershell
function Invoke-Arch11FFN {
    param([string[]]$Arguments)
    py -3.14 -X utf8 -B scripts/arch11_ffn.py @Arguments
    if ($LASTEXITCODE -ne 0) { throw "ARCH-11 stopped at $Arguments" }
}
$lab = Invoke-Arch11FFN @("new")
foreach ($key in "ffn768","ffn512") {
    Invoke-Arch11FFN @("build",$lab,$key)
}
foreach ($key in "L5F768","L4F768","L5F512","L4F512") {
    Invoke-Arch11FFN @("check",$lab,$key)
}
foreach ($block in "one a","mix a","mix b","one b","one c","mix c","mix d","one d") {
    $mode, $order = $block.Split(" ")
    Invoke-Arch11FFN @($mode,$lab,$order)
}
Invoke-Arch11FFN @("report",$lab)
```

Run `py -3.14 -X utf8 -B scripts/test_arch11_cost.py -v` for the [offline checks](../../../scripts/archive/perf_legacy/test_arch11_cost.py). All 12 passed here. Two require the trusted local migration capture. The report validates all stored receipts, source variants, pinned DLLs and the historical trace before projecting rates. Do not mix segments or reuse an output folder for a new comparison.
