# Schema 13 design and migration specification

**Add two residuals to Schema 12.** Each eligible macro candidate gets a 32-channel attention read over its own deck. The policy, both critics, and the auxiliary heads get a learned projection around the shared context `tanh`. Both residuals contribute exactly zero at generation zero. The parity4 host already supplies every required card record.

**Verified in this review:** an in-memory CPU Torch prototype matched Schema 12 on all 512 frozen parity4 observations, independently for raw and EMA weights. Maximum absolute differences were **0.0** for action logits, selected value, macro value, all 118 critic logits, and all six auxiliary outputs. The prototype used the staged checkpoint with SHA prefix `c779b5d57153`. Native S13 parity, throughput, and learned gameplay improvement are implementation gates below. This review made no file changes, ran no GPU job, and read no live rollout shard. Frozen observations (local file `artifacts/public-ppo-schema12-v114-main/unblock-v9345/observations.pkl`) · Checkpoint migration report (local file `artifacts/public-ppo-schema12-v114-main/unblock-v9345/migration.json`)

## 1. Forward pass and initialization

Use `W=256`, four backbone layers, eight backbone heads, and residual width `r=32`. All arithmetic is FP32. S12 emits one `deck_card` record **per physical card**, including duplicates. A nonempty deck currently produces **two** transformer tokens: the deck root plus its child mean, and a separate learned-query summary. Gather the individual embeddings **before** either reduction. The S11 pooling plan repeats child indices for the summary, so gathering from that plan would double-count cards. [S12 deck encoding, line 147](../../../experiments/silent_online/public_ppo/schema12_features.py#L147) · [S11 pooling plan, line 343](../../../experiments/silent_online/public_ppo/schema11_features.py#L343) · [Torch board pooling, line 13](../../../experiments/silent_online/public_ppo/schema11_torch.py#L13)

| New parameter | Shape | Generation-zero initialization |
|---|---:|---|
| `ctx_skip` | `[W,W]` | Exactly zero |
| `deck_q` | `[W,r]` | Independent normal entries, standard deviation `1/√W` |
| `deck_kv` | `[W,2r]` | Same initialization, independent draws. First `r` columns are keys |
| `deck_out` | `[r]` | Exactly zero |

Use one recorded RNG seed and give raw and EMA identical initial copies of these four tensors. `LN` below means per-record LayerNorm over `W`, population variance, epsilon `1e-5`, with no learned affine parameters.

### Shared context

```text
z       = board @ state + history @ past                 [B,W]
ctx13   = tanh(z) + LN(z) @ ctx_skip                     [B,W]
```

Use `ctx13` at **every** existing context consumer: the fourth policy-input block, both HL-Gauss critics, and the auxiliary heads. The actual saturation point is line 89 in Torch and lines 512–515 in C. Torch line 80 is the final board-token normalization. Preserve the existing order of the two context matrix products and the `tanh` in each backend. [Torch context and consumers](../../../experiments/silent_online/public_ppo/schema12_torch.py#L89) · [NumPy context and consumers](../../../experiments/silent_online/public_ppo/schema12_model.py#L129) · [Native context](../../../experiments/silent_online/public_ppo/schema10_actor.c#L512)

### Candidate-conditioned deck score

Enable the deck read when the S12 domain byte is macro, the first board record identifies `card_reward`, `shop`, `rest_site`, `card_select`, or `map_select`, the deck is nonempty, and at least two candidates have `prior > -1e6`. This covers both choosing **Smith** at a rest site and choosing the card to upgrade. Score **all legal alternatives** on an eligible prompt, including skip, leave, reroll, and purchases.

For one eligible observation, let `D` be its deck size and `A` its number of legal candidates. `E[D,W]` contains the existing embedded `deck_card` children of the `deck` group. `C[A,W]` contains the existing pooled candidate documents, including bound selected-card records where present.

```text
Q       = LN(C) @ deck_q                                 [A,32]
[K | V] = LN(E) @ deck_kv                                [D,64]
P       = softmax_over_deck(Q @ K.T / √32)               [A,D]
M       = P @ V                                          [A,32]
delta   = ((Q ⊙ M) @ deck_out) / √32                     [A]

score13 = existing_domain_policy_score(ctx13) + delta
logit   = score13 + existing_prior                       for legal candidates
```

Elsewhere `delta` is exactly zero. Invalid positions retain their original sentinel. The product `Q ⊙ M` lets candidates respond differently even to a one-card deck, where every attention weight is necessarily one. Compute the existing policy input `[candidate, linked_card, linked_target, ctx13]` and its 128-unit ReLU head as today. The deck read goes directly into the candidate score. [Candidate documents and links](../../../experiments/silent_online/public_ppo/schema10_features.py#L513) · [Torch policy and mask](../../../experiments/silent_online/public_ppo/schema12_torch.py#L90)

**Gradient contract.** On backward pass one, `ctx_skip` receives `LN(z)ᵀ · ∂L/∂ctx13` even on saturated dimensions. `deck_out` also receives a gradient. The skip’s extra gradient into `z` and the deck scorer’s gradients into Q/K/V begin after their output weights move. In a four-observation CPU probe, first-pass gradient norms were `23.59` for `ctx_skip` and `0.330` for `deck_out`. After one update, the query and combined KV gradient norms were `2.75e-4` and `3.04e-4`. There is no trainable scalar switch.

### Learner layout

`schema13_features.encode_board`, record decoding, history, role IDs, and candidate bytes inherit S12. On parity4, ID version is `3`, the role and identity tables have 197 and 1,736 rows including zero, and each record is 1,156 bytes: two `uint16` IDs plus 288 FP32 fields. Compute the deck plan from raw group boundaries and the original candidate indices.

Keep the existing 16 collated tensors and seven board-pooling tensors first. Append the following integer index arrays. The optional packed-backbone `board_offsets` stays **last** and `int32`. This preserves the existing minibatch transfer and packed-attention paths. [S12 collator](../../../experiments/silent_online/public_ppo/schema12_features.py#L284) · [Learner minibatch collation](../../../experiments/silent_online/public_ppo/ppo_learner.py#L298)

| Plan tensor | Meaning |
|---|---|
| `deck_rows[N]` | Absolute raw board-record index of each eligible deck child |
| `deck_map[G,Dmax]` | Per eligible observation, indices into projected deck rows plus one. Zero is padding |
| `tile_owner[S]` | Eligible observation owning each 16-candidate tile |
| `tile_candidates[S,16]` | Flat S12 candidate indices. Unused tile slots may gather safe index zero |
| `residual_index[Ctotal]` | One plus the flattened tile slot for each active candidate. Zero selects a constant-zero residual |

Project each real deck record once. Mask padded keys before softmax, gather final deltas through `residual_index`, and skip deck work when `G=0`. Chunk tile batches for large prompts. This avoids a `[batch,max_choices,max_deck,W]` allocation and a Python loop over GPU candidates. NumPy can use the per-observation equations directly.

## 2. Native DLL and performance budget

Build `schema13_actor.c` as a separately named DLL under `artifacts/public-ppo-schema13-fp32`. Reuse the prepacked, single-threaded OpenBLAS backbone with the same AVX-512 target as the reference S12 DLL. Preserve `MAX_BATCH=4`. A native call accepts one through four rows, including mixed macro/combat batches. [Existing batch and prepack implementation](../../../experiments/silent_online/public_ppo/schema11_actor.c#L3) · [Build configuration](../../../experiments/silent_online/public_ppo/build-schema10-actor.ps1#L52)

- **ABI.** Preserve `Row` and `forward(Actor*, weights, rows, batch, logits, stride, values, macro, cache_embeddings)`. Export the `schema13_` equivalents of `init`, `blas_config`, `create`, `destroy`, `reset_embeddings`, `pool_roles`, `pack_weights`, `max_batch`, `value_bins`, `value_max`, and `forward`. Add `abi_version() = 0x000D0001` and `deck_roles(actor, ids, count)`, with six IDs in order: `deck_card`, `phase/card_reward`, `phase/shop`, `phase/rest_site`, `phase/card_select`, `phase/map_select`. Validate them at bind. [C row and weight layout](../../../experiments/silent_online/public_ppo/schema10_actor.c#L18) · [ctypes row and signatures](../../../experiments/silent_online/public_ppo/schema10_native.py#L23)
- **Weights.** Preserve the 15 base pointers including `pool_query`, followed by eight pointers per backbone layer. Append `ctx_skip`, `deck_q`, `deck_kv`, `deck_out` in that order. Four layers therefore use **51 pointers**. Bind the effective `[288,W]` field matrix directly. Auxiliary weights are learner-only. Rebind and reset the embedding cache on each weight generation. [S12 native binding](../../../experiments/silent_online/public_ppo/schema12_native.py#L55)
- **Activation layout.** Use a reusable, 64-byte-aligned side buffer per inference workspace. Capture eligible deck children immediately after `embed` into separate storage, before the child scratch is reused. Keep per-row deck and candidate ranges. Batch the deck projection and query projection across eligible rows, then perform row-local `QKᵀ` and `PV` in tiles of up to 32 candidates. Interleaved KV has leading dimension 64. Use stable max-subtracted softmax. Map deltas back using the native domain-grouped `row_start[b]` and original choice index. Grow storage with checked `size_t` arithmetic and preserve existing error codes. [Deck child loop](../../../experiments/silent_online/public_ppo/schema11_actor.c#L128) · [Native candidate layout](../../../experiments/silent_online/public_ppo/schema10_actor.c#L517)
- **Critic layout.** Normalize a copy of pre-`tanh` `z`. Add the skip into the existing final context slot before policy scoring. Keep the existing arena prefix intact: the S12 HL-Gauss wrapper locates that slot by offset arithmetic. An insertion inside the prefix could silently feed the critics the wrong matrix. [Arena layout](../../../experiments/silent_online/public_ppo/schema10_actor.c#L433) · [Distributional critic wrapper](../../../experiments/silent_online/public_ppo/schema12_actor.c#L43)

**Cost estimate.** At `W=256`, the four new tensors add 90,144 actor floats, about **352 KiB per actor** or **2.06 MiB across six actors**. Counting a multiply-add as two FLOPs, the additional matrix work per observation is `2W²`, plus `4DWr + 2AWr + 4ADr` on eligible rows. In the 512-row frozen capture, 51 rows qualified. Their median deck and menu sizes were 20 and 4. Across all rows, the estimate was **0.206M additional FLOPs per decision**, against **70.5M** for the four existing backbone layers’ linear projections alone. The 0.29% arithmetic ratio excludes normalization, copies, softmax, and small-GEMM dispatch. Wall-clock acceptance requires the six-actor benchmark.

## 3. `warm_start_s13_from_s12`

1. **Pin one approved S12 boundary by SHA-256.** Validate schema, ID version, width, heads, layers, dtype, shape, finiteness, and complete raw and EMA namespaces. Record source generation, effective preview mixes, critic scales, initialization seed, and runtime identity. Generation number alone is insufficient: two staged `v9345` files have materially different policies and critics. Migration record (local file `artifacts/public-ppo-schema12-v114-main/unblock-v9345/migration.json`)
2. **Fold the preview mix independently for raw and EMA.** S12 stores 241 field rows and projects 47 correction channels. Set `fields13 = concat(fields12, preview_mix12 * fields12[CORRECTION_INDICES])` in FP32, and assert array equality against S12 `projected_fields`. Store the resulting `[288,W]` matrix as independently trainable rows. This preserves a source mix of `0`, `0.033`, or `1` exactly and lets each correction row receive its own gradient. The converter never forces the source preview mix to one. [Effective projection](../../../experiments/silent_online/public_ppo/schema12_model.py#L149)
3. **Copy the two trained HL-Gauss heads verbatim.** Preserve `[118,W]` weights, `[118]` bias, macro-then-combat ordering, 59 bins on `[-2,14]`, centers, label bandwidth, tail handling, and expected-value decoding. Copy `[6,W]` auxiliary weights and `[6]` bias. Require the approved ordinary-scale S12 head in **both** namespaces. The historical lifted checkpoint has minimum bias `−1572.76` and weight norm `1155.94`. The staged distilled example has `−5.89` and `6.66`. Fail an import of the historical lifted head; clipping or fitting it during conversion would invalidate exact parity. The archived recalibration itself had about `0.052` held-out value MAE. S13 parity starts from the selected S12 checkpoint **after** that separate operation. The S13 constructor must bypass `lift_values` as well. [Critic definitions and lift](../../../experiments/silent_online/public_ppo/schema12_model.py#L20) · [S12 constructor](../../../experiments/silent_online/public_ppo/schema12_torch.py#L15)
4. **Publish a fresh S13 generation zero with both policies.** Copy every remaining inherited parameter from its matching namespace. Add the four residual tensors, set `schema=13`, and atomically publish to a new run directory. Implement an explicit `--warm-start-pair` path: load converted raw into the learner, converted EMA into its shadow, `ema_steps=0`, and a fresh Adam with empty state. Save the original EMA step count in provenance. The existing `--warm-start-ema` path loads EMA into the learner and then initializes a new shadow from it, losing the raw policy. Exercise initial behavior publication and subsequent S13 resume through the normal supervisor. [Learner initialization](../../../experiments/silent_online/public_ppo/ppo_timed.py#L335) · [EMA shadow initialization](../../../experiments/silent_online/public_ppo/schema10_torch.py#L130)

## 4. Implementation and release gates

| Phase | Acceptance criterion |
|---|---|
| **1. Reference implementation** | Land the converter, NumPy forward, CPU Torch forward, and collator. Reuse S12 feature bytes, candidate order, priors, links, history, and masks. Test empty, singleton, duplicate and upgraded decks, Smith, all shop alternatives, mixed domains, masked actions, and a 1,024-choice subset. Verify row ownership and padding with batch sizes 1–4. |
| **2. Function preservation** | On the same frozen parity4 rows, compare S13 with S12 **within each backend**, separately for raw and EMA, with identical batch shapes. Target numerical equality. Hard gate `max_abs < 1e-5`, `rtol=0`, for every legal logit and both critic expectations. Require identical masks and top choices. Compare all critic bins and auxiliary outputs in Torch. Repeat through the saved and reloaded generation-zero production path. |
| **3. Active branch parity** | Set both residual outputs to deterministic nonzero weights. Compare NumPy, CPU Torch, and the DLL. Exercise packed and padded learner paths, `borrow=True/False`, raw/EMA rebinds, and cached/uncached inference. Require finite outputs, probability error `≤2e-5`, and value error `<1e-5`. Calibrate the raw-logit cross-backend tolerance against the same S12 fixture: the archived migration already recorded up to `3.15e-4` across engines. Keep the stricter same-backend migration gate. [Existing parity harness](../../../experiments/silent_online/public_ppo/test_schema12.py#L274) |
| **4. Trainability and deck sensitivity** | First backward on a multichoice macro batch must give finite nonzero `ctx_skip` and `deck_out` gradients. After one optimizer step, verify query, key, and value gradients separately. Permuting complete deck records within a deck must preserve predictions within FP32 tolerance. On a paired synthetic task with fixed offers and opposite deck-dependent labels, train only the deck branch and require ≥90% held-out accuracy. |
| **5. Actor speed** | Alternate S12/S13 runs on the same frozen rows, DLL target, precision, affinity, and host configuration. Measure a four-lane inference workspace and six concurrent actors × four lanes. Warm caches, exercise weight refresh, and **benchmark nonzero residuals**. Measure decisions/s, batch occupancy, and p50/p95 latency by phase, including large subsets. Target **≥90%** of paired S12 throughput. Block cutover below **80%**. Against 1,500–1,600 dec/s those thresholds are 1,350–1,440 and 1,200–1,280 dec/s respectively. |
| **6. Pipeline and cutover** | Register model schema 13 across numeric validation, history, service, CLI, supervisor, actor, learner, build, and telemetry. Route every S12-specific reward alternative, observation correction, critic, auxiliary target and loss through the S13 path. Use `PUBLIC_MODEL_SCHEMA=13`, `PUBLIC_SCHEMA13_INFERENCE=native`, and the absolute S13 DLL path. Explicitly keep **`STS2_OBSERVATION_SCHEMA=12`**: parity4 checks that literal. Validate a fresh CPU pipeline and checkpoint resume. At authorized live cutover, drain S12 through `STOP`, retain its rollback boundary, run one GPU learner, and update the Active Main Run and scheduled monitors together. Host switch (local file `artifacts/public-ppo-schema11-v114-parity4-staging/src/Sts2Headless/RunSimulator.cs#L216`) · [Rollout host selection](../../../experiments/silent_online/public_ppo/rollout.py#L37) · [Run guide](../../../AGENTS.md) |

**Controlled deck-swap test.** Reuse the 86 archived `card_reward` states in file order. For each, find same-act donors with a different deck and minimum absolute deck-size difference. Use `np.random.default_rng(411)`, five passes over the 86 states, drawing from each tied donor list. Replace only `player.deck` and `player.deck_size`, re-encode, and verify identical offers, ordering, and priors. Measure `TV = ½Σ|p_original − p_swapped|` over legal actions at temperature one. The historical v9119 EMA produced median **0.00452** and **63/430** top-choice changes. At generation zero, S13 must reproduce its *selected S12 source* pair by pair. Archived macro states (local file `artifacts/public-ppo-schema12-v114-main/ema-eval/v9119/macro-states.json`)

**Proposed learning target:** at an equal-decision checkpoint, median TV of at least **0.02 and twice the paired S12 baseline**, with a positive paired difference under episode-level bootstrap. Report identity-swap TV, top-choice flips, a `deck_out=0` ablation, and paired gameplay outcomes. Monitor the learned skip’s RMS and gradient on the historically saturated dimensions. Increasing TV alone could also reward erratic choices.

## 5. Do NOT include in S13

- Full-deck backbone self-attention, extra transformer layers, additional deck heads, combat-pile cross-attention, or candidate-conditioned critics.
- New host fields, map polling on reward/shop/rest prompts, or unseen-route estimates. Existing map candidates already carry reachable-room and path features. [Route encoding](../../../experiments/silent_online/public_ppo/schema10_features.py#L440)
- Removal of `−0.015 × candidate_index` or rerouting nested `card_reward`/`bundle_select` to the combat head. The former would immediately move the last of 1,024 choices by 15.345 logits. The latter changes policy head, critic selection, and credit assignment. Give each a separate behavioral experiment. [Action prior](../../../experiments/silent_online/public_ppo/numeric.py#L194) · [Domain predicate](../../../experiments/silent_online/public_ppo/schema10_features.py#L86)
- Reward, entropy, LR, replay, horizon, or auxiliary-objective changes in the architecture comparison. Use the approved S12 source run’s settings for the paired trial.
- Critic redistillation, preview-mix jumps, zero-times-zero branches, auxiliary inference in the actor DLL, or cross-generation deck caches.

The implementation divides into two focused sessions: reference model, conversion, and gradient tests first; native integration, production-path parity, and throughput gates second.