# ARCH-09 · Contextual deck attention

## Independent offer protocol

This second check asks whether a native port is justified. Freeze the following choices before scoring the prototype or comparing individual branch outcomes. Keep the saved training run paused. Use one low-priority CPU thread, small summaries and no parameter fitting.

- Exclude seeds behind the seven v16916 slices and the 113 selected v18583 menus from ARCH-08. Take the first qualifying row per remaining seed in file order, starting with v21293, then v20630 and v19903. Require an ordinary non-boss Act 1 or 2 offer with three distinct cards and skip. Report v21293 separately. These are independent of the earlier strategy probes but reuse an evaluation seed family.
- Check zero gates against intact v21618 raw and EMA separately within NumPy and CPU Torch. Stop on changed outputs, bindings, invalid masks or nonfinite values. Reverse whole candidate documents with priors as a control. Separately rebuild all six orders, align by card and skip, and measure top changes and total variation. Compare with position penalties removed.
- Freeze the original EMA's highest scoring card against skip. Cross changes in HP with a matched starter replacement where available. Check both direct margin and attention sensitivity above 1e-5 with the fixed random matrix from the original test and its candidate-only control. Inspect the zero-gate gradient. Treat synthetic edits and random gates as sensitivity checks only.
- Reuse the 24 v10941 pilot roots and their two paired continuations per action only if the historical checkpoint, observations, ordered actions and probabilities can be reproduced. Allow one serial prefix replay, up to ten minutes in a separately authorized idle window. Stop on mismatch. Never pair by card name alone. On the original 12 discovery and 12 holdout seeds separately, compare the frozen EMA's top choice with skip or, if skip leads, its best card. Require the preference to survive every rotation. Count repeated losses to the alternative in both draws for full wins and separately for Act 1 survival. Preserve ties. These continuations use the historical player.
- Keep the prototype isolated if direct effects are unresolved, controls explain them or paired wins fail to show repeated mistakes. Even repeated mistakes would justify only a new held-out comparison. Require a trained context gate to beat the intact and equal-size controls under both presentations with positive lower paired 95% win bounds on fresh seeds before a native port. No training branch is authorized.

## Original decision and budget

Test whether the [proposed query](schema14_design.md#let-the-candidate-query-the-deck-in-context) can change a direct deck read when a candidate and the deck stay fixed. Compare unchanged Schema 13, a zero-initialized context gate and an equally sized candidate-only gate. Use a small one-layer CPU model, synthetic public records and the pinned [ARCH-08 panel](schema13-strategy.md). Run short single-threaded checks at idle priority outside timing windows. No engine, GPU, production weights, rollout or timing trial.

Require exact initial raw and EMA outputs within each CPU path, valid masks and bindings, finite nonzero gate gradients, a parameter update and a context-sensitive read beyond 1e-5. Check held-out opposite labels under candidate permutations. Treat a leak, broken binding, unstable output or failed equivalence as a blocker. If a candidate-only gate also solves the controlled task, or evidence is inconclusive, retain the baseline and investigate the control. Even a pass establishes representational capacity only. Keep the saved run and actor unchanged.

## What changed

[DeckNet](../experiments/silent_online/public_ppo/schema14_deck.py) accepts a Schema 13 checkpoint mapping, including an open NPZ archive. Use `DeckNet(checkpoint)` for raw or `DeckNet(checkpoint, ema=True)` for the separate EMA tensors. Both use the Schema 13 loader, including its vocabulary, shape and finiteness checks. Strict Torch reloads distinguish `context_gate` from `candidate_gate`. The constructor imports model weights only. No schema number, runtime, native library, learner or checkpoint writer changed.

The existing [collator](../experiments/silent_online/public_ppo/schema13_features.py) selects noncombat reward, shop, rest, card selection and map menus with a deck and at least two legal actions. The prototype rejects the separate ARCH-06 extension. It uses the public transformer and history context `h` already shared by both critics.

    q0 = LayerNorm(candidate) @ deck_q
    gate = tanh(LayerNorm(h) @ W)
    q = q0 + q0 * gate

The new matrix starts at zero. Both the attention scores and the final interaction with the weighted deck values use `q`. Keys, values, output projection, offset priors, masks, bindings, policy head and critics retain their original definitions. Set `source="candidate"` to use the normalized candidate in place of normalized context with the same parameter count.

Pass the unchanged collated tensors to the Torch model. A per-call adapter keeps the context inside one forward pass. Compact deck IDs can differ from batch rows. Torch looks up the first legal candidate of each deck, resolves its observation through the candidate references, projects once per eligible row and shares the gate across its tiles. The independent `net.infer_numpy(rows, all_values=True, trace={})` reference works on unpadded legal choices by deck. Pass a fresh dictionary to inspect attention, flat choice indices and direct additive scores by batch row.

## CPU results on 12 December 2026

All ten [tests](../experiments/silent_online/public_ppo/test_schema14_deck.py) passed with no skips. They used a deterministic 128-wide, four-head, one-layer model with distinct synthetic raw and EMA weights and active inherited residuals.

- Initial outputs matched Schema 13 exactly within NumPy and CPU Torch. The checks include both critic distributions and auxiliary outputs in Torch, a strict state reload and rejection of missing or malformed weights. Nonzero gates agreed between NumPy and padded and packed Torch within 1e-5 on the mixed batch. Gradients matched across the Torch layouts, including the compact pooling plan.
- The [ARCH-08 input hashes and bindings](evidence/strategy-encoding-v1.json) matched for 14 original panel rows and eight reindexed reward variants. On 20 fixed-deck contrasts across weight modes and presentations, a nonzero test gate changed both the focus candidate's attention and the direct margin by more than 1e-5 when changing HP or the announced second boss. Both changes were zero for the candidate-only gate. The route collision remained indistinguishable.
- Permuting complete candidate documents with priors preserved aligned scores. Reordering deck records preserved scores within tolerance. The tests include duplicate and upgraded cards, masked and padded choices, a 35-choice menu, singleton and empty decks, a forced action, combat and an excluded event. Rebuilding physical indices can still change scores.
- The public encoder rejected injected root seed, save, RNG and future reward fields. Reversing an unordered pile, varying a hidden power and changing private row metadata left inputs and outputs equal. These checks cover specific visibility boundaries. They do not audit every host export.

### What the gate can learn

The controlled task reverses the preferred card between low and high HP and reverses it again between two deck compositions. It uses Finisher and Reflex in both index orders, with skip masked. The labels are artificial. The test zeros position offsets and the ordinary policy output, freezes the inherited network and fits only the gate. This isolates what direct attention can express. The full baseline already has other ways to respond to HP.

A preliminary 32-step cross-entropy check on one offer against skip classified 3/4 correctly. With both card orders, cross-entropy classified 7/8 after 96 steps and 14/16 on an expanded grid after 256 steps. One presentation still failed. The final regression test fits equal signed margins of ±0.1 with Adam at 0.003 for 128 steps. It trains on HP 1, 5, 60 and 70 and tests on 3, 4, 63 and 67. The context gate classified 16/16 correctly with minimum signed margin 0.04757. The zero gate and fitted candidate gate each scored 8/16. Zeroing the fitted gate restored baseline logits. These HP values were held out of fitting but seen during test development. This is a capacity check on two decks, with no estimate of strategic accuracy or wins.

A cold Schema 13 `deck_out` of zero also zeros the first gate gradient. Updating that output projection opened the gradient path in the test. Check its magnitude before interpreting a failed learning probe. A nonzero inherited projection permitted a first-step gate update here.

## Added cost and remaining decisions

At width 256 and rank 32 each arm adds 8,192 FP32 weights (32 KiB). For `E` eligible observations and `T` 16-choice tiles, the context arm adds `8192 E` multiply-accumulates, `E` normalizations, `32 E` tanh evaluations and `32 × 16 T` query multiplies and adds each. Torch also resolves tile owners and gathers gates. The candidate control reuses candidate normalization and adds `8192 × 16 T` multiply-accumulates and `32 × 16 T` tanh evaluations. NumPy uses actual legal choice counts instead of padded slots. These are forward operation counts. No latency, memory peak or throughput was measured.

Keep ARCH-09 isolated. First verify repeatable decision errors on independent, reindexed offers with matched continuations. Compare with the intact baseline and equal-capacity control. Before live use, follow the [proposed release checks](schema14_design.md#proposed-gates-for-an-isolated-fork). A separate native ABI must bind the new weight, project the final context per eligible row, refresh after weight changes and use the modified query in both places. Verify raw and EMA import and reload on at least 512 frozen rows, native batches of one to four, active gates and packed GPU gradients. Full optimizer, replay, lagged actor and RNG migration, throughput measurements and paired strength tests remain open. No restart is authorized.

## Reproduce

From the repository root, use the CPU Torch environment with pytest and NumPy. The last two tests require the local v16916 public archive and certified Python helpers described in [ARCH-08](schema13-strategy.md#reproduce). The helper reads only pinned slices. Check for skips. Use a clean shell outside timing windows.

```powershell
$p='experiments/silent_online/public_ppo'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
.venv/cpu/Scripts/python.exe -B -c "import sys; sys.path.insert(0, '$p'); import strategy_probe; strategy_probe.offline_process(); import torch, pytest; torch.set_num_threads(1); torch.set_num_interop_threads(1); sys.exit(pytest.main(['-q','-s','-rs','--tb=short','-p','no:cacheprovider','$p/test_schema14_deck.py']))"
```
