# ARCH-09 · Contextual deck attention

**Close the pilot and defer the native port.** The extra query can change how the model reads the deck at different HP. On 55 real offers, every order-sensitive first choice remained sensitive after holding the direct deck contribution fixed. [Paired continuations](#historical-continuations) flagged one early Echoing Slash decision for follow-up. Neither test gate corrected that choice. No playing advantage has been established.

## Independent offer protocol

This second check asks whether a native port is justified. Freeze the following choices before scoring the prototype or comparing individual branch outcomes. Keep the saved training run paused. Use one low-priority CPU thread, small summaries and no parameter fitting.

- Exclude seeds behind the seven v16916 slices and the 113 selected v18583 menus from ARCH-08. Take the first qualifying row per remaining seed in file order, starting with v21293, then v20630 and v19903. Require an ordinary non-boss Act 1 or 2 offer with three distinct cards and skip. Report v21293 separately. These are independent of the earlier strategy probes but reuse an evaluation seed family.
- Check zero gates against intact v21618 raw and EMA separately within NumPy and CPU Torch. Stop on changed outputs, bindings, invalid masks or nonfinite values. Reverse whole candidate documents with priors as a control. Separately rebuild all six orders, align by card and skip, and measure top changes and total variation. Compare with position penalties removed.
- Freeze the original EMA's highest scoring card against skip. Cross changes in HP with a matched starter replacement where available. Check both direct margin and attention sensitivity above 1e-5 with the fixed random matrix from the original test and its candidate-only control. Inspect the zero-gate gradient. Treat synthetic edits and random gates as sensitivity checks only.
- Reuse the 24 v10941 pilot roots and their two paired continuations per action only if the historical checkpoint, observations, ordered actions and probabilities can be reproduced. Allow one serial prefix replay, up to ten minutes in a separately authorized idle window. Stop on mismatch. Never pair by card name alone. On the original 12 discovery and 12 holdout seeds separately, compare the frozen EMA's top choice with skip or, if skip leads, its best card. Require the preference to survive every rotation. Count repeated losses to the alternative in both draws for full wins and separately for Act 1 survival. Preserve ties. These continuations use the historical player.
- Keep the prototype isolated if direct effects are unresolved, controls explain them or paired wins fail to show repeated mistakes. Even repeated mistakes would justify only a new held-out comparison. Require a trained context gate to beat the intact and equal-size controls under both presentations with positive lower paired 95% win bounds on fresh seeds before a native port. No training branch is authorized.

## Frozen v21618 results on 12 December 2026

[Measurements and input digests](../../evidence/arch09-offers-v21618.json) · [Offline scorer](../../../experiments/silent_online/public_ppo/schema14_offers.py) · [Verification tests](../../../experiments/silent_online/public_ppo/test_schema14_offers.py)

The [protocol](#independent-offer-protocol) was recorded in commit `75821af`. Excluding 85 ARCH-08 seeds left 25 eligible offers from v21293, 17 more from v20630 and 13 from v19903, one per seed. The 28 Act 1 and 27 Act 2 menus are real observations reached by historical policies. Their original choices and receipts do not supply counterfactual outcomes. These seeds have been used in other evaluations. Reserve new seeds for any strength claim.

### Neutral start and order

The zero context and candidate gates reproduced the intact policy exactly in each CPU backend for both raw and EMA. The grid contained 55 unmodified observations, 275 reindexed presentations and 990 additional controlled edits. NumPy checked logits and value predictions. CPU Torch also checked both critic distributions, auxiliary outputs and the shared context. All four actions were legal and linked to the intended cards or skip. The largest cross-backend difference in macro value was below 0.0000021. With the test matrix active, the largest probability difference between backends was below 0.0000049.

Reversing complete candidate documents with priors left aligned logits and macro values exactly unchanged in NumPy, including both active gates. Rebuilding physical card slots and re-encoding all public records had a different effect. Each count below is the number of offers with a different first choice in at least one of the other five orders. For each offer we took the largest total variation distance from its original distribution, aligning all four actions before comparison.

| Intact player | Offers | First choice changed | Take versus skip changed | Changed without position penalty | Median / largest TV |
|---|---:|---:|---:|---:|---:|
| v21293 menus, EMA | 25 | 2 | 2 | 2 | .026 / .259 |
| v21293 menus, raw | 25 | 4 | 3 | 3 | .014 / .415 |
| All menus, EMA | 55 | 4 | 4 | 4 | .022 / .384 |
| All menus, raw | 55 | 7 | 6 | 6 | .017 / .415 |

Withdrawing position costs changed the original winner once per weight mode. The same four EMA and six of the seven raw menus still changed winners across orders. No type bonus applies to either action kind.

**Exploratory decomposition.** For each reindexed action we subtracted its direct deck score and added that same card's or skip's original direct score. The other logits and offsets were left in place. All four EMA and seven raw menus still changed first choice. No other menus did. The direct branch can move scores, but variation elsewhere is sufficient for these flips. Check indexed card records and the ordinary policy path together before attributing them to deck attention. This calculation does not identify which order, if any, is better.

### HP and deck contrasts

Use the best card in the original EMA display against skip for both weight modes. For each original state, change HP to about one quarter or 85% of the feasible maximum, whichever lies across its midpoint. Subtract the recorded enemy HP loss from max HP to define this ceiling and update the end-of-combat HP fraction when present. Independently replace the first matching plain starter with an [ARCH-08 donor](../../../experiments/silent_online/public_ppo/strategy_cases.json), Dagger Throw for Strike or Cloak and Dagger for Defend. Require equal card type, energy cost and upgrade count. All 55 menus allowed a swap. Repeat both edits together. These cells hold history fixed and may be unreachable.

Use the same untrained matrix in both gates, with independent Gaussian entries of standard deviation 0.05 from NumPy seed 34. Compare attention on the fixed card by the largest absolute weight change over deck entries. Compare the direct card-minus-skip logit margin before and after the HP edit. For a joint change require both magnitudes above 1e-5 on the original deck in every display. For sign consistency require the effect to exceed 1e-5 with the same sign in all six displays. The interaction is the HP effect after the starter swap minus the HP effect before it.

| Readout across 55 offers | Joint change | Median absolute HP effect in original order | Consistent HP sign | Consistent interaction sign |
|---|---:|---:|---:|---:|
| Full intact EMA policy | — | 1.086 | 49 | 19 |
| Full intact raw policy | — | .891 | 49 | 20 |
| Direct context gate, EMA | 46 | .066 | 51 | 35 |
| Direct context gate, raw | 45 | .055 | 49 | 37 |
| Direct zero or candidate gate, either mode | 0 | 0 | 0 | 0 |

For the 25 v21293 offers alone the joint change occurred on 22 EMA and 21 raw offers. Across all menus the active context gate changed the original first choice once in EMA and twice in raw. Six EMA and five raw first choices varied with order. The active candidate gate had seven and six order-sensitive first choices respectively. This is a perturbation test. Neither matrix was selected for its results or fitted to these examples.

The inherited output projection had L2 norm .373 EMA and .376 raw. At zero initialization every first-order gate gradient for the original card-minus-skip margin was finite and nonzero. The median gradient norm for the **difference** in that margin across HP was 3.17 EMA and 3.21 raw for context. The candidate control reached at most 0.0000018. These gradients show a path for learning. They provide no target for which card to take.

### Historical continuations

The [v10941 card pilot](../../../experiments/silent_online/public_ppo/card_branch_pilot.py) recorded 24 distinct Act 1 roots, each with three cards and skip, two sampling repeats and all four terminal outcomes per repeat. Its receipts contain an observation digest, HP, deck, relics, ordered action labels and probabilities. They omit the full encoder input. The [archive check](../../../experiments/silent_online/public_ppo/schema14_pairing.py) reproduced the recorded maximum probability exactly on 85/85 ordinary three-card offers from that version's separate EMA archive. The largest probability difference between the historical DLL and NumPy was 0.00000128 or less. No reward observation digest from that archive matched a pilot root.

The replay command uses the pilot's original actor, checkpoint, host and menu rules. It follows only the sampled prefix to the first, second or third offer according to the original seed index. It verifies the full host digest, player fields, floor, ordered physical actions and exact native probabilities before retaining the public encoder input. The offline join checks all 24 digests, the original wire bytes by hash and the historical EMA's top choice and probability vector within 0.00002 before comparing any outcomes. Outcomes, seed labels and private state never enter the prototype.

One serial, low-priority CPU host reproduced all 24 roots in 995 prefix decisions and 10.6 seconds. The largest historical probability discrepancy against NumPy was below 0.00000133. All 192 terminal branches came from the existing files. The v21618 models scored each opening offline. The **v10941 EMA** played the continuations. The two samples reuse the game seed and start paired policy sampling from the same repeat-specific RNG state for each action. They do not guarantee synchronized future game draws.

Take the original v21618 first choice only when it wins outright in all six displays. The alternative is skip for a card winner or the original best card for a skip winner. Each entry below counts individual paired repeats in the order **alternative only / first choice only / tied**. The historical split remains fixed. Raw and EMA share receipts.

| Pilot split | v21618 ranking | Stable roots | Full wins | Act 1 clears |
|---|---|---:|---:|---:|
| Discovery | EMA | 10/12 | 0 / 1 / 19 | 2 / 2 / 16 |
| Discovery | Raw | 9/12 | 0 / 1 / 17 | 2 / 2 / 14 |
| Holdout | EMA | 12/12 | 4 / 1 / 19 | 2 / 3 / 19 |
| Holdout | Raw | 12/12 | 4 / 1 / 19 | 2 / 3 / 19 |

Only index 18 met the repeated full-win loss criterion. At 45 HP on floor 2 both rankings favored Echoing Slash over skip in all orders. Taking the card lost twice and skipping won twice. Both actions cleared Act 1 both times. The EMA logit gap favoring the card ranged from 5.30 to 5.85. It stayed above 5.05 with the context perturbation and 4.96 with the candidate perturbation. Across the 24 additional menus the active context read passed the joint HP check on 21 in either mode, but neither perturbation consistently switched a stable winner to its tested alternative.

**Uncertainty.** The holdout full-win difference for alternative minus first choice was +12.5 percentage points. An exploratory 95% percentile bootstrap interval was [−8.3, +33.3] points, averaging repeats within root before resampling the 12 roots 20,000 times with seed 1409. Omitting index 18 reduced the difference to +4.5 points. The discovery estimate went the other way. Two draws on one hidden game cannot establish a card-specific error. The difference compares forced choices and does not estimate a gain from either gate. Keep this case for diagnosis. Reopen only if new paired seeds with a current continuation player show repeated, order-stable mistakes. Evaluate a fitted gate against both controls on separate seeds before considering any port.

The second check passed 13 offer and pairing tests and eight non-fitting tests from the original prototype. No model was trained, no actor library or runtime was changed and the main run remained paused.

## Original decision and budget

Test whether the [proposed query](schema14_design.md#let-the-candidate-query-the-deck-in-context) can change a direct deck read when a candidate and the deck stay fixed. Compare unchanged Schema 13, a zero-initialized context gate and an equally sized candidate-only gate. Use a small one-layer CPU model, synthetic public records and the pinned [ARCH-08 panel](../schema13/schema13-strategy.md). Run short single-threaded checks at idle priority outside timing windows. No engine, GPU, production weights, rollout or timing trial.

Require exact initial raw and EMA outputs within each CPU path, valid masks and bindings, finite nonzero gate gradients, a parameter update and a context-sensitive read beyond 1e-5. Check held-out opposite labels under candidate permutations. Treat a leak, broken binding, unstable output or failed equivalence as a blocker. If a candidate-only gate also solves the controlled task, or evidence is inconclusive, retain the baseline and investigate the control. Even a pass establishes representational capacity only. Keep the saved run and actor unchanged.

## What changed

[DeckNet](../../../experiments/silent_online/public_ppo/schema14_deck.py) accepts a Schema 13 checkpoint mapping, including an open NPZ archive. Use `DeckNet(checkpoint)` for raw or `DeckNet(checkpoint, ema=True)` for the separate EMA tensors. Both use the Schema 13 loader, including its vocabulary, shape and finiteness checks. Strict Torch reloads distinguish `context_gate` from `candidate_gate`. The constructor imports model weights only. No schema number, runtime, native library, learner or checkpoint writer changed.

The existing [collator](../../../experiments/silent_online/public_ppo/schema13_features.py) selects noncombat reward, shop, rest, card selection and map menus with a deck and at least two legal actions. The prototype rejects the separate ARCH-06 extension. It uses the public transformer and history context `h` already shared by both critics.

    q0 = LayerNorm(candidate) @ deck_q
    gate = tanh(LayerNorm(h) @ W)
    q = q0 + q0 * gate

The new matrix starts at zero. Both the attention scores and the final interaction with the weighted deck values use `q`. Keys, values, output projection, offset priors, masks, bindings, policy head and critics retain their original definitions. Set `source="candidate"` to use the normalized candidate in place of normalized context with the same parameter count.

Pass the unchanged collated tensors to the Torch model. A per-call adapter keeps the context inside one forward pass. Compact deck IDs can differ from batch rows. Torch looks up the first legal candidate of each deck, resolves its observation through the candidate references, projects once per eligible row and shares the gate across its tiles. The independent `net.infer_numpy(rows, all_values=True, trace={})` reference works on unpadded legal choices by deck. Pass a fresh dictionary to inspect attention, flat choice indices and direct additive scores by batch row.

## CPU results on 12 December 2026

All ten [tests](../../../experiments/silent_online/public_ppo/test_schema14_deck.py) passed with no skips. They used a deterministic 128-wide, four-head, one-layer model with distinct synthetic raw and EMA weights and active inherited residuals.

- Initial outputs matched Schema 13 exactly within NumPy and CPU Torch. The checks include both critic distributions and auxiliary outputs in Torch, a strict state reload and rejection of missing or malformed weights. Nonzero gates agreed between NumPy and padded and packed Torch within 1e-5 on the mixed batch. Gradients matched across the Torch layouts, including the compact pooling plan.
- The [ARCH-08 input hashes and bindings](../../evidence/strategy-encoding-v1.json) matched for 14 original panel rows and eight reindexed reward variants. On 20 fixed-deck contrasts across weight modes and presentations, a nonzero test gate changed both the focus candidate's attention and the direct margin by more than 1e-5 when changing HP or the announced second boss. Both changes were zero for the candidate-only gate. The route collision remained indistinguishable.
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

### Independent offers

Use the CPU Torch environment with pytest and NumPy outside timing windows. The [ARCH-08 prerequisites](../schema13/schema13-strategy.md#reproduce) include the certified export and v16916 slices. Also keep the main run's local `ema-eval/v{18583,19903,20630,21293}/macro-states.json` archives and `train/v21618.npz`. The [scorer](../../../experiments/silent_online/public_ppo/schema14_offers.py) pins each source, selects one thread at idle priority and only writes a new summary. The archived menus and models are local dependencies. Use a fresh output name.

```powershell
$p = 'experiments/silent_online/public_ppo'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.venv/cpu/Scripts/python.exe -B "$p/schema14_offers.py" artifacts/arch09-local.json
.venv/cpu/Scripts/python.exe -B -c "import sys; sys.path.insert(0, '$p'); import strategy_probe; strategy_probe.offline_process(); import torch, pytest; torch.set_num_threads(1); torch.set_num_interop_threads(1); sys.exit(pytest.main(['-q','-rs','-p','no:cacheprovider','$p/test_schema14_offers.py']))"
```

### Historical branch check

Use the workstation's CPython 3.14 with NumPy and psutil. Keep `artifacts/card-branches-v10941/seed-*.json`, the main run's `train/v10941.npz` and the original `artifacts/public-ppo-schema13-fp32/schema13_actor.dll`. The first command uses only the native CPU actor, certified Python source and the v10941 EMA evaluation files `macro-states.json` and `choices.json`. Run from a clean shell without policy overrides.

```powershell
$p = 'experiments/silent_online/public_ppo'
py -3.14 -B "$p/schema14_pairing.py" --check-archive
```

Only `--replay-prefixes` starts a simulator. It requires a separate authorized quiet CPU window, no active game or timing trial, the local parity4 staging host under `artifacts/public-ppo-schema11-v114-parity4-staging`, its assets and .NET dependencies. The command uses one serial host with an eight-minute cutoff checked between decisions and requires more than 11 GiB free on the output volume. Use a fresh private file outside the repository. Keep the public inputs local. Use the resulting file for subsequent offline rechecks.

```powershell
$capture = Join-Path $env:TEMP ("arch09-" + [guid]::NewGuid() + ".json")
py -3.14 -B "$p/schema14_pairing.py" --replay-prefixes $capture
if ($LASTEXITCODE) { throw "Prefix replay failed" }
.venv/cpu/Scripts/python.exe -B "$p/schema14_offers.py" artifacts/arch09-pairs-local.json --capture $capture
```

### Original small-model tests

From the repository root, use the CPU Torch environment with pytest and NumPy. The last two tests require the local v16916 public archive and certified Python helpers described in [ARCH-08](../schema13/schema13-strategy.md#reproduce). The helper reads only pinned slices. Check for skips. Use a clean shell outside timing windows.

```powershell
$p='experiments/silent_online/public_ppo'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
.venv/cpu/Scripts/python.exe -B -c "import sys; sys.path.insert(0, '$p'); import strategy_probe; strategy_probe.offline_process(); import torch, pytest; torch.set_num_threads(1); torch.set_num_interop_threads(1); sys.exit(pytest.main(['-q','-s','-rs','--tb=short','-p','no:cacheprovider','$p/test_schema14_deck.py']))"
```
