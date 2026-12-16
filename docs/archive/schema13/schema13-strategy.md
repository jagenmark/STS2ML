# ARCH-08 · Strategic preferences on fixed public decisions

The [offline probe](../../../experiments/silent_online/public_ppo/strategy_probe.py) compares how a frozen Schema 13 policy responds to one public change at a time. A preference shift can be useful, harmful or irrelevant. No case has a correct-action label. Judge playing strength with [matched continuations and fresh games](../../evaluation.md).

## Measured on 12 December 2026

The [encoding report](../../evidence/strategy-encoding-v1.json) covers four archived decisions and ten synthetic variants. All three four-cell cases produced four distinct inputs each. The two maps in the collision control produced identical inputs even though the relative cost of reaching a first elite changed. The menu, its bindings, candidate documents and base offsets stayed fixed within each case. The [tests](../../../experiments/silent_online/public_ppo/test_strategy_probe.py) exercise scoring and checkpoint comparisons with a small untrained network in memory.

The [historical comparison](schema13-strategy-history.md) scores this panel and 113 other unchanged menus with raw and EMA weights from eight checkpoints. It includes a [compact report](../../evidence/strategy-history-v21618.json) for later regression checks.

## Cases and limitations

Each grid uses an archived base, a change to X alone, a change to Y alone and both changes together. The contrast is the first action's logit minus the second's. Positive values favor the first action.

| Case | Decision and contrast | X | Y |
| --- | --- | --- | --- |
| finisher | Act 1, floor 9. Finisher versus skip | Replace one Defend with Cloak and Dagger, a source of Shivs | HP 55 → 14 |
| reflex | Act 2, floor 7. Reflex versus skip | Replace one Strike with Dagger Throw, a discard source | HP 4 → 32 |
| approach | Act 3, floor 11. Shop versus Elite | Exchange Dexterity Potion for Strength Potion in the same slot | Keep Queen first and change the announced second boss from Test Subject to Aeonglass |
| route | Act 1, floor 5. Unknown versus Monster | Swap future Unknown (7,5) and Monster (11,6), in row and column order | Pair only |

The two draft probes preserve deck size, replaced card type, energy cost and upgrade count. A card replacement also changes other effects. Dagger Throw draws and deals damage, and appears in the offer. Each contrast describes one menu. A stronger preference for Reflex cannot establish that the policy understands discard in general. The HP change keeps the exported end-of-combat HP fraction consistent. It does not reconstruct the preceding fight.

The approach case tests routing with a different potion and future boss. It does not test using a potion or fighting a boss. Both boss orders occur in the archive. The potion donors have the same physical index and usability. The collision control follows [ARCH-01](schema13-followup-v17664.md). The minimum counts of visible Monster rooms on paths to a first elite change from [0, 2] to [1, 2]. Unknown rooms do not count as guaranteed fights. The changed rooms lie beyond the immediate choices and preserve the shop-block rule.

The [fixture builder](../../../experiments/silent_online/public_ppo/strategy_cases.py) reads seven SHA-256-pinned JSON slices from one local archive. It takes only the public state, excluding seed, archived value and sampling fields. It preserves observed commands, other resources and public odds. Donor cards and potions are complete public records. The certified Python bridge enumerates the legal menu from each state. These menus have no reward alternatives or optional potion rules. The production encoder validates physical slots and the probe checks reward links, action roles and stable bindings. Synthetic variants satisfy these checks. Their complete histories and map generator reachability have not been verified. No hidden draw order, future rolls, save state or engine execution is used.

## Reproduce

Use Python 3.14 with NumPy from the repository root. The [slice manifest](../../../experiments/silent_online/public_ppo/strategy_cases.json) requires the original bytes of `artifacts/public-ppo-schema13-v114-main/ema-eval/v16916/macro-states.json`. Use `--archive PATH` for another copy of the same file. The certified Python export must already exist at `artifacts/public-ppo-source-9fa35b1986a8e689bbd4b1040bb30c621738a9be/src`. Both dependencies are local only. There is no automatic extraction or host launch.

The CLI requests idle priority on Windows and one BLAS thread. It selects the v0.114 vocabulary through the patch source directory, the Python encoder and NumPy inference. It sets commit Smith for its process and rejects other active policy experiments. Use a clean shell and respect [workstation constraints](../../../AGENTS.md#safety-rules).

```powershell
$p = 'experiments/silent_online/public_ppo'
py -3.14 -B "$p/strategy_probe.py"
py -3.14 -B -c "import sys; sys.path.insert(0, '$p'); import strategy_probe as p; p.offline_process(); import pytest; sys.exit(pytest.main(['-q','-rs','-p','no:cacheprovider','$p/test_strategy_probe.py']))"
```

With no checkpoint the CLI prints the encoding report. Check for skipped local tests. The reference test compares all original and rotated input digests. Review any changed digest before versioning the panel. Keep earlier evidence.

For a later comparison, use available frozen Schema 13 policy NPZ files with the same vocabulary and compatible menu protocol. Verify the protocol separately. This example assumes both files are retained locally. Choose a new output file. Omit `--output` to print JSON instead.

```powershell
$train = 'artifacts/public-ppo-schema13-v114-main/train'
py -3.14 -B "$p/strategy_probe.py" --weights both `
  --checkpoint "earlier=$train/v19903.npz" --checkpoint "paused=$train/v21618.npz" `
  --output artifacts/arch08-comparison.json
```

## Reading a comparison

- The first checkpoint is the baseline. Each later raw model is compared with baseline raw, and each EMA with baseline EMA. Select `--weights raw` or `--weights ema` for a single mode. Reports include checkpoint digests, prior scales, input digests and semantic action bindings. All per-action arrays follow the recorded binding order.
- `learned_margin` removes priors. `policy_margin` and `policy_p` include checkpoint-bound offsets, defaulting to the original scales when absent. All these actions have zero type bonus. Probabilities use temperature one. `macro_value` is predicted continuation reward. It is not a win probability.
- `effects.x` and `effects.y` subtract the base. The interaction equals `xy - y - x + base`. For example, margins of 1, 4, 3 and 5 in base, X, Y and XY order give an interaction of −1. The X effect fell from 3 to 2 when Y changed.
- `without_deck_margin` zeros only the direct deck output. The transformer still sees deck summaries and contextualized offers. The direct branch should have zero interaction with Y within FP32 tolerance. A state-dependent query would change access to existing information. Check whether the full model already shows useful interactions before proposing that experiment.
- The row-order control reverses complete candidate documents with priors disabled and restores the original order. Separately, reward rotation changes displayed positions and indices together, rebuilds legal bindings, then aligns by unique card ID. Inspect `index_tv`, `index_margin_shift` and `index_value_shift` for sensitivity to that presentation change. The rotation and row reversal answer different questions.
- `comparisons` records total variation, top changes, value changes, effect deltas and sign reversals. The 1e-5 tolerance excludes numerical noise in sign checks. It is not a threshold for strategic harm. Repeat a suspected regression on independent natural menus and check matched outcomes. Keep [prior withdrawal](action-priors.md) and [the boss crossover](schema13-boss-crossover.md) separate.
