# Optional Schema 13 potion choices

Run the following in PowerShell 7 from the repository root. Choose a new output directory for each build. The builder copies sources and assets from the parity4 RAM runtime, builds a separate Release host and records the output hashes. It leaves the base runtime unchanged.

```powershell
$p = 'experiments/silent_online/public_ppo'
& "$p/patch-v0114/build-potion-choices.ps1" -Output artifacts/potion-choices-s13-lab
$env:PYTHONPATH = $p
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path artifacts/potion-choices-s13-lab).Path
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_POTION_CHOICES = '1'
$env:DOTNET_TieredCompilation = '0'
py -3.14 -m pytest "$p/test_potion_choices.py" "$p/test_eval_route.py" -q
```

Set the flags before starting any processes. Check that the selected runtime's manifest contains `"potion_choices": 1`. The unmodified base host can only provide the extra out-of-combat uses. The replacement prompt requires the patched host. Leave the feature disabled for ordinary training. Use an isolated output directory for any training experiment since a new prompt changes replay histories.

## What changes

- Map, rest, event and ordinary post-combat reward menus can offer potions that the engine marks usable without an enemy target. Combat, shop, nested event rewards and pending selectors keep their own rules. A usable potion stays optional. The free-slot shop discard mask is unchanged.
- For a full belt, the combat reward queue can pause before card rewards to offer keeping the belt or replacing one discardable potion. The host checks availability and procurement rules again at selection time, calls the game's discard and reward methods, then resumes. With a free slot, the original automatic collection remains in place.
- The temporary prompt uses the existing `event_choice` wire with no event identity. Every option encodes the ID of the potion that would be lost. `POTION_KEEP` carries the offered potion ID. `POTION_REPLACE` carries an owned potion ID and physical slot. Spending a potion while this prompt is open is excluded. Map telemetry reports the non-route probability separately without rescaling each path.

## Validation and limits

In the controlled `SWAP-POTION-1` test the host offered Ship in a Bottle against Fruit Juice and Energy Potion. The native v16916 EMA actor assigned distinct logits to all three options even with the action priors zeroed. Tests execute keeping both potions and replacing either slot, then verify the next card reward. Separate cases exercise Fruit Juice in four menus, the shop mask, automatic collection and disabled behavior.

This covers the standard post-combat reward queue. Other sources such as events or relics that grant potions directly do not pass through this queue. The original model has no training on the replacement prompt. Its logits demonstrate distinguishable inputs only. Measure strength and throughput separately before considering a rollout. No replay or compatibility claim is made for older PIMC hosts without this patch.
