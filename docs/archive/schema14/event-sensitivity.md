# EVENT-01 · Frozen EMA event sensitivity

Run from the root with STS2_S14_NATIVE_BF16 unset and the CPU environment.

```powershell
.venv/cpu/Scripts/python.exe -B scripts/archive/schema14/event_sensitivity.py artifacts/event-sensitivity.csv
```

[Results](../../evidence/event-sensitivity.csv) contain probabilities in [0,1] from FP32 native EMA logits, one row per constructed menu. The [runner](../../../scripts/archive/schema14/event_sensitivity.py) checks archive integrity and option availability. Three archived models each scored 262 menu variants and 18 synthetic cost controls. These are matched inputs, not independent episodes, measured win rates or predictions of the optimal choice. No main training changes. See the [input audit](../../evidence/event-inputs-v29600.md).

## Design

The isolated combat-v2 host supplied event templates, actual card rows and a Neutralize upgrade through Consume. Observations use fixed contexts without route memory, Act 1 floor 8 or Hive floor 24 without a boss for Ranwid. Inventories and decks are synthetic. Each deck uses four Strikes, four Defends, Neutralize and Survivor plus three slots. Cheap starts with Backflip, Dagger Throw and Deadly Poison. Replace the first N slots in order with Dash, Leg Sweep, Predator (two), Wraith Form, Nightmare, Bullet Time (three), or Noxious Fumes, Footwork, Accelerant (power). These swaps change card identity too. Separate cost controls change only the current cost feature on the first N cheap cards at full HP, keeping previews fixed. These impossible inputs measure direct feature sensitivity only.

The two Act 1 inventories contain Ring of the Snake and Anchor, with or without five extra relics. The large inventory is a stress test. Sapphire Seed varies 10/40/65/70 HP and Neutralize upgrade status. Wood Carvings varies the ten decks at 50 HP. Morphic Grove varies gold at 50 HP. The deployed v0.114 MorphicGrove.IsAllowed requires 100 gold and two transformable cards. Exclude 0 and 50 from gameplay interpretation. Ranwid crosses three decks, six offered relics and four offered potions. The host confirmed each item separately. Inventory stays fixed within each potion pair (Flex/Fairy or Weak/Energy), with all six relics plus the starter. Compare offers within pairs.

## Findings

All three versions chose Consume 160/160, Torus 20/20 and Loner 10/10 by argmax, excluding the cost controls. At v29440 Plant rose with full versus 10 HP in 35/40 pairs and with Neutralize already upgraded in 57/80 pairs, peaking at 4.315%. Snake peaked at 3.547%. Raising all three cost fields from 1 to 3 moved Snake from 0.01977% to 0.02108%. Group stayed below 2.86%. Ranwid favored relic 61, 63 and 65 times out of 72 at v28836, v29184 and v29440. With three powers and Flex offered at v29440, changing the sacrifice from Anchor to Kunai moved relic probability from 7.97% to 94.25%. Sensitivity does not establish correct valuation. Matched outcome comparisons on natural states would be needed before considering an intervention.
