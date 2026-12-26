# EVENT-02 · Ranwid offers and paired outcomes

Frozen v29440 EMA, CPU FP32, one thread per script. [Grid](../../evidence/ranwid-grid.csv) and [paired results](../../evidence/ranwid-branches.csv). No learner changes.

## Eligibility correction

The deployed combat-v2 v0.114 game assembly checks RanwidTheElder.IsAllowed before normal selection. It requires Act 2 or later, at least 100 gold, a tradable relic and a potion per player. Direct enter_room bypassed this check. The free relic at zero gold is a fixture artifact. Exclude the 432 rows below 100 gold from gameplay interpretation. Among 1,296 remaining constructed menus, changing gold flipped the top choice in 6/192 sweeps and the offered potion in 57/576 pairs. Snecko Skull trade probability averaged 52.39% without poison and 88.11% with poison across the 48 matched pairs, higher with poison in all 48. This does not establish memorization or a win penalty.

## Offer sensitivity

The [grid runner](../../../scripts/archive/schema14/ranwid_grid.py) uses the [EVENT-01](event-sensitivity.md) setup with 50/70 HP, fixed synthetic Hive floor 24, no route memory and seven relics. The 48 overlapping menus exactly reproduced their earlier relic probabilities. All 1,728 menus cross four decks, six sacrifices, eight potions and nine gold levels. Probability columns are softmax fractions. These are balanced probes, not natural frequencies. The host set_player checks at 0, 50, 99, 100, 150, 180, 250, 500 and 999 gold returned a relic and deducted up to 100 gold when paying. Scoring varies the public balance and offered item fields. Keep inventories fixed within Flex/Fairy, Weak/Energy, Block/Fire and Poison/Strength pairs. Between pairs both held potions also change.

Changing only the potion offered flipped 87/864 paired argmax decisions. Varying gold flipped 12/192 menus somewhere in the sweep, only six from 100 upward. On the original power deck with 180 gold, Anchor trade probability changed from 7.97% with Flex to 81.43% with Fairy. The original observation does not imply a fixed relic ranking.

The matched decks swap Backflip, Leg Sweep and Footwork for Deadly Poison, Bouncing Flask and Noxious Fumes at the same costs and card types. Snecko Skull trade probability rose in 72/72 pairs, averaging 50.73% versus 86.94%. The overall appetite for trading any relic also increased from 61.72% to 89.27%. Card identity and effects change together. In the archived greedy report, the separate Act 2 inventory addition estimate was +0.438 for Snecko Skull and +0.304 for Anchor across 14 eligible states each. These [critic contrasts](../../../experiments/silent_online/public_ppo/schema14_valuation.py) are neither win probabilities nor direct event preferences.

## Paired continuations

The [branch runner](../../../scripts/archive/schema14/ranwid_branches.py) reproduced all 15 v29440 greedy Ranwid visits from the original seeds. Each original terminal receipt matched exactly. Replaying a verified prefix rebuilt the same event menu for each alternative. Only that choice was forced, followed by greedy play to termination. All three choices yielded the same first relic on each seed. Relic payment yielded one additional relic. Later randomness and policy decisions can diverge.

Wins were 8/15 relic, 8/15 potion, 6/15 gold. Only seeds 42, 90 and 172 changed win status across the three choices. Neither Anchor nor Snecko Skull was offered as payment. This small panel cannot establish equivalence or determine the cost of sacrificing Snecko Skull.

Run from the root with STS2_S14_NATIVE_BF16 unset in a CPU window. The branch output directory supports resuming completed seeds. Use a fresh path for independent replication.

```powershell
.venv/cpu/Scripts/python.exe -B scripts/archive/schema14/ranwid_grid.py artifacts/ranwid-grid.csv
.venv/cpu/Scripts/python.exe -B scripts/archive/schema14/ranwid_branches.py artifacts/ranwid-v29440-branches
```
