# Silent A10 • Where the greedy runs end

**First test to run** — Start at the first Act 3 boss and score the entire two-boss chain. At v28836, 60 of 95 losses came at these bosses. Of the 40 second-boss deaths, 30 followed a first fight that cost at least 25 HP and 35 entered with no potion. A rule that hoards potions could simply shift losses to boss one. Measure chain wins from the original opening and count all first-boss deaths.

## Recent greedy EMA panels

Each row uses the same 192 development seeds. A player must have reached a playable boss fight to enter its denominator. The first-boss cost is the net change between the start and end of combat, including any healing. The 25-HP threshold comes from the existing Omarchy high-loss replay protocol.

| EMA | Run wins | Died before bosses | Died at boss one | Died at boss two | Deaths by opponent across both fights |
|---|---:|---:|---:|---:|---|
| v28288 | 92 | 52 | 17 | 31 | Test Subject 26, Aeonglass 13, Queen 9 |
| v28544 | 91 | 42 | 26 | 33 | Test Subject 25, Aeonglass 24, Queen 10 |
| v28836 | 97 | 35 | 20 | 40 | Test Subject 29, Aeonglass 19, Queen 12 |

| Wins from second-boss entry | v28288 | v28544 | v28836 |
|---|---:|---:|---:|
| First boss cost under 25 HP | 64/73 | 66/79 | 65/75 |
| First boss cost at least 25 HP | 28/50 | 25/45 | 32/62 |
| Entered with at least one potion | 52/56 | 56/62 | 54/59 |
| Entered with an empty belt | 40/67 | 35/62 | 43/78 |

For v28836 the win rates after low and high first-boss costs were 86.7% (95% Wilson interval 77.2–92.6%) and 51.6% (39.4–63.6%). Median starting HP at boss one was 78 in eventual wins and 76 in second-boss deaths. By boss two these medians were 62 and 37.5. We used combat start HP because 53 of the 137 second fights began at a different HP than the intervening map receipt. The belt is the inventory at transition and was checked against the first inventory in the new room. It does not measure explicit potion uses.

**Matched comparison.** On the 102 seeds where both v28288 and v28836 reached boss two, boss order was identical. There were 13 gained and 15 lost wins. Of these 28 discordant pairs, the winning version entered boss two healthier 25 times, tied once and had less HP twice. It lost less health to boss one 21 times and carried more potions 12 times (15 ties). In the v28544 versus v28836 comparison the winner entered healthier in 22 of 32 discordant pairs. Deck quality, relics, incoming resources and route could all change between versions. These are associations.

**Order matters for selecting a test.** At v28836, Test Subject as the second boss caused 19 deaths in 44 visits. Queen → Test Subject won 12/26 versus 13/18 for Aeonglass → Test Subject. The other orders won 12/20 (Queen → Aeonglass), 24/28 (Test Subject → Aeonglass), 17/20 (Test Subject → Queen) and 19/25 (Aeonglass → Queen). For Queen → Test Subject earlier panels won 17/25 and 16/23. Stratify by all six orders to guard against fitting one small group.

## What the actual solver replays support

v25664 is the most recent **completed local solver panel**. It predates the 40M EMA and gap-v4. Of 115 greedy losses, five diverged during capture and six more were excluded during replay. The remaining 104 distinct openings have a matched greedy loss, one privileged solver result and five sampled attempts. No failed check counts as a defeat.

| Fatal openings | Count | Both rescued | Solver alone | Sampled alone | Neither rescued | Median HP | Empty belt |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 104 | 42 | 20 | 2 | 40 | 46.5 | 31 |
| Act 2 bosses | 11 | 9 | 2 | 0 | 0 | 48 | 3 |
| Act 3 first boss | 28 | 7 | 11 | 0 | 10 | 73 | 5 |
| Act 3 second boss | 34 | 11 | 4 | 0 | 19 | 34.5 | 15 |
| Test Subject, either position | 27 | 4 | 7 | 0 | 16 | 66 | 10 |
| Aeonglass, either position | 24 | 10 | 6 | 0 | 8 | 44 | 5 |

Rows overlap. Sampled means any success among five attempts. Individual samples won 92/520 fights. The solver survived 62/104 (59.6%, 95% Wilson interval 50.0–68.5%). At least one public-policy sample survived 44/104 (42.3%, 33.3–51.9%). Restricting to the 100 captures with identical full-run step counts leaves 60 solver rescues and 43 best-of-five rescues. A fight rescue alone gives no estimate of full-run win gain. Solver failure cannot establish a deckbuilding error. The solver has access to hidden information.

- **Resource signal.** All 19 unrecovered second-boss cases followed a recorded first-boss win costing at least 25 HP. Of 27 such cases the solver rescued eight and sampling rescued four. The other seven had no high-cost first-boss record and all seven were rescued by both. Prior costly wins were joined by seed and verified against the action prefix. The same 192 seeds produced 40 especially costly wins across 37 runs for the separate HP test. The solver finished 32.95 HP higher on average with one death counted at zero HP. Best-of-five finished 19.2 HP higher. Selection on extreme losses inflates the apparent upside.
- **Tactical signal.** Among Test Subject losses below half HP the solver rescued 1/9 and sampled rescued 0/9. At or above half HP these became 10/18 and 4/18. Aeonglass showed more public-policy headroom. All 11 tested Act 2 boss losses had a solver rescue, including nine sampled rescues. Treat these small groups as priorities for independent checks.

## Decision and reproduction

Freeze one modern EMA. Compare greedy against a bounded public-information tactical challenger applied only on boss one, with a second arm applied only on boss two. Preserve the same initial deck, RNG, relics and potions, play the other fight greedily, and retain every first-boss death. Use independent held-out seeds for confirmation. Report paired chain wins and first-boss survival, then HP and potion counts on shared second-boss entries. Include a smaller Act 2 tactical check. Keep these evaluation openings out of training. v28836 is only four updates beyond the v28832 change and cannot establish the effect of gap-v4.

The aggregate JSON was regenerated with the offline audit below. Pass a run root or a directory containing paired reports, greedy summaries and compact boss-visit exports. The Omarchy state directory supplies the completed solver, capture and high-cost replay receipts. Omit the last two arguments to run the boss analysis alone.

```bash
python scripts/solver_loss_audit.py --panels "$PANELS" --versions 28288 28544 28836 \
  --state "$HOME/.local/state/omarchy-curriculum" --solver-version 25664
python -m pytest scripts/solver_loss_audit_test.py -q
```
