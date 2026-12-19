# Silent A10 reward choices in Phase 3

**Test Tactician after a discard source, then Burst after a poison skill.** Both are available in normal runs the policy already plays. A controlled comparison can change one decision at an existing skip. A Shiv test has fewer natural openings because the policy rarely chooses its enabling cards.

On greedy EMA v28836, 36 distinct runs skipped at least one of Tactician or Reflex after an earlier discard source, or Burst after an earlier poison skill. **16 of those 36 lost and 20 won.** Those 16 are 16.8% of the 95 losses in the panel. This measures the reach of a test. Any intervention can also lose existing wins. Use all qualifying runs without selecting on outcome.

## Where the policy consistently passes

Each model cell gives picks/offers from comparable three-card rewards in the same 192-seed panel. The human column uses the same patch and filters. The last two columns concern v28836. "Skip" counts runs where the policy declined the entire menu at least once. The losses among those runs are in parentheses.

| Offered after earlier reward | v28288 | v28544 | v28836 | Human | Mean actor probability | Skip runs (losses) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tactician after discard | 0/15 | 0/17 | 0/24 | 147/341 | 0.56% | 14 (10) |
| Burst after poison skill | 0/23 | 0/28 | 0/34 | 59/126 | 0.31% | 19 (7) |
| Reflex after discard | 0/10 | 0/16 | 0/21 | 126/397 | 0.86% | 13 (6) |
| Accuracy after Shiv source | 0/17 | 0/11 | 0/10 | 279/408 | 0.04% | 4 (4) |
| Blade Dance after Afterimage | 0/17 | 0/17 | 0/25 | 39/193 | 2.15% | 13 (4) |
| Bubble Bubble after Snakebite | 28/31 | 35/37 | 25/27 | 112/181 | 82.83% | 0 (0) |

Human preferences vary with the prior pick. For example, Tactician was taken on 43.1% of offers with the discard marker and 18.3% without it. Burst was taken on 46.8% with the poison marker and 24.8% without it. To reduce compositional differences, group each card's offers by act, room type, upgrade flag and the relevant prior marker. In cells with at least ten qualifying human offers, the human pick rates applied to v28836 opportunities correspond to 7.9 Tactician picks out of 21, 11.4 Burst picks out of 26 and 6.1 Reflex picks out of 21. Greedy chose zero in each case.

The mean probabilities are the model's softmax probabilities along greedy trajectories. Several are under 1%. A sampled player visits different states. The aggregate macro critic contrasts for adding an unupgraded copy were also negative at v28836, at −0.200 for Tactician, −0.418 for Burst and −0.293 for Reflex in return units. Those contrasts are averaged over sampled macro states and do not condition on the prior reward.

## Wider screen

All greedy reward menus before exclusions showed large, recurring differences. Counts below include events, alternative rewards and other menu sizes. The last column compares the restricted, standardized sample against human rates with at least ten offers per act, room and upgrade cell.

| Card | v28288 | v28544 | v28836 | v28836 comparable picks / human-rate expectation (offers) |
| --- | ---: | ---: | ---: | ---: |
| Prepared | 23/291 | 29/281 | 35/288 | 33 / 120.5 (275) |
| Leading Strike | 2/285 | 0/310 | 2/319 | 2 / 82.8 (304) |
| Piercing Wail | 39/283 | 61/299 | 49/314 | 48 / 117.7 (301) |
| Blade Dance | 1/254 | 1/261 | 1/276 | 1 / 68.2 (269) |
| Well-Laid Plans | 2/59 | 2/47 | 3/47 | 3 / 21.0 (46) |
| Noxious Fumes | 119/122 | 117/121 | 119/122 | 100 / 57.1 (102) |

These are preference differences. An efficient poison strategy could rationally reject many Shiv cards. The separate v0.111.0 human offer study had no card with Holm-adjusted p below 0.05. The earlier pooled v0.114/115 human interaction study likewise reported no primary discovery at 5% false discovery rate. No card bonus, curriculum reweighting, or win lift follows from these counts.

## Reproduction and limits

Run `python -B scripts/silent_card_audit.py 28288 28544 28836` from the Helmer repository and `python -m pytest scripts/silent_card_audit_test.py -q`. This reads existing reports and emits aggregate JSON to stdout. It requires the private prefiltered `artifacts/human-synergy-analysis/114.gz` (SHA-256 `ff421d7d577b7846f83940931ce254dbff8c8e82fef49e4667e02a78907b1379`), its companion `cards.json` for Silent membership, and greedy route and summary exports under `artifacts/public-ppo-schema14-v114-main`. The two historical checks above used `data/v0.111.0/silent-a10/sts2-fun-causal.json` and `artifacts/human-synergy-analysis/summary.md` separately.

- Validated 3,617 deduplicated HUM-01 games in v0.114.0, including abandoned games, with 34,417 eligible menus. Matched route-level offer totals, pick totals and terminal wins against all three EMA summaries. Eligible menus numbered 3,209, 3,245 and 3,361 respectively.
- Require three distinct Silent cards in a monster, elite or boss room. The human log must record at most one pick matching gains. The model menu must offer three cards plus skip. Earlier qualifying picks are proxies for deck state. Shops, transformations, removals and other acquisition channels can change the actual deck.
- Discard markers are Calculated Gamble, Tools of the Trade, Prepared, Acrobatics or Dagger Throw. Poison markers are Deadly Poison, Bouncing Flask or Bubble Bubble. Shiv markers are Blade Dance, Leading Strike, Cloak and Dagger or Infinite Blades. Counts overlap across markers. Repeated checkpoints reuse seeds and give dependent observations. The analysis is exploratory. Player skill, alternatives, relics, deck, HP and route can confound the comparison.

For a separate causal test, freeze the policy and verify the prerequisite card in the actual deck at the first qualifying skipped reward per game. Compare skip against taking the target with the same opening, game randomness and continuation policy. Track downstream wins gained and lost, HP, potions and whether the target was actually played or discarded. Confirm on new seeds before changing training. The small number of observed skips is suitable for a pilot.
