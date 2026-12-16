# PIMC-05 encounter diagnostics

[First offline report](../../evidence/pimc-encounter-stats.csv) · [Analyzer](../../../scripts/archive/pimc/pimc_encounter_stats.py) · [Synthetic checks](../../../scripts/archive/pimc/test_pimc_encounter_stats.py)

## First sample, 13 December 2026

To bound reads during RL-01, take the first 32 TIME1129_EVAL seeds (0 through 31) of 192 from each completed Schema 13 sampled EMA evaluation. All selected receipts were terminal. Both protocols match after excluding checkpoint path and digest. The same 32 runs by seed supply 450 observed fight entries at v22293 and 492 at v24596. None lack group ID, entry HP, death flag, HP loss or attributable potion count. These are natural trajectories under frozen weights. No fixed-state reruns or practice fights enter this sample. The choices export does not supply restorable state IDs, full entry inventories or counterfactual outcomes.

| Group | EMA | Seeds exposed / 32 | Entry HP | Deaths (Wilson 95%) | HP lost | Potions used |
|---|---|---:|---:|---:|---:|---:|
| Act 1 Vantom | v22293 | 10 | 54.7 | 2/10 (6–51%) | 30.3 | 0.80 |
| Act 1 Vantom | v24596 | 10 | 47.4 | 1/10 (2–40%) | 29.5 | 0.70 |
| Act 2 triple Exoskeleton | v22293 | 16 | 61.9 | 0/16 (0–19%) | 5.75 | 0.19 |
| Act 2 triple Exoskeleton | v24596 | 17 | 60.7 | 0/17 (0–18%) | 3.71 | 0.12 |

Vantom mortality changed by −10 percentage points (paired standard error 17.3 points), with entry HP down 7.3. Triple Exoskeleton loss changed by −2.04 HP (SE 1.55). Route, survival, deck, potion availability and entry HP can all change between checkpoints. Two small samples cannot establish a learning effect or identify a search benefit. No group ranking or multiple-testing claim.

## Reproduce from local exports

Run from the repository root in an available CPU window. Python standard library only. Omit the limit for complete panels when resources permit. Pass directories in chronological order. The limited reader expects the evaluator's two-space JSON layout and checks the exact seed set.

~~~powershell
$base = 'artifacts/public-ppo-schema13-v114-main/ema-eval'
py -3.14 -B scripts/pimc_encounter_stats.py "$base/v22293" "$base/v24596" --limit 32 --output docs/evidence/pimc-encounter-stats.csv
py -3.14 -B scripts/test_pimc_encounter_stats.py
~~~

The reader joins choices.json with receipts.json and eval-protocol.json. It preserves the recorded ID (often the sorted visible enemy multiset with multiplicity), act and room. Missing IDs use UNKNOWN. The evaluator observes the first combat decision and first post-combat HP, sets death HP to zero and clips net loss at zero. Healing can mask damage. Combat uses include recorded automatic Fairy triggers and exclude discards. Join by seed, act, floor and room type. Repeated rooms with positive use have ambiguous attribution. Missing logs or unmatched combat uses invalidate the seed's potion counts. An empty complete log means zero.

## Other saved panels

A JSON file argument accepts this normalized format. Use a separate source for each sampling mechanism. The limit applies only to EMA directories.

~~~json
{"source":"frozen","label":"v1","design":"panel-A-policy-sample",
 "seeds":{"s1":[{"state":"entry-1","act":1,"room_type":"Boss","id":"MONSTER.VANTOM",
 "start_hp":45,"died":false,"hp_loss":13,"potions":1}],"s2":[]}}
~~~

Use natural for ordinary runs, frozen for repeated fixed entries and practice for selected training replays. Preserve every sampled seed including zero encounters. Assign all correlated continuations to their original seed, use one state key per distinct entry within seed and one row per attempt. Supply null for unavailable measures. The caller must ensure a common design identifier covers selection, host, arm and any fixed panel manifest. Analyze incompatible arms separately. Practice selection on previous death or large loss biases absolute risk. Frozen and practice prevalence describes only the supplied panel.

## Reading the CSV

- Seeds are the assumed independent clusters. Exposed counts distinct seeds with the group. Seen is exposed divided by all seeds. States count distinct seed and entry pairs (EMA uses encounter ordinal). Trials count attempts. Repeated entries within one run can be correlated.
- For each outcome, average observed trials within entry, then weight observed entries equally. Suffixes missing, states and seeds count missing attempts, usable entries and contributing clusters. Blanks mean unavailable. Death and seen are fractions.
- SE uses the seed-cluster ratio linearization. For each seed subtract the overall mean times its contributing entry count from its entry sum and divide by the total entry count. Sum squared residuals across all N seeds, multiply by N/(N−1) and take the square root. Require two contributing seeds. Delta is current minus preceding same-source panel on identical seed universes and designs. Delta SE uses paired residual differences including zero contributions. Conditional comparisons allow different exposed subsets. Disappearing groups have zero prevalence and undefined conditional outcomes.
- Small samples and constant outcomes make these SEs unreliable, especially zero SE. Death bounds use Wilson 95% only for one complete attempt per exposed seed. Repeated trials receive no binomial interval.

## Pilot suggestion for PIMC-06

PIMC-06 owns selection and the manifest. For a timing pilot, predeclare one Act 1 boss, one Act 2 multi-enemy normal fight and one Act 3 elite from distinct new seeds outside diagnostic and evaluation panels. Fix seed order and a scan cap in advance. Take the first eligible entry per stratum using only public first-decision metadata, record entry HP and belt, and freeze IDs before any continuation. Keep empty strata and failures visible. Never filter on damage, death, potion use, search disagreement or elapsed search time. Keep timing seeds separate from confirmatory estimates. No pilot states were collected here.
