# ARCH-08 · Strategy before and after the pause

**Test route choice first in any future study beyond Smith.** At the
same 37 junctions the mean probability of choosing an Elite fell from
13.14% to 4.23% and returned to 14.12% and 13.82% in the two private
continuations. Only this decision passed the [fixed comparison
plan](#fixed-comparison-plan) from `0807c9e`. Eight junctions account
for most of the movement. Both players also moved back toward buying
cards and away from potions and relics, an exploratory finding.

Close the offline comparison. Leave rewards, training and policy options
unchanged. The [separate game comparison](schema13-ppo-start.md) measures
strength. These probabilities cannot tell us whether any particular route
won a game. The two continuations share an initial state and seed stream.

[Paired data and summaries](../../evidence/strategy-recovery-v21618.json) ·
[Scorer](../../../scripts/archive/schema13/strategy_recovery_inputs.py) ·
[Analysis](../../../scripts/archive/schema13/strategy_recovery.py) · [Reproduction](#reproduction)

## What changed on identical menus

Each column uses the same public positions. A continues ordinary PPO.
B uses the [alternative clipping reference](schema13-ppo-strength.md).
All probabilities below use the smoothed policy (EMA), temperature one
and the original fixed offsets unless specified. Each eligible menu
counts once. The seed counts overlap across rows.

| Next action | Menus / seeds | v19903 | v21618 | A v22293 | B v22290 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Skip a reward in Act 1 or 2, including bosses | 231 / 133 | 32.81% | 34.27% | 34.63% | 40.35% |
| Open removal when legal | 134 / 93 | 24.60% | 20.82% | 29.56% | 22.33% |
| Buy an item with at least one legal purchase | 287 / 139 | 64.19% | 65.75% | 60.48% | 63.38% |
| Choose Elite with another room type available | 37 / 36 | 13.14% | 4.23% | 14.12% | 13.82% |

Paired changes in percentage points use unrounded probabilities.
Brackets give approximate simultaneous 95% bootstrap bands across all
12 changes. The common half-width is 7.79 points. Resampling measures
variation across the 182 archived seeds, conditional on these players
and selected positions. It cannot measure variation across training runs.

| Decision | v21618 minus v19903 | A minus v21618 | B minus v21618 |
| --- | ---: | ---: | ---: |
| Early skip | +1.46 [−6.33, +9.25] | +0.36 [−7.43, +8.15] | +6.09 [−1.70, +13.87] |
| Open removal | −3.77 [−11.56, +4.02] | +8.74 [+0.95, +16.52] | +1.51 [−6.28, +9.30] |
| Buy any item | +1.55 [−6.24, +9.34] | −5.27 [−13.06, +2.52] | −2.37 [−10.16, +5.42] |
| Choose Elite | −8.90 [−16.69, −1.11] | +9.88 [+2.10, +17.67] | +9.59 [+1.80, +17.37] |

### Routes

The Elite preference fluctuated. On the same junctions it was 8.93% at
v18583, 13.14% at v19903, 7.73% at v20630, 6.94% at v21293 and 3.49%
at v21504. It had risen to 15.21% in A and 19.93% in B by v22016. These
are decisions only. The report includes no v22016 win evaluation.

- Only 8 of 37 junctions moved down and back up by at least three points
  on all three comparisons. These eight accounted for 82%, 80% and 90%
  of the net movement. Median changes were −0.03, +0.32 and +0.19
  points. Omitting one seed at a time kept the means within [−9.41, −7.09],
  [+8.04, +10.31] and [+7.67, +10.12].
- The 16 middle-HP junctions moved −7.80, +7.59 and +9.83 points.
  The 20 high-HP junctions moved −10.19, +12.22 and +9.88. There was
  only one low-HP junction. The pattern includes Acts 2 and 3, with a
  much smaller rebound in B in Act 3. An Act 1 reward change is unwarranted.
- Where both Elite and Monster were available (17 junctions), mean Elite
  probability was 24.89%, 8.64%, 23.14% and 23.23%. Across all 68 mixed
  junctions offering Monster, its probability was 23.23%, 28.22%, 23.52%
  and 23.46%. Nodes of one type can lead to different future paths.
- On new seeds, pair the actual Elite node against its competing node.
  Include both agreements and disagreements, stratify by HP and act,
  and use the same subsequent player. Check survival and full wins before
  deciding whether route selection merits intervention. This tests the
  whole path, including later rooms. No new evaluation is authorized here.


### Drafts, purchases and removals

The [earlier result](schema13-strategy-history.md) of +4.74 EMA points
on 49 non-boss Act 1–2 offers shrinks to +1.88 on the expanded 207
non-boss offers. Including boss rewards, the early change varies with HP.
It was −4.33 points below one third (34 offers), −1.25 in the middle
(92) and +5.71 at high HP (105). There is no common reversal of skipping.
Across all 343 drafts, 17 top choices switched to skip, 10 away from
skip and 14 between cards on the way to v21618. Ignoring skip, the
highest-ranked card changed on 42 offers.

The following breakdowns are exploratory. Each row conditions on legal
availability and keeps the remaining actions in the denominator, except
for the explicit comparison among cards. Rows overlap.

| Action | Menus / seeds | v19903 | v21618 | A v22293 | B v22290 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Skip, all acts | 343 / 153 | 35.33% | 38.08% | 36.16% | 45.18% |
| Take a listed poison card | 114 / 76 | 44.73% | 59.96% | 52.23% | 46.59% |
| Listed poison among cards on mixed offers, given a take | 113 / 76 | 59.96% | 72.15% | 65.54% | 65.01% |
| Take Deadly Poison | 31 / 27 | 35.03% | 58.30% | 39.24% | 32.41% |
| Take Piercing Wail | 30 / 24 | 23.32% | 11.67% | 27.31% | 8.23% |
| Buy a card | 276 / 136 | 39.77% | 30.81% | 41.08% | 38.81% |
| Buy a potion | 131 / 91 | 38.98% | 52.26% | 29.44% | 37.61% |
| Buy a relic | 84 / 62 | 27.86% | 41.90% | 25.72% | 30.37% |

We used the nine IDs in the [historical poison list](../../../experiments/silent_online/public_ppo/poison_card_mask_v114.json)
as labels only. No card was masked. The change persists when comparing
only cards within a menu, so a change in skipping alone cannot explain
it. Individual cards can diverge between arms. The evidence reports
cards present on at least ten seeds and pointwise intervals from 20
seeds. These intervals lack correction for searching across cards.

**What the player buys changed more than whether it buys.** On the same
131 menus with cards and potions, card purchases went from 46.33% to
33.77% and then 47.33% and 47.34%. On 73 menus with cards and relics,
card purchases went from 40.31% to 27.90% and then 42.14% and 41.42%.
Relics on those same menus moved from 19.82% to 34.21% and then 17.77%
and 22.40%. All three product shifts had the same signs within each
HP band and under the order, offset and repeat controls. The low-HP
counts are only 13, 7 and 3 for cards, potions and relics respectively.
Timing varied. At v22016 B still put 30.25% on cards and 45.27% on
potions while A put 40.97% and 26.26% on them.

**Opening removal** increased clearly only in A. The raw B policy even
moved in the other direction (−4.15 points). Removal is separate from
buying a product. In both cases the measure is the next action, so
neither completion nor total spending is observed.

**Which card to remove** is visible in just two prompts in one v16916
trajectory. At record 273 (Act 2, HP 62/76) there were six Strikes, six
Defends, nine other cards and cancel. At 434 (Act 3, HP 67/76) there
were four Strikes, six Defends, 13 others and cancel. Each physical copy
kept its own slot through softmax. Summed Strike probability was at
least 99.66% for the four focal EMAs and 99.57% with offsets removed.
The lowest among all 16 EMAs was 95.91% at v18583 on the second prompt.
Two high-HP cases conditional on opening removal cannot establish a
population preference.

### Exact changes that survived the controls

The first action in each example led at v19903 and in both continuations.
The second led at v21618. Numbers give the probability of the **first**
action on that same menu. These examples illustrate large changes.
All 37 stable returns are in `movement.*.stable_cases` with full probability
vectors and zero-based archive positions.

| Archive / record | Act / HP | Earlier leader → paused leader | v19903 | v21618 | A | B |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| v21293 / 102 | 2 / 53 of 70 | Accelerant → Footwork | 84.76% | 0.09% | 86.81% | 54.16% |
| v20630 / 243 | 1 / 28 of 70 | Skip → Deadly Poison | 96.54% | 14.17% | 85.69% | 97.08% |
| v19903 / 221 | 2 / 74 of 80 | Open removal → Distilled Chaos | 45.62% | 23.56% | 74.18% | 50.32% |
| v18583 / 140 | 2 / 27 of 60 | Buy Backflip → Leave | 81.20% | 4.83% | 93.79% | 86.01% |
| v21293 / 94 | 2 / 57 of 60 | Elite → Monster | 96.39% | 22.14% | 98.47% | 99.95% |

## Checks on the interpretation

The four archives contain 1,024 positions. Exclude 208 forced maps and
30 forced shops. Deduplicate identical encoded board, history, ordered
actions and prior bytes (four maps, two shops and one draft). This leaves
779 decisions from 182 seeds. The archives sample phases and acts.
Their mix cannot estimate how often a decision occurs in play. HP, deck,
gold and the full legal set stay fixed across checkpoints. A second
pass keeps the first record in archive order per seed, act, floor and
phase, leaving 701. All 37 Elite junctions remain.

**Learned versus fixed scores.** Raw denotes unsmoothed weights.
Both raw and EMA normally include fixed offsets. Both prior scales were
1.0 at all 16 checkpoints. The scorer checked every offset against
−0.015 times the zero-based candidate position, plus −0.15 only for
using a potion in a shop (five actions). Buying a potion has no such
extra offset. Recompute softmax with every offset set to zero to isolate
the learned scores. For Elite the three changes were −8.94, +9.89 and
+9.59 points without offsets. The unsmoothed policies with offsets
moved −13.80, +14.88 and +5.64 points.

**Order.** Reverse encoded action rows without offsets and realign
before comparison. The largest logit or value discrepancy was below
0.000004. Separately, rotate displayed reward cards and each shop stock
category, rebuild item indices and legal actions, and realign by identity.
Leave player inventory alone. Reverse map choices with coordinates and
graph unchanged. Keep physical deck indices on removal targets, where
only the encoded reversal applies. These controls cover one alternative
presentation. A stable top must agree for the original EMA, the EMA
without offsets and the changed display without offsets.

| Menus / seeds | Changed leader by pause | Changed from pause in A / B | Both returned to earlier leader | Stable returns | Tops changed by removing offsets¹ | Tops changed by display alone¹ |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Drafts 343 / 153 | 41 | 31 / 40 | 9 | 8 | 0 / 1 / 0 / 0 | 5 / 8 / 9 / 10 |
| Shops 308 / 141 | 71 | 73 / 66 | 32 | 26 | 1 / 1 / 3 / 2 | 10 / 9 / 8 / 13 |
| Maps 128 / 86 | 9 | 12 / 11 | 3 | 3 | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 |

¹ In order of v19903, v21618, A v22293 and B v22290. Mean total
variation (half the sum of absolute changes in action probabilities)
to the pause was 0.141 for drafts, 0.189 for shops and 0.074 for maps.
Display changes alone altered some card and shop leaders. On maps a
change in preferred node can leave the room type unchanged.

**Earlier archives, exploratory.** After scoring the primary menus we
repeated the four EMA comparisons on v15848, v16265, v16421, v16698,
v16916 and v17304. Drop 356 forced menus, 14 overlaps with the primary
inputs and 11 repeats. The remaining 1,155 menus span 186 seeds, 178 of
them shared with the primary panel. This checks sensitivity to position
selection. Independent replication needs new seeds.

| Decision | Menus | v19903 | v21618 | A | B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Choose Elite | 40 | 7.56% | 2.63% | 16.29% | 12.61% |
| Early skip | 343 | 29.06% | 29.96% | 30.66% | 36.13% |
| Open removal | 192 | 15.93% | 13.86% | 22.42% | 14.55% |
| Buy any item | 412 | 67.28% | 68.35% | 62.72% | 66.62% |
| Buy a card | 403 | 38.47% | 28.82% | 38.08% | 35.61% |
| Buy a potion | 208 | 40.68% | 51.65% | 31.36% | 39.82% |
| Buy a relic | 142 | 26.46% | 40.87% | 27.98% | 33.91% |
| Take a listed poison card | 183 | 50.77% | 66.59% | 58.65% | 49.69% |

## Fixed comparison plan

Which decisions beyond Smith changed on the way to v21618 and moved
back in both [private continuations](schema13-ppo-start.md)? The
[previous analysis](schema13-strategy-history.md) and 49-offer skip
results are known. Freeze the following screen before rescoring the
expanded panel. This follow-up selects questions for paired play. It
cannot measure the effect of a different decision on wins.

- Use the 256 public macro records from each of v18583, v19903, v20630
  and v21293. Hold each state, HP, legal menu and physical bindings
  fixed across models. Omit forced choices. Count identical encoded
  inputs once. Check dependence on repeated visits by retaining one
  decision per seed, act, floor and phase. Report HP bands below one
  third, one third to below two thirds and at least two thirds. Keep
  both archived v16916 removal prompts as separate case studies.
- Compare EMA v19903 to v21618, then v21618 to A v22293 and B v22290.
  At temperature one measure the probability of skipping an Act 1 or 2
  reward, opening removal when legal, buying any card, relic or potion
  when at least one is for sale to this player, and choosing an Elite
  when there is another room type. Include every legal alternative in
  each denominator. Treat individual cards, purchase types, other rooms,
  top choices and total variation as descriptive. Inspect raw policies,
  intervening checkpoints and each arm at v22016 separately.
- For the twelve primary changes resample whole seeds together across
  all menus and models, weighting each menu once. Use 10,000 draws
  with seed 21618. Use the 95th percentile of the largest absolute
  centered error in each draw for a simultaneous band. Require at least
  20 seeds, changes of at least three percentage points, bands excluding
  zero and opposite signs in both continuations relative to the earlier
  change. Require the directions to survive removing all fixed offsets,
  changing menu presentation without offsets and retaining one decision
  per site. Keep the primary analysis on the original presentations.
- A pass prioritizes a matched continuation check on new positions.
  Otherwise keep existing priorities. A failure to detect common
  movement leaves specific decisions open. No policy change follows.
- Use one low-priority CPU thread, existing frozen data and the NumPy
  reference. No engine, GPU, training or new game evaluation. Keep new
  outputs under 10 MiB and leave at least 23.3 GiB free. Stop on changed
  checkpoint identity, invalid bindings, failed order or value controls,
  or a timing conflict. Do not repair a failure by selecting new endpoints.

## Reproduction

From the repository root, use Python 3.14 and NumPy (tested with
2.4.5). The first command uses only committed inputs. It reconstructs
the 12 EMA changes and simultaneous bands from `paired.samples` with
anonymous seed clusters, then applies the screen using the recorded
control summaries. Values in JSON are fractions. `models` orders the
four probabilities, `pairs` gives the before and after indices and
`timeline_names` orders all 32 primary scores. The [tests](../../../scripts/archive/schema13/test_strategy_recovery.py)
also require pytest. Run on a single idle CPU thread outside timing
windows.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
py -3.14 -B scripts/strategy_recovery.py
py -3.14 -B -c "import ctypes,pytest,sys; assert ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),64); sys.exit(pytest.main(['scripts/test_strategy_recovery.py','-q','-p','no:cacheprovider']))"
```

For full scoring use a clean shell without policy overrides and the
local [certified Python source](schema13-strategy.md#reproduce). Keep
the ten `ema-eval/v*/macro-states.json` archives and corresponding main
weights under `artifacts/public-ppo-schema13-v114-main`, the private
`artifacts/clip-reference-v21618/strength1` arm directories and the
digest-pinned `artifacts/pimc-tuning-v16916/inputs.pkl`. The scorer
verifies the fixture before deserialization. It uses the [checkpoint
manifest](../../evidence/ppo-recovery-v21618.json), [earlier archive
hashes](../../evidence/decision-draft-shift-v20630.json) and the additional
digests in its source. Use fresh filenames under the private
`artifacts/arch08-strategy-recovery` directory. No installation, model
updates or game processes are part of this procedure.

```powershell
py -3.14 -B scripts/strategy_recovery_inputs.py primary-check.npz
py -3.14 -B scripts/strategy_recovery_inputs.py --earlier older-check.npz
py -3.14 -B scripts/strategy_recovery.py primary-check.npz older-check.npz
```

The last command checks the entire report including the cache digests.
Exact comparison uses the original NumPy build. Two independent scoring
passes here produced matching digests for each cache. Across ten archives
the largest error against saved EMA macro values was under 0.000006.
The previous 49-offer skip means matched across all 32 policies within
0.000001.
