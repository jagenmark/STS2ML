# REG-05 · Was the ordinary EMA stronger at v22016?

## Result and decision

**The ordinary EMA had improved by 398 updates, about 35½ minutes into the saved hour.** It won 472 of 4,096 games, 222 more than the starting EMA. The lower bound of the paired interval was +4.32 percentage points. This passes the [rule recorded before collection](#decision-before-evaluation). Prioritize an independent ordinary-PPO replication with a new training seed, fixed intermediate and final evaluations and a fresh matched game panel. This result grants no approval for training, promotion or changes to main.

| Frozen EMA | Updates | Act 1 cleared | Act 2 cleared | Act 3 boss 1 reached | Boss 2 reached | Wins | Win rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start v21618 | 0 | 3,185 | 2,024 | 1,520 | 851 | 250 | 6.10% |
| A v22016 | 398 | 3,127 | 2,214 | 1,810 | 1,152 | 472 | 11.52% |
| A v22293 | 675 | 3,074 | 2,152 | 1,789 | 1,133 | 446 | 10.89% |

| Later minus earlier | Gained wins | Lost wins | Won both | Difference in percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Middle minus start (primary) | 368 | 146 | 104 | +5.42 | [+4.32, +6.49] |
| End minus middle | 277 | 303 | 169 | −0.63 | [−1.78, +0.51] |
| End minus start (rechecked) | 354 | 158 | 92 | +4.79 | [+3.71, +5.86] |

At v22016 the EMA cleared Act 1 on 58 fewer seeds than at the start but cleared Act 2 on 190 more and reached the last boss on 301 more. The composition of survivors changed. These counts cannot isolate combat skill or attribute the recovery to [changes in rest-site preferences](schema13-ppo-start.md#rest-sites-and-card-offers).

Both later measurements were above the start. Only 106 of the 368 newly won seeds at v22016 also won at the end. The final player added 248 wins on seeds lost by both earlier players. The end-minus-middle interval allows both directions. There is no basis to pick the middle checkpoint as best, infer equivalence, date the onset more precisely or assume continuous improvement between observations or beyond this hour.

The comparison uses one training trajectory. Its start and end outcomes were known when this follow-up was chosen. The intervals reflect game-seed uncertainty conditional on these players. Reusing the panel gives a paired comparison and leaves performance on independent training and evaluation seeds open.

## Verification and reproduction

On 12 December 2026 the collection ran from 22:07 to 22:17 Stockholm time. All 32 assignments and 256 blocks completed. Each manifest matched its REG-04 start counterpart apart from checkpoint path and SHA-256. All three players had identical ordered seed lists and opening acts. None hit the decision cap. Start and end receipts reproduced the [REG-04 summary](../../evidence/ppo-start-v21618.json) exactly.

The A v22016 checkpoint SHA-256 was `38c07fbb42a5370f9a366d4aa0b5dade0edeeb67add93a61864db53047955a16`. The boundary, publication, subsequent lagged actor record, [earlier menu audit](../../evidence/ppo-recovery-v21618.json) and private copy agreed. The evaluator used the EMA arrays. The [compact evidence](../../evidence/ppo-ema-v22016.json) includes the evaluation digest, stage digits in seed order (0 through 5 as in REG-04), and joint win flags in start, middle, end order. For example, `011` counts losses at the start followed by two wins.

From the repository root with Python 3.14 and NumPy, the [reader](../../../scripts/archive/schema13/reg05_report.py) recomputes stage counts, paired wins, intervals, joint outcomes and the decision from tracked files. The [tests](../../../scripts/archive/schema13/test_reg05_report.py) also need pytest.

```powershell
py -3.14 -B scripts/reg05_report.py --check docs/evidence/ppo-ema-v22016.json
py -3.14 -B -m pytest scripts/test_reg05_report.py -q -p no:cacheprovider
```

With the original private `artifacts/clip-reference-v21618` and `artifacts/reg04-ema-v22016` trees on the collection machine, check every field including receipt hashes and floor differences. The reader accounts for Git line endings on tracked text. Private file hashes use the exact bytes. Neither check starts a game.

```powershell
py -3.14 -B scripts/reg05_report.py --check-local docs/evidence/ppo-ema-v22016.json
```

## Decision before evaluation

The [REG-04 follow-up](schema13-ppo-start.md#next-decision-and-reproduction) selected the only intermediate checkpoint in the private A trajectory before playing this panel. It was saved after 398 updates (2,130 seconds) in the [original fixed-time comparison](schema13-ppo-strength.md). The starting and final results and the training trajectory are already known. No checkpoint search or new training is part of this test.

Use the same 4,096 TIME1129_EVAL indices 8347000–8351095 and the frozen evaluator from A. Keep fast18b, trial8, seeded acts, binding Smith, sampling at temperature one in both domains, two lanes per worker, 16 games per block and 128 per assignment. Keep all caps as losses. Match each manifest to its starting counterpart except for the checkpoint path and digest. Require the complete seed set, common opening acts and verified weights, source, binaries, protocol and receipts. No inference from partial totals.

The primary comparison is v22016 minus v21618 in wins per start. A strictly positive lower endpoint of the paired 95% percentile interval (20,000 draws, RNG seed 17664) favors an independent ordinary-PPO replication with fixed intermediate and final evaluations on fresh seeds. Otherwise prioritize checkpoint selection and leave persistence unresolved. Compare v22293 minus v22016 descriptively. Preserve the REG-02 choice of objective and the manual main pause. No further run or promotion is authorized.

The [private collector](../../../scripts/archive/schema13/reg05_collect.py) uses the workstation's frozen start evaluator and sampling wrapper as templates. The only approved engine window is 22:07–22:25 Stockholm time on 12 December 2026. Use up to eight groups of two lanes with no concurrent benchmark, game or learner. Keep 23.3 GiB free, check an additional margin between blocks and stop admitting work 90 seconds before the end. Stop for altered inputs, a pause change, low resources, missing receipts or a host failure. Store only a separate model copy and evaluation outputs under `artifacts/reg04-ema-v22016`.
