# REG-06 · Exchange rest-site menus between the paused and recovered players

## Result

**Test A's menu again on untouched seeds.** With every other decision left to the paused player, using A's rest-site policy gained 43 wins on 4,096 paired games. This clears the [primary rule](#protocol-fixed-before-collection). Swapping the other way cost A 75 wins. Both comparisons reuse the same known seeds and the same two trained players. Keep the existing rules, rewards and training unchanged.

| Player for all other decisions | Menu supplied by | Original wins | Swapped wins | Gained / lost | Change in percentage points (paired 95% interval) |
|---|---|---:|---:|---:|---:|
| v21618 EMA | A v22293 EMA | 250 (6.10%) | 293 (7.15%) | 167 / 124 | +1.05 [+0.22, +1.88] |
| A v22293 EMA | v21618 EMA | 446 (10.89%) | 371 (9.06%) | 173 / 248 | −1.83 [−2.81, −0.85] |

Expressed as the benefit of A's menu, the two estimates are +1.05 and +1.83 points. The descriptive average is **+1.44 [+0.79, +2.09]**. Their difference is +0.78 [−0.46, +2.05], so the data leave open whether the benefit depends on the rest of the player. The full [REG-04 recovery](schema13-ppo-start.md#result) was +4.79 points. This intervention isolates the effect of replacing the menu policy for these players. It cannot assign a fixed share of the recovery to upgrading, explain why training changed or show which individual upgrades helped.

## What changed during play

| Other decisions | Menu | Act 1 clear | Act 2 clear | Act 3 boss 1 reached | Boss 2 reached | Menu steps | SMITH | HEAL | Caps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v21618 | v21618 | 3,185 | 2,024 | 1,520 | 851 | 29,210 | 11,588 | 17,566 | 0 |
| v21618 | A | 3,059 | 1,953 | 1,526 | 893 | 28,702 | 15,383 | 13,252 | 1 |
| A | A | 3,074 | 2,152 | 1,789 | 1,133 | 29,586 | 15,665 | 13,834 | 0 |
| A | v21618 | 3,168 | 2,190 | 1,737 | 1,031 | 29,785 | 11,400 | 18,331 | 1 |

A's menu produced fewer Act 1 clears and more final boss arrivals under either player. The set of survivors changed. These totals cannot establish stronger combat or a causal role for HP. The two 3,000-decision caps occurred in Act 3 elite combat on indices 8350199 (v21618 with A's menu) and 8350534 (A with v21618's menu). Both counted as losses.

The [collector](../../../scripts/archive/schema13/reg06_campfire.py) scored the donor on the exact stored actor inputs in the same lane order. It preserved the legal menu, action priors and original sampler. The recipient still chose the card after SMITH. On each visited menu it also sampled the recipient on a copy of the RNG before the live draw.

- Under v21618, the sampled choice differed on **5,937 of 28,702** menu steps across 2,875 seeds. HEAL changed to SMITH 5,854 times and SMITH to HEAL 51 times.
- Under A, the sampled choice differed on **6,047 of 29,785** steps across 2,936 seeds. SMITH changed to HEAL 5,929 times and HEAL to SMITH 75 times.

The remaining differences include relic actions and leaving the site. These are comparisons on states reached during the swap. After divergence those states can differ from the original games. The primary analysis includes every game. When all sampled choices agreed, the end status, steps, floors, win, phase counts, boss records and last action matched the control.

### Where paired wins changed

Orient both comparisons toward A's menu. In the [stage strings](../../evidence/rest-swap-v21618.json), count pairs where one side wins and the other reaches the final boss but loses. With v21618 making other decisions, A's menu gained 92 and lost 61 such games (net +31 of the overall +43). With A making other decisions it gained 132 and lost 88 (net +44 of +75). At the other extreme, when the losing side failed in Act 1, the nets were −16 and −9. These are exploratory counts. Conditioning on reaching a boss after a menu change cannot isolate boss combat skill. Earlier choices can change both deck and health.

Only 27 seeds gained a win from A's menu under both players. Fourteen lost under both, and 31 had opposite effects. These counts describe the overlap between two comparisons on the same panel. Run `py -3.14 -B scripts/reg06_report.py --stages` for the breakdown by losing stage (0 through 4) and overlap. The command verifies the published intervals first.

## Verification and reproduction

Protocol commit `09d6ca1` and implementation commit `f757952` preceded collection. Both 4,096-game archive digests and evaluation manifests matched the [published controls](../../evidence/ppo-start-v21618.json). With each player supplying its own menu, all **192 control receipts** matched field for field and all **1,383 menu distributions** matched bit for bit. Both exchanges then finished in order. Six groups of two lanes ran from 22:26:00 through 22:48:31 CET. Minimum sampled free space was 23.99 GiB. All hosts closed and the private temporary directory was empty.

The [compact results](../../evidence/rest-swap-v21618.json) key each exchange by the player responsible for the other decisions. Each stage string follows increasing seed index. Values 0–5 indicate the last milestone reached, from an Act 1 loss through a win. The [reader](../../../scripts/archive/schema13/reg06_report.py) resamples the counts of paired win differences, grouping identical outcomes. For the average and interaction it groups joint difference vectors to keep both comparisons on the same resampled seeds. The original frozen reader independently reproduced the gains, losses and intervals for each direction.

From the repository root with CPython 3.14 and NumPy, run the first command to reproduce the paired estimates using only the tracked evidence. The second runs the [offline tests](../../../scripts/archive/schema13/test_reg06_campfire.py) with pytest.

```powershell
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
py -3.14 -B scripts/reg06_report.py
py -3.14 -B -m pytest scripts/test_reg06_campfire.py -q -p no:cacheprovider
```

On the original workstation, `py -3.14 -B scripts/reg06_report.py --private` also verifies the block digests, controls, menu audits, timing and full summary against the private receipts under `artifacts/reg06-rest-swap`. It needs the frozen `artifacts/clip-reference-v21618` lab, checkpoint copies under `strength1` and fast18b. The collector's `validate` mode checks the native CPU configuration and weights without starting hosts. The original collection window is closed.

## Protocol fixed before collection

The [REG-04 comparison](schema13-ppo-start.md) found more SMITH choices and more wins in ordinary continuation A. The primary question is whether replacing **only the rest-site menu policy** of the paused v21618 EMA with A v22293 EMA raises its chance of an A10 win. This is a retrospective mechanism check on known evaluation seeds. It cannot measure generalization, explain training dynamics or establish that a specific upgrade was better than healing. [RL-05](counterfactual.md) tests a different intervention at a single site.

Use the 4,096 consecutive `TIME1129_EVAL` indices 8347000–8351095 in REG-04. Play from the beginning with the exact frozen evaluator, fast18b, trial8, seeded acts, unit temperature, binding Smith, no search and the original two-lane blocks of 16. Use each policy's EMA. Exchange the distribution over the unchanged legal actions on every `rest_site` decision, including any repeated menus. Keep all other choices with the recipient, including selecting the upgrade card, combat, events and routes. Change no game rule, reward, action prior or sampling schedule. Consume one policy draw per step, including forced actions. A copy of the pre-draw RNG may score the recipient's choice on a treated menu for diagnostics. Later menus and hidden game randomness can diverge.

1. Validate both full control archives against the published file digests, frozen source, runtime, DLL, checkpoint identities, protocols and exact seed sets. Before using their outcomes, reproduce every field of six 16-game blocks per control with the same player in both roles. Use zero-based block indices 0, 51, 102, 153, 204 and 255. Require all 192 receipts to match. Do not select blocks by win, menu or game length.
2. **Primary.** Give the paused player A's rest menus on all 4,096 seeds. Subtract the frozen paused control on the same seeds. Include every seed, even if it never reaches a rest site or never draws a different action.
3. **Secondary.** Give A the paused player's menus on the same 4,096 seeds. Subtract frozen A. Complete the primary direction first. If time is insufficient, omit an incomplete direction entirely. A partial primary is inconclusive. Never stop or extend based on wins.

The primary outcome is the paired difference in terminal full-run wins, with a 3,000-decision cap counted as a loss. Reject missing or duplicate seeds, changed opening acts, unverified terminals, host errors, incomplete menu coverage, input drift or control mismatches. Report paired gains and losses and pointwise 95% percentile intervals from 20,000 paired seed resamples with NumPy seed 17664. The resampling unit is the game, including all its campfires. A strictly positive lower endpoint favors testing the transfer on untouched seeds. A negative upper endpoint disfavors it. Otherwise retain ordinary play and call the effect unresolved. No adoption or training follows from this pilot.

Report SMITH and HEAL counts, changes of sampled menu action on the visited states, cap counts and act progression as diagnostics. If both directions finish, also report the descriptive average of the two effects oriented toward A's menu, half the primary minus half the secondary. Resample complete seed vectors for this average and the interaction. The interaction is A's menu benefit under A's remaining decisions minus its benefit under the paused player's remaining decisions. These exploratory summaries share seeds and do not test independent replication.

## Resource and stop rules

The authorized CPU window on 2026-12-12 is 22:26–22:56 CET. Use at most six simultaneous groups of two lanes and one numerical thread per group. Allow 192 control reproductions and at most 8,192 new hybrid games. Stop starting blocks by 22:53:40, interrupt remaining game work by 22:54:30 and reserve the rest for shutdown. Validate the pause marker and resource headroom. Keep at least 23.3 GiB free with private output and temporary files on C. Allow 0.04 GiB for receipts, 0.03 GiB for other temporary files, 0.65 GiB for engine logs and 0.20 GiB for margin. Stop early if the margin is threatened. No learner, GPU, training change, checkpoint copy, frozen file edit or background job.
