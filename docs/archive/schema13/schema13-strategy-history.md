# ARCH-08 · Before the bosses, v18583 to v21618

**Test which early cards the player passes up.** On 49 unchanged Act 1–2 offers, mean skip probability rose from 32.52% to 41.99% for raw and from 35.72% to 40.45% for EMA between v19903 and v21618. It rose in both acts. The combined increase persisted after removing offsets and rotating reward indices. Individual menus moved in both directions. The two [REG-01 pairs](schema13-win-trend.md#frozen-checkpoints) both lost wins but their skip changes had opposite signs. The data do not establish that skipping caused a decline.

[Results and identities](../../evidence/strategy-history-v21618.json) · [Case definitions](schema13-strategy.md) · [Offline analysis](../../../experiments/silent_online/public_ppo/strategy_history.py)

## Decisions on unmodified trajectories

The v18583 archive supplied 113 public menus from 82 seeds. We kept ordinary skippable card offers and branching routes before each act's boss. We excluded 85 shops, 40 forced maps and 18 boss decisions or entries from 256 records. The same models scored the same legal candidates at temperature one. Each menu counts once. These are probabilities on positions reached by an older policy. They do not measure subsequent decisions, actual skips or wins. Several menus can share a seed.

| v19903 → v21618 | Menus | Mean skip, raw | Mean skip, EMA | Top changes, raw / EMA | Mean TV, raw / EMA | Mean value change, raw / EMA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Act 1 rewards | 25 | 15.53 → 23.50% | 18.82 → 22.53% | 3 / 3 | .190 / .175 | −.045 / −.147 |
| Act 2 rewards | 24 | 50.21 → 61.25% | 53.31 → 59.12% | 3 / 4 | .186 / .173 | +.050 / −.198 |
| Act 3 rewards | 28 | 40.11 → 47.62% | 42.85 → 47.20% | 2 / 1 | .121 / .124 | +.012 / −.117 |
| Act 1 routes | 10 | — | — | 0 / 0 | .067 / .048 | −.232 / −.215 |
| Act 2 routes | 13 | — | — | 1 / 0 | .072 / .049 | +.215 / −.166 |
| Act 3 routes | 13 | — | — | 2 / 2 | .122 / .096 | +.177 / −.056 |

TV is half the sum of absolute changes in action probabilities. Values are predicted macro continuation rewards. Checkpoint value levels can shift together. The final adjacent pair alone raised the raw mean value on the first 49 offers by .150 while only one top choice changed. See the [critic timeline](schema13-critic-timeline.md).

### Same 49 Act 1–2 offers, 45 seeds

| Comparison, later minus earlier | Raw skip change, points | EMA skip change, points | Top changes, raw / EMA |
| --- | ---: | ---: | ---: |
| v18583 → v19903 | −4.69 | +0.70 | 4 / 5 |
| v19903 → v21618 | +9.47 | +4.74 | 6 / 7 |
| v20096 → v20352 | −2.08 | −4.93 | 3 / 4 |
| v20224 → v20480 | +9.10 | +4.22 | 7 / 3 |
| v21617 → v21618 | +1.02 | +0.06 | 1 / 0 |

All differences use paired menus and unrounded probabilities. The last row is a sensitivity check on one adjacent pair. The two middle REG-01 comparisons use the same checkpoint identities as the game study and a separate archive of decisions. Only the raw players have that study's paired win evidence.

**Presentation checks.** Removing fixed offsets changed no first choice on these 49 offers in either endpoint or mode. The skip increase was then +9.45 points raw and +4.72 EMA. After also rotating card slots and rebuilding legal actions, it was +10.09 and +5.44 points. That rotation changed 0 → 2 raw and 1 → 1 EMA top choices at the two endpoints. Equal menu order across checkpoints controls one source of drift. The rotation test shows that some individual preferences remain sensitive to presentation.

## Four original menus and ten synthetic changes

The original v16916 menus below are separate from the v18583 archive. Logit margins compare the named action with its reference. P is the named action's probability over the entire menu. V is the macro value. Each entry goes from v19903 to v21618.

| Decision | Weights | Logit margin | P (%) | V |
| --- | --- | ---: | ---: | ---: |
| Finisher over skip | raw | −7.470 → −9.002 | .05025 → .00101 | 1.644 → 1.482 |
| | EMA | −7.856 → −9.129 | .03629 → .00112 | 1.455 → 1.262 |
| Reflex over skip | raw | −9.600 → −9.282 | .000201 → .000020 | .468 → .287 |
| | EMA | −9.346 → −9.075 | .000521 → .000021 | .401 → .239 |
| Shop over Elite | raw | 11.223 → 18.147 | 99.99866 → >99.99999 | 3.226 → 3.346 |
| | EMA | 11.307 → 18.581 | 99.99877 → >99.99999 | 4.633 → 4.217 |
| Unknown over Monster | raw | 10.617 → 14.271 | 99.99755 → 99.99994 | 1.285 → .872 |
| | EMA | 11.520 → 14.865 | 99.99901 → 99.99996 | 1.030 → .879 |

The synthetic effects below are differences in logit margins within a model. X and Y each change one factor from the base. Interaction is the change in X's effect after changing Y, computed as XY − Y − X + base. Positive numbers favor the named action relative to its reference.

| X and Y | Weights | X effect | Y effect | Interaction |
| --- | --- | ---: | ---: | ---: |
| Cloak and Dagger for Defend, HP 55 → 14 | raw | +.328 → +.065 | +1.338 → +2.453 | −.166 → +.073 |
| | EMA | +.348 → +.094 | +2.064 → +2.325 | −.293 → +.109 |
| Dagger Throw for Strike, HP 4 → 32 | raw | −.110 → −.063 | −1.037 → −2.542 | −.037 → −.055 |
| | EMA | −.188 → −.007 | −1.269 → −2.350 | +.055 → +.026 |
| Strength for Dexterity Potion, second boss Test Subject → Aeonglass | raw | +.047 → −.042 | +.291 → +.180 | −.077 → +.080 |
| | EMA | −.043 → −.043 | +.211 → +.012 | +.064 → +.311 |

- **Finisher.** The top action changed from skip to Deadly Poison at 55 HP. Skip fell from 88.19% to 8.20% raw and 93.69% to 10.32% EMA, opposite the archive average. The Shiv source increased the Finisher margin at both endpoints. With rotated indices the paused EMA interaction falls from +.109 to about +.003. The direct deck output changed the base margin, but its contribution to the X effect was below .00001 at both endpoints. The rest of the policy can still use the deck. Finisher appeared on only two additional unmodified offers.
- **Reflex.** Poisoned Stab remained first. Reflex gained relative to skip on the base, yet its own probability fell as skip became rarer. Dagger Throw already appears in the menu and adds damage and draw along with discard. The paused EMA X effect of −.007 became about −.219 after rotation. Three additional offers contained Reflex. Neither these cases nor the Finisher cases identify general synergy knowledge.
- **Boss preparation.** Queen stayed first. Changing only the announced second boss raised the paused value by .749 raw and .395 EMA. Changing only the potion lowered it by .198 and .248. The Shop probability exceeded 99.996% on all 64 model and cell combinations. Only one additional natural route offered both Shop and Elite. The large logit interaction in paused EMA tells us little about play at a close decision.
- **Collision.** Moving one visible fight ahead of the first elite changes counts from [0, 2] to [1, 2]. The same state bytes, candidate documents and offsets gave identical logits and values within all 16 policies. The across-checkpoint differences above concern the unchanged input.

All 224 fixed scores passed the complete candidate-row reversal control with zero observed logit error. Removing priors changed no top action in this set. Rotating displayed reward indices separately moved the whole distribution by as much as .297 TV across the eight checkpoints. The deck-only ablation preserved values. Within every grid the direct deck contribution stayed constant across Y at fixed X within 1e-5. A new deck query would change access to existing inputs. These measurements do not justify adding one.

## Next decision

The [earlier EMA intervention](schema13-win-trend.md#sampled-ema-intervention-on-192-seeds) recovered only one net win on 192 seeds by substituting v19903 card choices into v20630. A blanket reversal has little support.

First examine independent Act 1–2 offers where skipping and taking a specific card compete. Stratify by act, remaining HP and deck composition. Keep matched menus with stable choices as controls. Compare continuations from identical public openings with unchanged policy thereafter. Report Act 2 survival and full wins. Then target offers with repeated discard or Shiv sources and several close route decisions before a boss. Keep the synthetic controls for regression detection. No training or restart decision follows from these preference changes.

## Reproduction

Use the [local prerequisites](schema13-strategy.md#reproduce) outside reserved timing windows. The [runner](../../../experiments/silent_online/public_ppo/strategy_history.py) uses one CPU thread at low priority, the NumPy reference and binding Smith across versions. No tested menu invokes Smith. It loads no game host. Supply the v18583 macro archive under the same run as v16916. Policy NPZ files are read from the main train directory or the existing local `artifacts/schema13-pilots/run-trend-v205xx/checkpoints` folder. Choose a new output file.

```powershell
$p = 'experiments/silent_online/public_ppo'
py -3.14 -B "$p/strategy_history.py" artifacts/arch08-history-recheck.json
py -3.14 -B -c "import sys; sys.path.insert(0, '$p'); import strategy_probe as p; p.offline_process(); import pytest; sys.exit(pytest.main(['-q','-rs','-p','no:cacheprovider','$p/test_strategy_probe.py','$p/test_strategy_history.py']))"
```

All policy SHA-256 digests matched [REG-01](../../evidence/decision-matched-raw-v20570.json) or [the timeline](../../evidence/critic-timeline-v21618.json), including the [v18583 fixture](../../../experiments/silent_online/public_ppo/critic_stability.py#L89). The public archive also matched that fixture. The largest v18583 EMA value discrepancy over the 113 selected menus was 0.00000430 or less. All models used the original prior scales. The fixed panel matched [the registered inputs and bindings](../../evidence/strategy-encoding-v1.json), including rotations. The synthetic rows have no verified full-game history. All results are descriptive, conditional on the selected menus and checkpoint history. The extra rotation and skip analysis was exploratory.

The JSON lists each fixed cell in `cell_columns` order, with model and mode in the key. Its `comparisons` store later-minus-earlier changes in base values and effects. Natural subgroups overlap. The groups named for specific cards and the Shop with Elite group are subsets of the act groups. Scores are computed before rounding the stored numbers to nine significant digits.
