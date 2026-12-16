# ARCH-10 · Public mechanics in Schema 13

## Test Subject follow-up at v26805

On 2026-12-13, compare the pinned v0.114.0 fast18b host against its original assembly. Mono.Cecil instruction strings matched for 131 method bodies on TestSubject, TestSubjectBoss, AdaptablePower, EnragePower, PainfulStabsPower, NemesisPower and their immediate nested types. Shared engine hooks and the player UI remain outside this check.

Select all 55 Test Subject visits in the 192 sampled EMA v26805 games. Replay from seed with TimedActor, checking the evaluation policy options and host, native DLL and checkpoint hashes against the original receipt. All games matched status, win, step count and floor. Local traces live in `artifacts/test-subject-check-v26805/block*.json` from `perf04-runs/tscheck.py`. For each combat_play menu reconstruct end turn, every can_play card and every can_use potion with targetability enforced for AnyEnemy. All 2,795 menus matched (10,020 card and 1,534 potion actions). The 154 card_select prompts were outside the legality comparison. This tests agreement with the host, which could itself omit a choice.

| Last visible form by max HP | Reached | Deaths by last observation | Active power |
| --- | ---: | ---: | --- |
| 111 | 55 | 12 | Enrage 3 |
| 212 | 43 | 14 | Painful Stabs |
| 313 | 29 | 12 | Nemesis |

The last observation does not identify the killing move. No final menu in the 38 losses offered potion use. In 45 fights at least one potion lacked a discard prohibition. The game popup permits discard subject to UI locks, while ordinary policy combat menus omit it. This count cannot establish actual UI eligibility or the benefit of discarding.

Schema 13 exposes active HP, max HP, power identities and amounts and visible intents. It omits explanatory prose. In 51 revival menus the host marked the boss untargetable. The encoder summarizes reviving enemies and omits the active enemy row during revival. There is no explicit remaining-form counter. History may still distinguish these states. Check whether identical visible inputs demand different setup actions before changing the schema.

## Decision and scope

The question is whether two different public inputs can give the policy identical bytes at the same decision. Use the existing Python Schema 13 encoder with the v0.114 vocabulary and default experiment options as the baseline. Compare the entire board including history, every ordered candidate with its group addresses and the FP32 prior. Keep the public command menu fixed. A counterexample establishes information loss at the encoder boundary. It cannot establish reachability, engine behavior, a learned preference or a win-rate effect.

The budget is one pinned 500-decision archive for exposure counts and a small set of paired CPU probes. Use one low-priority thread, no game process, model weights, learner or GPU. Start with attack intents because an exploratory count found modified attacks on 209 of 358 combat menus with multiple choices. Check for full input collisions, a positive control where the action preview recovers the difference, and a public-only extension separating the colliding pair. Reject the extension if it changes the baseline, leaks unobserved values, misaligns owners or confuses absence with zero. If the result is ambiguous, keep the extension offline and require a new fixture before advancing. Leave deployment and training out of scope.

## Findings on 12 December 2026

**Keep the prototype offline.** The [report](../../../experiments/silent_online/public_ppo/mechanic_audit_report.json) covers one historical trajectory at v16916. It has 500 correlated decisions across seven phases, including 380 combat menus and 358 with at least two choices. We checked all 3,099 archived candidates against the encoded action role, applicable card and target references, selected cards, option indices, map coordinates and physical potion slots. The public owners matched the corresponding board rows. This checks supplied bindings. It cannot certify that an engine offered every legal command.

The [audit](../../../experiments/silent_online/public_ppo/mechanic_audit.py) also enumerates 1,735 distinct ID records in the append-only vocabulary. It includes historical entries and models outside Silent. Only 172 IDs appeared in the measured board roles. The per-ID index associates 49 IDs with one or more numeric probes. A probe covers a particular path and context only.

| Family | ID records | IDs seen in audited board roles | Measured public input and binding |
| --- | ---: | ---: | --- |
| Cards and upgrades | 725 | 58 | Hand, deck and selectable IDs. Cost and block changed typed fields. Changing block also affected the play forecast. All 6,200 repeated deck rows below maximum level had upgrade previews. A Defend preview changed the selectable row and the matching candidate. |
| Relics | 316 | 32 | Equipped relics and shop offers. A Nunchaku counter change reached the board. The tested Defend and End Turn documents stayed fixed. Shop purchases carry the relic ID. |
| Potions | 69 | 20 | The physical slot changed the belt and both target choices. Fire Potion damage changed both play previews. Strength Potion magnitude reached the hashed fields in its sampled menu. |
| Powers | 322 | 32 | Player and enemy amounts and displayed amounts reached separate typed fields. Adding one Poison changed the target's predicted poison lethality. Adding Thorns affected uncertainty and projected enemy HP. |
| Monsters and intents | 130 | 20 | Enemy HP and status count have typed fields. There were nine distinct intent labels. Changing a reviving segment's identity preserved the segment count and the entire input. |
| Events | 74 | 10 | The event ID has its own row. An option variable changed the board and chosen option through hashing. A description-only edit was invisible. |
| Encounters | 99 | Outside this count | The vocabulary probe verifies the ID channel only. Boss summaries and future room priors are excluded from observed owner counts. |

IDs seen include shop offers and nested combat prompts, with repeated IDs counted once per family. An exposure is one ID per role per decision. Candidate ID rows include bound selections. They do not measure uses or purchases. The most frequent combat hand cards included Defend and Strike. The raw counters for their hand role also include nested selections.

### How to read the evidence

- **Indirect identity.** The ID probe packs the actual role and model index with zero scalar fields. ID presence alone says nothing about an effect. The [vocabulary extension](../../../experiments/silent_online/public_ppo/schema10_ids_v0114.json) retains earlier entries.
- **Dynamic response.** At the first eligible witness for each of 98 numeric paths, increase one public scalar by one while holding siblings, history, derived context and the menu fixed. Fifty changed typed board channels, 47 changed only the 24-bin sketch and one left the board unchanged. Seventy-four changed at least one candidate document. A changed document can reflect a copied cost or variable. Look for an actual derived field such as `block_gain` or `poison_lethal` before claiming a forecast. A correction channel has its own learned mix. These tests never measure the learned weight.
- **Missing input.** In 174 of 358 combat menus at least one exported intent contained only its type. No per-intent magnitude was supplied for that row. Whether the effect needs a magnitude or can be inferred from other public context remains open. All displayed attacks in these menus had a base value. The [host patch](../../../experiments/silent_online/public_ppo/patch-v0114/headless.patch) filters invisible powers and exports amount and display amount. There is no separate generic expiry field in those power rows. Invisible information is intentionally excluded.
- **Unknown.** Empty per-ID probe lists, unseen mechanics, untested card interactions and missing descriptions of how the engine resolves effects remain unknown. No game transitions were run. The [upgrade export](../../../experiments/silent_online/public_ppo/patch-v0114/headless-upgrade-preview.patch) and [public card fields](../../../experiments/silent_online/public_ppo/patch-v0114/headless-card-fields.patch) define the source shapes. The archive establishes actual observations for this sample.

### What collided

Seven of 20 deliberately constructed [pairs](../../../experiments/silent_online/public_ppo/mechanic_audit_fixtures.py) produced identical board, history, candidate and prior bytes. These counts describe the tests, with no estimate of collision prevalence.

1. With Weak, base hits of 13 and 12 both display 9. Defend and End Turn give identical inputs. With one energy and Malaise the [combat correction](../../../experiments/silent_online/public_ppo/schema12_effects.py) instead predicts incoming damage of 9 and 8. The board remains identical. The [intent record](../../../experiments/silent_online/public_ppo/schema12_features.py) drops the base value before packing.
2. Swapping 10 and 6 damage between two 8 HP enemies changes which one would die in the local preview. The area attack aggregates match. With a targeted Strike, both target documents change.
3. The same swap on an unplayable Strike disappears. Removing all unplayable previews also preserved all 46 applicable archived menus, including nine where a preview differed from card damage. In contrast, the four multi-target area menus all had equal damage per enemy.
4. Changing front to back on a reviving segment preserves the phase summary.
5. Sharp and Spiral produce identical deck records when the other public fields agree. Their enchantment prompts have distinct typed channels. The exhaustive test over the 24 prompt labels found four equal-record groups, including mock or deprecated labels. No claim is made about compatible cards or natural amounts.
6. Two different synthetic +1 changes to Finisher's preview variables `calculationbase` and `calculationextra` leave the same aggregate upgrade deltas. The normal damage delta is held fixed.
7. Editing only option prose preserves the structured values. This is a control for text omission. No naturally inconsistent option is asserted.

### Priority and next check

Removing every attack base value preserved complete inputs in 285 of the 294 applicable multi-choice combat decisions. Nine had changed candidates. Removal alone cannot establish that two plausible numbers collide. In a separate test, select the first attack in each menu with Weak as its only power, no player Vulnerable or Tainted and no Paper Krane, where an adjacent integer gives the same displayed hit under the 0.75 multiplier. Five modified frames passed this filter and all five collided. The changed hits are counterfactual. Several frames share a fight. The report lists zero-based frame numbers.

The optional [prototype](../../../experiments/silent_online/public_ppo/mechanic_audit_intents.py) returns an FP32 presence bit and base damage aligned with each live intent row. Missing and zero are distinct. It separated all five modified frames and the constructed Weak pair. The default returns the baseline and no array. The prototype leaves the original bytes intact in both modes. No model consumes it, and it has no effect on deck attention or ARCH-09.

Before considering a model port, check independent saved fights for naturally different base hits under matching displayed damage, powers, monster and public history. Verify that the value is available under the intended public information rules. Require a reproducible difference in actionable forecasts or paired continuations beyond what the existing candidates already expose. If only redundant values or artificial pairs remain, park the proposal. Also look for unequal area hits on enemies with different threats before funding a per-target representation.

## Reproduce

Run from the repository root in a disposable low-priority PowerShell session with Python 3.14, NumPy and pytest, outside timed work. The patch directory selects the vocabulary only. Use a fresh process with other policy experiments unset. The [certified Python helpers](../../../experiments/silent_online/public_ppo/strategy_cases.py) must be present in their pinned local source tree. No simulator or learner is imported. The archive mode also needs the local `artifacts/pimc-tuning-v16916/inputs.pkl` matching the [existing SHA-256](../../../experiments/silent_online/public_ppo/audit_schema13.py). The checksum is checked before loading. No alternate pickle is accepted.

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'Idle'
$p = "experiments/silent_online/public_ppo"
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$env:PUBLIC_MODEL_SCHEMA = "13"
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path "$p/patch-v0114").Path
$env:PUBLIC_COMMIT_SMITH = "1"
$env:PUBLIC_SCHEMA13_FASTWIRE = "0"
py -3.14 -B "$p/mechanic_audit.py" --archive
py -3.14 -B -m pytest -p no:cacheprovider -q "$p/test_mechanic_audit.py"
```

Omit `--archive` for the ID and constructed probes alone. Use `--models` to include the full per-ID index with links to the sampled fields by key. Both commands print JSON. The [16 regression checks](../../../experiments/silent_online/public_ppo/test_mechanic_audit.py) passed without skips on this workstation with both the Python path and the installed source-checked `_schema12_wire_v4` extension selected by `PUBLIC_SCHEMA13_FASTWIRE=1`. The two runs matched the committed report. This comparison checks the measured responses and fixture assertions. It does not certify every possible wire byte across backends.
