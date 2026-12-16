# A combat stall after ending the turn

Replay the saved prefix and check every legal continuation against the restored public state. With v20122 a single opening changed the result from a cap to a six-decision win. An older model could still stall after the same opener. The diagnostic preserved all 33 training arrays byte for byte.

Inspect action probabilities, enemy HP and repeated sequences before changing legal moves. A short teacher horizon may value an opening whose continuation reaches the cap. This case does not explain the overall win-rate decline.

The [REG-04 replays](schema13-ppo-start.md#five-capped-games) independently located five more caps in the same Act 3 elite encounter. All five ended with Spectral Knight alone.

An independent [PIMC replay](../pimc/pimc-quality-v22016.md#what-the-independent-replay-established) of seed 6740558 with v22016 also reached the cap with Spectral Knight alone at one HP. Only Backflip and Dodge and Roll remained in the active piles. Potion use was legal. This observation leaves the last opportunity to deal damage unresolved.

## Losing the last attack against Spectral Knight

All five [reproduced caps](schema13-ppo-start.md#five-capped-games) in B (v22290 EMA) occurred against Knight Gang. Spectral Knight's Hex makes cards Ethereal. Ending a turn with an unplayed Ethereal card exhausts it for the fight. Defense kept working after the last attack disappeared. The player's HP stayed constant from each decision below to the cap, with 2,163–2,339 further decisions in each game. These are counts of decisions across turns. The game continued advancing.

| Index | Turn | Step | Enemy HP | Last attack offered | Sampled action | Chance of that action | Result of changing one choice |
|---|---:|---:|---:|---|---|---:|---|
| 8347056 | 9 | 662 | 4 | Neutralize | End turn | 25.26% | 3 damage, then 1 poison. Card reward at 23 HP |
| 8347379 | 30 | 836 | 37 | Neutralize+ | End turn | 9.37% | 6 damage. Next turn at 31 enemy HP |
| 8348222 | 23 | 832 | 2 | Neutralize+ | End turn | 86.44% | 8 damage preview. Immediate card reward at 46 HP |
| 8350483 | 10 | 660 | 39 | Dash | Leg Sweep | 61.15% | No branch here. Earlier poison alternative below |
| 8350721 | 16 | 728 | 5 | Neutralize+ | End turn | 89.77% | 8 damage preview. Immediate card reward at 57 HP |

The four Neutralize cases had exactly one card in hand. It was playable, cost zero, and was marked Ethereal. The remaining draw and discard piles held only defense and draw cards. In the first two cases sampling chose a less likely end turn. In the other two, end turn was already the most likely choice despite an available kill. Both had zero energy. A greedy rule alone would miss both kills at these exact positions. That observation does not establish an energy-related bug or predict which positions a greedy player would reach.

**The Dash case followed a different sequence.** In 8350483 the player had 5 HP, Confused and no potions. On turn 9, Dash killed Flail Knight. On turn 10, Leg Sweep consumed all three energy with Dash still in hand. The only legal next choice was end turn. From step 660 the player alternated Leg Sweep and end turn exactly 1,170 times. The probe changed the earlier step 657 to Deadly Poison on Spectral Knight instead of Dash on Flail Knight. The player died that turn. Whether choosing Dash on turn 10 would have won is unknown.

**One player still had damage available.** In 8350721 the two potions were Fire Potion and Potion-Shaped Rock. All 2,271 subsequent menus offered two potion actions. Their combined probability never exceeded 0.074%. The player used neither. Enemy HP fell from 5 to 4 after leaving Neutralize unplayed and from 4 to 3 after leaving Backflip unplayed on turn 540, consistent with Forgotten Soul triggering on exhaust. No potion was forced. The other four inventories contained a Block Potion, Fairy in a Bottle, two Hearts of Iron or nothing. A long stretch without an attack card is insufficient grounds for declaring a forced loss.

### Verification and decision

The [branch receipts](../../evidence/knight-stalls-v22290.json) record the hands, powers, inventories, piles, decision probabilities and follow-up states. Step numbers are zero-based and refer to the full run. Each original replay matched all 16 receipts in its block. For the diagnostic, use the same local `strength1/eval/B-{first}` manifests, v22290 EMA, two lanes, sampling at temperature 1 and the [REG-04 observer](../../../experiments/silent_online/public_ppo/clip_cap_report.py). Play from the original block start. Consume the ordinary random draw even at the changed action. Require every recorded Act 3 elite observation through that point to agree, including the sampled action and its menu. Matched observation counts were 147, 289, 128, 40 and 80 in table order.

The local `artifacts/clip-reference-v21618/knight_branch.py` selected the alternative by card ID and Spectral Knight's live target index. Resume ordinary selection until combat exits or the turn changes. The first runner expected a subsequent decision and failed to record the terminal outcome in 8350483. The corrected runner also captures the terminal receipt. No new seed, alternative action or evaluation outcome was substituted. Only the original results count toward the strength comparison.

**Three verified combat wins were missed.** These cases were selected because the original run hit the cap. They provide no estimate of the effect on full wins or of the PPO change. Keep the 3,000-decision rule. First audit missed immediate kills on unselected saved boards, including zero-cost attacks at zero energy, poison at turn end and potion actions. Compare legal engine outcomes, encoded previews and policy probabilities before proposing a change. Treat loss of the last recurring damage source as a separate question.

## Traces at the cap

| Version | Floor | Source | Final repeated sequence | Repeats |
|---|---:|---|---|---:|
| v20163 | 43 | Fresh run | Play card, end turn | 770 |
| v20168 | 45 | Seed-replay | No short sequence found | – |
| v20170 | 42 | Fresh run | No short sequence found | – |
| v20197 | 46 | Fresh run | End turn, play card | 389 |
| v20209 | 43 | Fresh run | Play card | 1 357 |
| v20275 | 40 | Fresh run | No short sequence found | – |
| v20309 | 42 | Fresh run | End turn, play card | 552 |

## Alternative first moves

| Opening | EMA v18816 | EMA v20122 |
|---|---|---|
| End turn | Cap after 2 374 decisions, enemy at 16 HP | Cap after 2 374 decisions, enemy at 16 HP |
| Neutralize+ | Cap after 2 374 decisions, enemy at 8 HP | Win after 6 decisions without potion |
| Mazaleth’s Gift | Cap after 2 374 decisions, enemy at 16 HP | Win after 7 decisions with one potion |

## End-turn preference

| EMA | End turn probability on turn 11 | Value after end turn |
|---|---:|---:|
| v18816 | 47.61 % | +4.851 |
| v19072 | 21.49 % | +4.835 |
| v19771 | 2.40 % | +3.734 |
| v20122 | 1.35 % | +4.316 |

## Evidence and related work

- [schema13-campfire.md](schema13-campfire.md)
- [decision-training-v20122-v20318.json](../../evidence/decision-training-v20122-v20318.json)
- [decision-stall-receipts.json](../../evidence/decision-stall-receipts.json)
- [check_combat_stall.py](../../../experiments/silent_online/public_ppo/check_combat_stall.py)
- [decision-stall-v18816.json](../../evidence/decision-stall-v18816.json)
- [decision-stall-v20122.json](../../evidence/decision-stall-v20122.json)
- [check_stall_search.py](../../../experiments/silent_online/public_ppo/check_stall_search.py)
- [pimc-stall-v18816.json](../../evidence/pimc-stall-v18816.json)
- [pimc-stall-v20122.json](../../evidence/pimc-stall-v20122.json)
- [ppo_actor.py](../../../experiments/silent_online/public_ppo/ppo_actor.py)
- [decision-step-limit-combat-smoke.json](../../evidence/decision-step-limit-combat-smoke.json)
- [check_step_limit_receipt.py](../../../experiments/silent_online/public_ppo/check_step_limit_receipt.py)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots'
$out = "$lab/stall-recheck"
New-Item -ItemType Directory -Path $out -ErrorAction Stop
$i = "$lab/variants-v19072/inputs"
$f = (Get-ChildItem -LiteralPath $i -Filter 'root-18884-entry-c2da*.z').FullName
$g = (Get-ChildItem -LiteralPath $i -Filter 'root-18884-current-a55f7*.z').FullName
$old = "$lab/feedback-v18560/checkpoints/v18816.npz"
$ck = "$lab/cap-combat-v20122/v20122.npz"

$env:PUBLIC_MODEL_SCHEMA = '13'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_COMMIT_SMITH = '1'
$env:PUBLIC_PREFIGHT_HEAD = '1'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_ACTOR_LANES = '4'
$env:DOTNET_TieredCompilation = '0'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast16').Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path 'artifacts/public-ppo-schema13-fp32/schema13_tokens7.dll').Path

py -3.14 -B "$p/decision_training.py" "$out/period.json" 20122 20318
py -3.14 -B "$p/check_step_limit_receipt.py" "$out/smoke.json" $ck
py -3.14 -B "$p/check_combat_stall.py" "$out/stall-v18816.json" $f $g $old --decision 53 --line 0 1 1 --all-first --question
py -3.14 -B "$p/check_combat_stall.py" "$out/stall-v20122.json" $f $g $ck --decision 53 --line 0 1 1 --all-first --question --compare $old "$lab/variants-v19072/v19072.npz" "$lab/check-teacher-fast15/v19771.npz"

$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/pimc-restore-fast16-cards').Path
Remove-Item Env:PUBLIC_SCHEMA13_DLL -ErrorAction SilentlyContinue
py -3.14 -B "$p/check_stall_search.py" "$out/search-v18816.json" "$out/stall-v18816.json" $old --runtime $env:PUBLIC_PATCH_RUNTIME
py -3.14 -B "$p/check_stall_search.py" "$out/search-v20122.json" "$out/stall-v20122.json" $ck --runtime $env:PUBLIC_PATCH_RUNTIME
```

For the full original lab notes, use `git show 27c805f1e846:docs/schema13-combat-stall.md`.
