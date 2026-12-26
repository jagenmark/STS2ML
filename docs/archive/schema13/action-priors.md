# Fixed action offsets and learned preferences

The [encoder](../../../experiments/silent_online/public_ppo/numeric.py#L209) gives card play +1.20, end turn −1.20 and potion use −0.15. Each successive menu slot loses 0.015. These terms change sampling and which actions compete in search. Both actor and learner use the adjusted distribution. The offsets alone do not indicate a PPO ratio bug.

## ARCH-02 · How much did the network adapt?

In the [v17664 follow-up](schema13-followup-v17664.md), the no-type arm trained for 8,192 decisions with small minibatches. In each original combat menu with both choices, select the highest-probability playable card action in the initial control. Keep the exact same card and target across both final policies.

For each menu compute log P(card)/P(end turn) as the logarithm of the probability ratio. Subtract the final control log ratio from the final no-type log ratio, then add 2.40 to remove the known mechanical change. Both branches retain position costs.

The mean shift toward card play was 2.142 logits, median 1.897, positive on 290 of 308 eligible menus. These are correlated observations from one fork. Different rollouts and ordinary optimization noise can also move the gap. This neither establishes a harmful bias nor justifies an immediate production switch.

Reproduce from the local pilot files with Python from the repository root.

```python
import json
import math
import statistics
from pathlib import Path

root = Path("artifacts/schema13-pilots/v17664-followup")
before, control, treatment = [
    json.loads((root / path).read_text(encoding="utf-8"))
    for path in ("control/pre.json", "control/post.json", "kind/post.json")
]
shifts = []
for key, menu in before.items():
    actions = menu["mass"]
    cards = [a for a in actions if a.startswith("play_card/")]
    if menu["phase"] != "combat_play" or not cards or "end_turn/{}" not in actions:
        continue
    card = max(cards, key=actions.get)
    def gap(model):
        mass = model[key]["mass"]
        return math.log(mass[card] / mass["end_turn/{}"])
    shifts.append(gap(treatment) - gap(control) + 2.4)
print(len(shifts), statistics.mean(shifts), statistics.median(shifts), sum(x > 0 for x in shifts))
```

## Type comparison after ARCH-03

1. On recent raw and EMA checkpoints, multiply type offsets by 1, 0.75, 0.5, 0.25 and 0. Reweight saved action probabilities by exp((scale − 1) × type offset) and normalize within each menu. Include potion actions outside combat. Check actual paired continuations on changed actions and a random control sample.
2. Hold positions fixed. Compare sampled EMA without search on new seeds. Include energy left at end turn, missed lethal moves and potion use as secondary diagnostics.
3. Review the position-only stage before authorizing the type stage. An earlier proposal compared abrupt removal, withdrawal over 128 generations and two controls. Retain it as a causal follow-up if adaptation is unclear.

## ARCH-03 · Separate menu order from action type

The [audit](schema13-policy-audit.md) found 13 changed first choices in 50 large selections. Independently vary the penalty and visible index for interchangeable options. Preserve legal engine indices and compare the same physical move after permutation. Keep meaningful order intact.

**Run ARCH-03 before ARCH-02.** In the same 192 v20630 EMA routes, restrict single-card menus to those offering Strike. Strike appeared first in 598/598 upgrades, 53/54 transforms and 148/191 removals. Count each recorded step once, excluding multi-card combinations. The order can favor Strike systematically. Whether this helps depends on the decision.

1. Sample fresh menus by purpose and size. Compare matched continuations where the preferred card or combination changes, plus random controls. Distinguish equivalent copies from distinct effects. Add a regression test with the penalty disabled. Permute candidate rows while retaining features and engine bindings, undo the permutation and compare probabilities within numerical tolerance. Test visible index features separately.
2. After the [stability review](schema13-critic-stability.md), consider the staged migration below. The earlier three-arm design (unchanged, abrupt, gradual) remains available if a controlled comparison is needed.
3. Track recovery against the pre-change baseline. A single trajectory cannot isolate the effect of withdrawal or determine how training from scratch would have differed. Use [paired evaluation](../../evaluation.md) before claiming equivalent strength.

## Prepared migration (inactive)

[Implementation](../../../experiments/silent_online/public_ppo/prior_withdrawal.py) and [CPU tests](../../../experiments/silent_online/public_ppo/test_prior_withdrawal.py). This is an opt-in Schema 13 continuation. The first stage never triggers the second. Keep the existing runtime, topology, menu rules and other training settings. Do not mix this with static prior overrides, unordered rewards, direct Smith or expert feedback.

1. After approval, use a published boundary with the normal supervisor. Set only `PUBLIC_WITHDRAW_POSITION_FROM` to the exact decimal resume generation for the initial launch. The position multiplier falls linearly from one at that checkpoint to zero 128 publications later. Observe at least 256 further generations. Inspect upgrade, remove and transform choices by menu size, including duplicate cards.
2. After a separate review, set only `PUBLIC_WITHDRAW_TYPE_FROM` to the new resume generation. All three type bonuses scale to zero over 256 publications. Review at least 512 further generations. Check unused energy, early turn endings, potions and missed lethal plays. Observation windows are review points. The supervisor continues until its normal stop conditions.
3. For either stage update [Active Main Run](../../windows-workstation.md#run-settings), monitoring jobs and the register at activation. Check entropy, critic stability and fresh full-run win trends against comparable windows. Investigate persistent degradation before advancing. Use paired fresh seeds for strength claims. No performance threshold or recovery time has been established.

The [supervisor](../../../experiments/silent_online/public_ppo/ppo_long.py) archives a verified `prior-backup-vN` next to the training directory before changing the protocol. Check free disk space for the optimizer, both pinned policies and the boundary. For later restarts omit the markers and use `--continue`. The saved `prior_withdrawal` origins persist. To recover, stop gracefully, clear both markers, and resume the backup into a fresh output directory with `--resume-from <backup-directory> --resume-generation N` and matching launch settings. Keep the original artifacts.

Each new checkpoint stores `action_prior_scales` in position, type order. Older checkpoints default to one for both. Compare `behavior_prior_scales` against the behavior version and `published_prior_scales` against the new checkpoint. Overlap can delay collection by one generation. The learner consumes the exact saved prior vector and behavior log probability. EMA and raw evaluation use the same checkpoint scales, including PIMC v2 lanes. Offline scripts calling the encoder directly must apply the checkpoint scales before inference. Visible indices and engine bindings stay intact.

## External reference and follow-ups

The [AlphaDefect Silent model](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py) scores candidates with learned features. The reviewed scoring path showed no equivalent fixed offsets. That does not predict the effect of removing ours.

Compare EMA in units of decisions. Our [learner](../../../experiments/silent_online/public_ppo/ppo_learner.py#L828) updates after each optimizer step. The [Silent training loop](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/train.py) averages per publication. At 0.999 decay the half-life is about 693 averaging events. Test longer shadow averages separately from critic changes. For [combat practice](../../ideas.md), separate volume, selection and rewards. Validate win calibration before prioritizing uncertain bosses.

## Frozen diagnostic at v21248

The [CPU receipt](../../evidence/frozen-offsets-v21248.json) uses one older v16916 trajectory with 358 non-forced combat decisions, rescored by four newer checkpoints, raw and EMA. These are repeated states, not independent games. Holding the candidate list and position term fixed, reducing the type offsets in v21248 EMA gave the following results.

| Type scale | Mean probability of ending the turn | Changed first choices | Newly prefer ending |
| --- | ---: | ---: | ---: |
| 100% | 16.89% | 0 | 0 |
| 75% | 17.70% | 4 | 3 |
| 50% | 18.73% | 10 | 9 |
| 25% | 20.00% | 16 | 15 |
| 0% | 21.53% | 19 | 18 |

The [probe](../../../experiments/silent_online/public_ppo/frozen_offsets.py) subtracts the encoded offset from each logit before softmax. It validates the zero-scale case against direct native scoring on the first batch. Repeat using the native Schema 13 CPU environment from the [run guide](../../../AGENTS.md), binding Smith only, one OpenBLAS thread and the listed local checkpoint files. Run `py -3.14 -B experiments/silent_online/public_ppo/frozen_offsets.py`. The older trajectory is hash checked.

Separately, remove only the position cost on the 192 recorded v20630 EMA routes. Use bounds for probability rounding before counting changed winners. The top action changed on 61 of 1,084 card selections, including 7 of 12 with at least 64 choices (3/6 Smith, 1/3 removal, 3/3 transform). It changed on 5 of 2,576 card reward screens. An action can lose first place without changing the sampled action. The bounds identify a change, not necessarily its exact replacement.

Use matched continuations on independent recent fights and large card menus before deciding on training. Keep the two interventions separate. The goal is to remove unnecessary manual rules if strength is preserved. No acceptable loss margin has been agreed.
