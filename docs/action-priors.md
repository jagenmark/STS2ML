# Fixed action offsets and learned preferences

The [encoder](../experiments/silent_online/public_ppo/numeric.py#L209) gives card play +1.20, end turn −1.20 and potion use −0.15. Each successive menu slot loses 0.015. These terms change sampling and which actions compete in search. Both actor and learner use the adjusted distribution. The offsets alone do not indicate a PPO ratio bug.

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

## Next comparison

1. On recent raw and EMA checkpoints, multiply type offsets by 1, 0.75, 0.5, 0.25 and 0. Reweight saved action probabilities by exp((scale − 1) × type offset) and normalize within each menu. Include potion actions outside combat. Check actual paired continuations on changed actions and a random control sample.
2. Hold positions fixed. Compare sampled EMA without search on new seeds. Include energy left at end turn, missed lethal moves and potion use as secondary diagnostics.
3. After the [stability review](schema13-critic-stability.md), consider two unchanged arms, abrupt removal and a 128-generation linear withdrawal. A proposed 256 generations per arm costs 25,165,824 decisions before evaluation. Keep the collection coefficient versioned, preserve behavior log probabilities and check queued rollouts. Use [paired full-run evaluation](evaluation.md) and replicate promising results. This design tests continuation from trained weights.

## ARCH-03 · Separate menu order from action type

The [audit](schema13-policy-audit.md) found 13 changed first choices in 50 large selections. Independently vary the penalty and visible index for interchangeable options. Preserve legal engine indices and compare the same physical move after permutation. Keep meaningful order intact.

## External reference and follow-ups

The [AlphaDefect Silent model](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py) scores candidates with learned features. The reviewed scoring path showed no equivalent fixed offsets. That does not predict the effect of removing ours.

Compare EMA in units of decisions. Our [learner](../experiments/silent_online/public_ppo/ppo_learner.py#L828) updates after each optimizer step. The [Silent training loop](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/train.py) averages per publication. At 0.999 decay the half-life is about 693 averaging events. Test longer shadow averages separately from critic changes. For [combat practice](ideas.md), separate volume, selection and rewards. Validate win calibration before prioritizing uncertain bosses.
