# Damage available from a Silent hand

Estimate reachable damage for each visible enemy using the hand, public previews and available energy. The feature is optional. Two enemy projections may reuse the same card or energy. Never add them to infer a simultaneous kill. Unknown draws, generated cards and random effects limit certainty. Compare proposed sequences against the host before enabling a feature. Preserve model input compatibility and isolate any native build from loaded DLLs.

## Evidence and related work

- [github.com / EndTurn.cs#L258-L305](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/EndTurn.cs#L258-L305)
- [github.com / Creatures.cs#L43](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/Creatures.cs#L43)
- [github.com / Silent23.cs#L120-L136](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/Characters/Silent23.cs#L120-L136)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
py -3.14 -m pytest experiments/silent_online/public_ppo/test_hand_damage.py -q
py -3.14 experiments/silent_online/public_ppo/benchmark_hand_damage.py
```

```python
from hand_damage import estimate_hand

for idx, row in estimate_hand(state).items():
    print(idx, row.max_direct_preview, row.damage_needed, row.damage_gap,
          row.estimated_lethal, row.plays, row.warnings)
```

For the full original lab notes, use `git show 27c805f1e846:experiments/silent_online/public_ppo/hand_damage.md`.
