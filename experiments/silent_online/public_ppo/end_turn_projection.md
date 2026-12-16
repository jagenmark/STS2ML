# End-turn HP forecasts

Compare a public action followed by end turn with ending immediately. Preserve the difference between unknown, zero HP and confirmed death. Watch for revival, incoming hits, block, draw effects, relic triggers and start-of-turn transitions. Record coverage and exact errors separately for cards, potions and end turn. Validate against isolated restored positions with matching observation hashes. A compact encoding is a candidate for training, pending independent tests.

## Evidence and related work

- [github.com / Candidates.cs#L115-L162](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/Candidates.cs#L115-L162)
- [github.com / EndTurn.cs](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/EndTurn.cs)
- [github.com / Silent23.cs](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/Characters/Silent23.cs)
- [schema13-followup-v17664.md](../../../docs/archive/schema13/schema13-followup-v17664.md)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```python
from end_turn_projection import project_end_turn

board = project_end_turn(state, actions)
print(board.end_now.final_hp)
for action, row in zip(actions, board.choices, strict=True):
    print(action.kind, row.status, row.immediate_hp, row.immediate_block,
          row.immediate_loss, row.final_hp, row.final_loss, row.hp_saved, row.uncertain)
```

```powershell
$env:PYTHONPATH = "src"
$env:OPENBLAS_NUM_THREADS = "1"
py -3.14 -m pytest -p no:cacheprovider experiments/silent_online/public_ppo/test_end_turn_projection.py -q
py -3.14 experiments/silent_online/public_ppo/check_end_turn_projection.py
```

For the full original lab notes, use `git show 27c805f1e846:experiments/silent_online/public_ppo/end_turn_projection.md`.
