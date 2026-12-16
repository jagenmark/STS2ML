# Solver-guided practice pilot

The v16128 supervised restart selects gap15936-v1 on ARCH-14. The name
identifies the opening panel. Final policy comparisons used EMA **v16080**
(SHA-256 5822ee04cf403dc528a4f9e5258b177e83491bccdae856979d6d8acfa237dc5a).

## What was measured

Omarchy used six low-priority CPU workers. The initial screen selected 28
fights from 12 new greedy v15936 games. A focused batch of 12 further games
added ten fights. Across both batches, 18 games contributed 38 starts.
On the five selected matchups we reran v16080 on 18 openings from ten games.
Each opening had an exact simulator reset, one greedy attempt, five sampled
attempts with separate action RNG and one verified perfect-information
CombatSolver line. The solver and the game RNG were held fixed. The saved
location must be normalized to a tuple when restoring boss two from JSON.
Private results are in artifacts/gap16080-pairs.json.

| Encounter | Starts | Greedy alive | Solver alive | Mean HP left, greedy / solver |
|---|---:|---:|---:|---:|
| Aeonglass | 4 | 2 | 3 | 17.25 / 35.5 |
| Test Subject | 4 | 0 | 2 | 0 / 14.25 |
| Queen with Torch Head Amalgam | 3 | 3 | 3 | 34.33 / 41 |
| Crusher and Rocket | 4 | 4 | 4 | 43.25 / 48.5 |
| The Insatiable | 3 | 2 | 2 | 29 / 28 |

Deaths count as zero HP. Sampled survived 56 of 90 attempts. Results are
clustered by game. This screens hypotheses only. Hidden information, potion
spending and limited solver budget can all affect the ranking. The two
solver losses against Test Subject started at 8 and 31 HP. The rescues
started at 55 and 65 HP. The half-health split uses existing bins.
Crusher and Rocket is an exploratory replay choice based on 8 deaths in 53
greedy encounters and about 40 HP lost on average in the full v16080 panel.
The Insatiable had only one death in 57 and is excluded from targeting.

## Live allocation and verification

Six reserved lanes still supply 12,288 decisions per update. Within these,
target 40% real-deck boss practice (Aeonglass, Queen, Test Subject at or
above half HP), 20% full training-seed replays (lower-HP Test Subject or
Crusher and Rocket), 20% human decks and 20% ordinary exploration.
Shares are soft. Checkpointed deficits account for actual decisions. Active
episodes finish first, supply can run out and boss chains remain intact.
Replay starts at floor one with current sampling, normal rewards and full
game mode. The same encounter need not recur. No recursive tickets or eval
seeds are allowed. Solver actions and private knowledge never enter training.

Check practice_selection.gap_{target,seed,human,explore}_rows, seed_starts,
gap_seed_from_* and gap_seed_reached_* (any eligible encounter reached).
Fresh terminals equal terminal minus practice_episodes minus seed_replay_episodes.
Compare later fresh encounters and paired EMA panels for death rate, HP loss,
potions and full wins. Record realized exposure. A before/after trend alone
cannot establish training benefit. Preserve v16128 as the pre-change boundary.
Never remove gap markers from newer checkpoints. Any rollback requires an
explicit decision and the matching old code and checkpoint.
