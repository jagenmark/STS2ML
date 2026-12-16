# Solver-guided practice pilot

## Live from v16192, gap16080-v2

Within the same 12,288 reserved decisions, use 30% real boss practice,
10% real elite practice, 20% full seed replay, 20% human and 20% exploration.
The elite bucket uses Infested Prism, Decimillipede, Mecha Knight and
Soul Nexus from the normal training bank. It follows existing ticket order,
availability and reuse limits, without equal quotas by enemy. Other buckets
can also encounter elites. Only the targeted allocation changes. Preserve
combat rewards, human recipes, ongoing fights and replay history.

On v1 restore, double debt units from fifths to tenths and move one
quarter of converted target debt to elite, retaining the integer remainder
in target. Check gap_elite_rows separately and reconcile with the four
gap_opening counters. Compare joint-survivor HP and potion actions on
matched openings and track deaths separately. The v16080 results below
motivate selection only. No solver decisions enter the policy.

## Historical baseline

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

## Elite and regular encounter follow-up, EMA v16080

[Paired results](evidence/solver-elite-v16080.csv) cover 36 distinct greedy
evaluation games, six per encounter. Pick high HP loss and mortality within
each act and room category. Shuffle sorted route candidates with Python
Random(16080), process smaller pools first and reserve nine distinct games
per encounter. Take the first six verified cases, independent of outcome.
Three solver terminal HP mismatches and one opening mismatch required
replacements. The exclusions can bias the two Act 3 elite estimates.
Verify the opening, original greedy final HP and clean solver replay.
These are evaluation seeds only. No seed or trajectory enters the bank.

Greedy survived 35/36, sampled 177/180 and solver 36/36. Solver finished
with more HP than greedy in 28, tied in five and lost HP relative to greedy
in three. The mean paired difference was +9.72 HP and +0.28 potions left.
Infested Prism had six positive differences averaging +15.5 HP. The sole
greedy death was against two Cubex Constructs and a Punch Construct.
This tests local resource use, with little information about survival.
No change to the allocation follows automatically.

### Resource cost when both survive

Count explicit potion actions from matching v16080 replays and verified
solver labels. The CSV lists sorted names with repetitions. Inventory
changes can include generation or automatic effects. Net HP loss includes
healing. Count deaths separately before restricting to joint survivors.

On all 24 elite starts both greedy and solver lived. Solver retained
10.125 more HP on average and used 14 potions versus 20. On 13 starts
with identical potion name multisets the difference was +151/13 HP,
including +84/9 when neither used any. Against sampled on the same starts
solver retained 11.15 more HP and used 70 versus 121 potions over 120
paired outcomes. Five repeats per opening are correlated. Across all six
encounters the joint-survivor counts were 35 and 177 respectively.

Prioritize Infested Prism for a resource-efficiency check. Track downstream
smiths, route choices and full-game survival on fresh games before attributing
any strategic effect. Perfect information and conditioning on actual potion
choices preclude interpreting this as a causal estimate.
