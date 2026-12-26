# Solver-guided practice pilot

This historical allocation describes the earlier pilot. Check the [Schema 15 curriculum](../experiments/silent_online/public_ppo/schema15/kickstart.py) and [live settings](windows-workstation.md#run-settings) for the current run.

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

## Decision record and repeatable follow-up

The switch was at v16192 on 16 December 2026. Helmer retains the pinned
v16192 training checkpoint and v16080 EMA. The last **measured** pre-switch
panel is v16080, 112 updates before the switch. It predates the v16128 boss
and seed pilot too. A v16192 evaluation, if available, is still pre-treatment.
The [panel archive](evidence/elite-panels.csv) records both policies, 192
identical evaluation seeds, v2 menus, ARCH-14, and a prior trend reference.
Outcome bits are in ascending panel order. No training seeds are included.

| EMA | Policy | Smith % | Removes | Elites A2 / A3 | Uses per elite A2 / A3 | Boss 1 clear | Wins |
|---|---|---:|---:|---:|---:|---:|---:|
| v15936 | greedy | 45.69 | 162 | 0.99 / 0.84 | 0.75 / 1.10 | 72 | 24 |
| v15936 | sampled | 39.04 | 85 | 0.96 / 1.01 | 0.80 / 1.01 | 33 | 5 |
| v16080 | greedy | 45.02 | 183 | 1.06 / 0.92 | 0.78 / 0.98 | 87 | 19 |
| v16080 | sampled | 37.89 | 97 | 0.96 / 0.76 | 0.90 / 0.92 | 26 | 7 |

Elites per act are conditional on reaching that act's boss. Potion use
covers all elite fights in that act, including losses. Removes are completed
shop removals over the panel. Keep route changes separate from tactical gains.

| v16080 mean HP lost among survivors | Greedy | Sampled |
|---|---:|---:|
| Infested Prism | 25.17 | 29.93 |
| Decimillipede | 22.07 | 23.55 |
| Mecha Knight | 26.07 | 44.00 |
| Soul Nexus | 18.93 | 26.65 |

### Exposure check

Local training metrics for versions [16168,16192) in segment 9fc5c4a1
and [16192,16216) in cb74d102 each contain 294,912 reserved decisions.
The latter are initial live observations pending publication. Recheck
segment ownership before using them as long-term exposure.

| Reserved decisions | Before | First 24 after |
|---|---:|---:|
| Target boss | 117984 | 88401 |
| Target elite | 0 | 29103 |
| Seed replay | 58797 | 59590 |
| Human | 59158 | 58910 |
| Exploration | 58973 | 58908 |
| All A2 elite practice across buckets | 16758 | 29055 |
| All A3 elite practice across buckets | 8430 | 14050 |

The last two rows overlap the allocation. Count rows_a2_elite and
rows_a3_elite, excluding full games. The new targeted counts were 13310
Decimillipede, 7189 Prism, 5663 Mecha Knight and 2941 Soul Nexus.
Check actual supply before changing quotas.

### Next decision

Run `py -3.14 scripts/archive/schema13/elite_followup.py VERSION` with the numeric version of
a completed paired panel. It reports changes from v16080, including gained
and lost seeds. Without arguments it reproduces the baseline CSV on stdout.
Review the first panel at or beyond v16600 (about two EMA half-lives after
the switch) and the next complete panel. Treat earlier results as provisional.

For matched combat, Helmer's private artifacts/elite-v16080-frozen.tar.gz
(SHA-256 040919150f497e7ef43688ea2561ae36b8d55bb9d2d298ff9bd664f1737365e5)
contains start, pair and verified JSON per numbered CSV case. Restore each
original opening with its prefix and RNG, check the opening digest, then
rerun greedy and five sampled attempts with NumPy default_rng seeded by
[16080, numeric evaluation index, attempt 1..5, act floor]. Preserve failed
checks as exclusions. Report deaths on all pairs, then HP and actual potion
actions on joint survivors, grouping repeats by start. Check the two regular
encounters as exploratory comparisons. Rerunning from the seed with a new
policy can change the deck before the fight.

Keep the share if resource savings recur without worse survival or a clear
boss regression. If only some elites improve, inspect exposure and reweight
within the bucket first. If savings require extra potions, inspect remaining
boss resources and whole-run outcomes before increasing. Revisit the 10%
if resource use stays flat and boss outcomes deteriorate across both panels.
Six cases per enemy and simultaneous training changes limit attribution.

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
