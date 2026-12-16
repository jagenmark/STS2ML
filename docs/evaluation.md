# How to decide whether a change helps

The primary result is the fraction of complete Silent A10 runs won on unseen seeds. Report the game version, checkpoint, sample size and uncertainty with every claim. Training win rate monitors behavior. It mixes changing weights and opponents and cannot select a release by itself.

## Before a comparison

- Freeze the base checkpoint, raw weights, EMA shadow and optimizer state for training branches. Change one factor. Record the runtime, actor DLL, schema, policy options, reward version, act list, sampling rule and decision cap. Keep the same campfire rule across arms.
- Declare the primary endpoint, compute budget, checkpoints to inspect, acceptable cost and promotion criterion. Choose the number of seed pairs for a meaningful effect. Reserve an untouched final panel. The recurring 192 seeds serve as diagnostics.
- Separate model selection from search tuning. Report raw and EMA weights separately. Greedy takes the highest score. Sampling draws from the distribution. A switch between them changes the player.
- Keep the live learner as the sole GPU job. Follow the [operating rules](../AGENTS.md) for controlled training windows. See [CPU evaluation](archive/schema13/schema13-evaluation.md).

## What to report

| Question | Measurement | Common error |
| --- | --- | --- |
| Did the model improve? | Wins, losses and changed outcomes on paired seeds, paired 95% interval for the difference | Treating repeated evaluations on development seeds as blind tests |
| Does search help? | Same model without and with search under a fixed time or simulation budget | Crediting a better checkpoint to search |
| Is learning faster? | Compare equal training decisions and equal elapsed time from the same start | Counting only actor throughput |
| Did practice transfer? | Fresh full-run wins, boss reach, boss wins conditional on reach, HP and potions | Scoring the fights used for training |
| Can advice keep up? | Distinct verified pairs used per update, age at use, policy drift, expiry, queue depth, CPU/RAM and PPO slowdown | Counting a repeated pair as new advice |

Keep seeds paired when resampling. With few or no discordant pairs, report counts and a sparse-data interval. A zero-width empirical bootstrap cannot establish equivalence. Replicate training forks before generalizing across training runs.

Count decision caps as losses under the current protocol. Report host faults separately and retain failed receipts. Separate reaching a boss room from receiving a playable turn. For training curves, split fresh runs, seed replay and isolated fights and use blocks of neighboring updates to account for shared weights.

## Reading results

A mechanics test verifies correctness. A pilot establishes feasibility. A sufficiently powered comparison can support adoption. Record unresolved results and the next discriminating test in the [register](experiments/README.md). Historical [Silent](archive/schema13/silent-training-v17941.md) and [PIMC](archive/pimc/pimc-heldout-v8727.md) studies used different setups.

## EMA-01 · Separate evaluation noise from model drift

Use fresh training games in fixed decision windows to track the learning trend, split by act, map and policy rule. The repeating 192-seed panel is especially useful for behavior. Record upgrade versus rest per eligible visit, purchases and removals per shop, cards taken per offer, elite routes per eligible fork and encounter failures per arrival. Break down outcomes by act, remaining HP and resources. Keep sampled and greedy results separate.

Repeat sampled evaluation of the same frozen weights with different action RNG streams on identical game seeds to estimate sampling variation. Compare neighboring checkpoints using common game seeds and matched policy randomness. Report changed outcomes and paired intervals. Longer EMA can smooth policy drift but cannot remove finite-panel noise. Use a reserved panel to decide on deployment.

### Offline weight preparation

The [shadow builder](../experiments/silent_online/public_ppo/ema_horizons.py) reads a contiguous sequence of offline Schema 13 snapshots with the current 48 optimizer steps per 24,576 decisions. It initializes three shadows from the first EMA, then updates using each publication's raw weights with decay 2^(-24576/H) for half-lives H of 2, 8 and 32 million decisions. The controls are the last raw policy and its original minibatch EMA. Publication averaging differs from minibatch averaging even at equal half-life.

Run `py -3.14 experiments/silent_online/public_ppo/ema_horizons.py SOURCE FIRST LAST OUTPUT` with inclusive integer versions, an isolated source and a fresh output directory. Evaluate only the EMA fields of the generated copies. Never resume training from them. Use the manifest to quantify residual influence from the initial weights. Do not treat sparse historical snapshots as consecutive updates.

The v21247–21248 smoke test loaded all three variants through the EMA evaluation reader and verified every shadow tensor against the analytic one-step update. This checks arithmetic only. A long prospective comparison needs an uninterrupted source or a rolling accumulator before pruning. Measure that cost before adding live collection.
