# How to decide whether a change helps

The primary result is the fraction of complete Silent A10 runs won on unseen seeds. Report the game version, checkpoint, sample size and uncertainty with every claim. Training win rate monitors behavior. It mixes changing weights and opponents and cannot select a release by itself.

## Before a comparison

- Freeze the base checkpoint, raw weights, EMA shadow and optimizer state for training branches. Change one factor. Record the runtime, actor DLL, schema, policy options, reward version, act list, sampling rule and decision cap. Keep the same campfire rule across arms.
- Declare the primary endpoint, compute budget, checkpoints to inspect, acceptable cost and promotion criterion. Choose the number of seed pairs for a meaningful effect. Reserve an untouched final panel. The recurring 192 seeds serve as diagnostics.
- Separate model selection from search tuning. Report raw and EMA weights separately. Greedy takes the highest score. Sampling draws from the distribution. A switch between them changes the player.
- Keep the live learner as the sole GPU job. Follow the [operating rules](../AGENTS.md) for controlled training windows. See [CPU evaluation](schema13-evaluation.md).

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

A mechanics test verifies correctness. A pilot establishes feasibility. A sufficiently powered comparison can support adoption. Record unresolved results and the next discriminating test in the [register](experiments/README.md). Historical [Silent](silent-training-v17941.md) and [PIMC](pimc-heldout-v8727.md) studies used different setups.
