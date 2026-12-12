# REG-05 · Was the ordinary EMA stronger at v22016?

## Decision before evaluation

The [REG-04 follow-up](schema13-ppo-start.md#next-decision-and-reproduction) selected the only intermediate checkpoint in the private A trajectory before playing this panel. It was saved after 398 updates (2,130 seconds) in the [original fixed-time comparison](schema13-ppo-strength.md). The starting and final results and the training trajectory are already known. No checkpoint search or new training is part of this test.

Use the same 4,096 TIME1129_EVAL indices 8347000–8351095 and the frozen evaluator from A. Keep fast18b, trial8, seeded acts, binding Smith, sampling at temperature one in both domains, two lanes per worker, 16 games per block and 128 per assignment. Keep all caps as losses. Match each manifest to its starting counterpart except for the checkpoint path and digest. Require the complete seed set, common opening acts and verified weights, source, binaries, protocol and receipts. No inference from partial totals.

The primary comparison is v22016 minus v21618 in wins per start. A strictly positive lower endpoint of the paired 95% percentile interval (20,000 draws, RNG seed 17664) favors an independent ordinary-PPO replication with fixed intermediate and final evaluations on fresh seeds. Otherwise prioritize checkpoint selection and leave persistence unresolved. Compare v22293 minus v22016 descriptively. Preserve the REG-02 choice of objective and the manual main pause. No further run or promotion is authorized.

The [private collector](../scripts/reg05_collect.py) uses the workstation's frozen start evaluator and sampling wrapper as templates. The only approved engine window is 22:07–22:25 Stockholm time on 12 December 2026. Use up to eight groups of two lanes with no concurrent benchmark, game or learner. Keep 23.3 GiB free, check an additional margin between blocks and stop admitting work 90 seconds before the end. Stop for altered inputs, a pause change, low resources, missing receipts or a host failure. Store only a separate model copy and evaluation outputs under `artifacts/reg04-ema-v22016`.
