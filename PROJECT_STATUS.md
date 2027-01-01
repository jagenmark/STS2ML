# STS2ML project status

**Schema 15 main · scratch mode**

Astra owns operations and recovery. The 26 December 2026 check confirmed scratch training with six practice lanes. The [initial screen](docs/evidence/scratch01.json) ended at v512 without practice. Keep its results separate from the continuing run.

[Inspect the run](docs/windows-workstation.md#inspect-an-existing-run) for current progress and [check the selected mode](docs/windows-workstation.md#run-settings) before operating it. The earlier [v512 disk incident](docs/evidence/cross01/README.md) concerned the legacy run. Keep that branch and Schema 13 and 14 stopped.

**Approved LR change (SCRATCH-05, 29 December)**

The v7168 checkpoint retains 1.5e-4 and 282,624 optimizer steps. Starting with update 7169, including after recovery, set both Adam and NorMuon to 1.25e-4. Keep the existing scratch supervisor and launch peaks, six practice lanes, 8,192 effective rows, 512 micro rows, two epochs and all optimizer state. Preserve the optimization window and its restart ownership. Verify both metrics rates at 0.000125 with 24 steps and check v7232 for 284,160 cumulative steps.

**Earlier LR change (SCRATCH-04, 28 December)**

Keep the existing supervisor, scratch mode, six practice lanes, 8,192 effective rows (from the original 4,096-row protocol and launch argument), and all optimizer state. The v6144 checkpoint and its scheduled evaluation use weights trained at 2e-4. Starting with v6144 → v6145 after the normal panel, the learner sets both Adam and NorMuon to 1.5e-4 through v7168 while keeping 8,192 effective rows (24 steps, 512 micro rows, two epochs) and activating gap-v9 on the new segment. No STOP or manual restart is needed. Verify metrics for budget update 6145 show `lr=0.00015`, `normuon_lr=0.00015` and 24 steps, and check v6208 for 259,584 cumulative steps and 1.5e-4 in its checkpoint clock.

**Earlier batch and rate change (SCRATCH-03, 28 December)**

Keep the existing supervisor, scratch mode, six practice lanes and the original 4,096-row protocol and launch argument. These specify the initial geometry. From v4608 → v4609 through v6144 the learner scheduled 8,192 effective rows and both rates at 0.0002. The GNS-02 replay was cancelled. Preserve all prior checkpoints and optimizer state.

**Earlier LR change (SCRATCH-02, 27 December)**

Keep the normal scratch supervisor, six practice lanes and 4,096 effective rows. The v3072 checkpoint and its scheduled evaluation use the original weights trained at 2e-4. From v3072 → v3073 through v4608 the learner sets Adam and NorMuon to 1.5e-4 on every update, including after recovery. Keep the original protocol and supervisor peak settings at 2e-4. Verify actual rates in the metrics row with `version=3072`, `budget_update=3073`, fields `lr` and `normuon_lr`, then in the next checkpoint clock. No manual restart is needed.

**One-time v7168 evaluation (GROUP-01)**

After the standard panel and exports, the [scratch evaluator](scripts/schema15_scratch_eval.py) consumes `artifacts/s15-two-stage-v2-v7168-request/pending.json` under the same lock. Allow an extra 576 CPU games before training continues. Check the supervisor log for paired seed progress every eight seeds and the request directory for `started.json`, then `completed.json` (report path and digest) or `failed.json`. The private comparison never replaces standard results. Check failures or an incomplete claim before any retry.

**Next review**

Compare fresh outcomes with paired milestone evaluations under the [roadmap](docs/roadmap.md). Changes to learning, allocation or experiment scope require a user decision.

**Separate work**

The [KICK-02 comparison](docs/evidence/kick02/README.md) ended at v256. Its private continuation and paired evaluation completed at v512. The local receipts are `artifacts/helmer-kick02-256-512-20261223/status.json` and `artifacts/helmer-kick02-eval512-20261223/status.json`. Neither is a main-run checkpoint.
