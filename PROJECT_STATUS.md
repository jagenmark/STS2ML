# STS2ML project status

**Schema 15 main · scratch mode**

Astra owns operations and recovery. The 26 December 2026 check confirmed scratch training with six practice lanes. The [initial screen](docs/evidence/scratch01.json) ended at v512 without practice. Keep its results separate from the continuing run.

[Inspect the run](docs/windows-workstation.md#inspect-an-existing-run) for current progress and [check the selected mode](docs/windows-workstation.md#run-settings) before operating it. The earlier [v512 disk incident](docs/evidence/cross01/README.md) concerned the legacy run. Keep that branch and Schema 13 and 14 stopped.

**Approved batch and rate change (SCRATCH-03, 28 December)**

Keep the existing supervisor, scratch mode, six practice lanes and the original 4,096-row protocol and launch argument. These specify the initial geometry. The learner schedules 8,192 effective rows and both rates at 0.0002 starting with v4608 → v4609 after the normal panel. The GNS-02 replay was cancelled. No STOP or manual restart is needed. Verify metrics for budget update 4609 show 24 steps, 512 micro rows and two epochs. Check v4672 for 222,720 cumulative steps and the switch after v4608. Preserve all prior checkpoints and optimizer state.

**Earlier LR change (SCRATCH-02, 27 December)**

Keep the normal scratch supervisor, six practice lanes and 4,096 effective rows. The v3072 checkpoint and its scheduled evaluation use the original weights trained at 2e-4. From v3072 → v3073 through v4608 the learner sets Adam and NorMuon to 1.5e-4 on every update, including after recovery. Keep the original protocol and supervisor peak settings at 2e-4. Verify actual rates in the metrics row with `version=3072`, `budget_update=3073`, fields `lr` and `normuon_lr`, then in the next checkpoint clock. No manual restart is needed.

**Next review**

Compare fresh outcomes with paired milestone evaluations under the [roadmap](docs/roadmap.md). Changes to learning, allocation or experiment scope require a user decision.

**Separate work**

The [KICK-02 comparison](docs/evidence/kick02/README.md) ended at v256. Its private continuation and paired evaluation completed at v512. The local receipts are `artifacts/helmer-kick02-256-512-20261223/status.json` and `artifacts/helmer-kick02-eval512-20261223/status.json`. Neither is a main-run checkpoint.
