# DISTILL-01 · Offline continuation through pass 10

The subsequent [DISTILL-02 gameplay comparison](gameplay.md) used the same 192 Block 1 seeds for both students and the frozen teacher.

The user requested continuation from the original pass 6 on 2026-12-23. This is separate from the [online branches](../kick02/README.md). No fresh games, practice, seed replay or PPO updates enter this comparison.

Helmer restored 35 FIT archives and verified 18,733 files against the archive manifest, including all 14,852 indexed shards. The split contains 4,757,022 training and 242,978 validation decisions. The checkpoint, model state, Adam moments and individual step counters, CPU RNG state, trainer fingerprint, teacher, seeds and data contract were checked before the first update.

- Parent under `artifacts/s15-phase3/student-4x256x768-v2/pass-6.pt` with SHA-256 `9c3163f534b4fbfbb48cd6744bb41fb5d04512e0c85dd3ab480bf3a5a2cb383a`.
- Use Schema 15 sources from `1869d8f022021455e41da0dcdef604cad1475863` and the private continuation script in `artifacts/s15-distill-p7-20261223/resume.py`. The [trainer](../../../experiments/silent_online/public_ppo/schema15/distill_train.py) supplies shuffling, batching, loss, optimizer steps, validation and export.
- Keep BF16, the 4 × 256 × 768 model, effective batch 1,024, microbatch 512, value weight 0.5 and gradient clipping at 0.5. The original cosine schedule ended at step 27,876. Hold its final Adam rate of 0.00005 for 4,646 more steps using the pass 7 shuffle.
- Read the private run's `status.json` and compare `run/student-4x256x768-v2/pass-7.json` against the original `pass-6.json`. Keep both checkpoints and the original selection intact.

Pass 6 held-out KL was 0.101530 for combat and 0.058286 for macro, averaging 0.079908 with equal domain weights. The original gates require both KL values at or below 0.05 and every public and privileged RMSE at or below 0.25. A diagnostic export does not imply these gates passed. Better imitation alone cannot establish higher win rate or retention during PPO.

## Pass 7 and approved extension

Pass 7 completed all 4,646 updates. On the same held-out choices, combat KL fell to 0.099726 and macro KL to 0.055700. Mean KL fell to 0.077713. All six RMSEs improved, ranging from 0.440892 to 0.451022. Neither gate passed. The checkpoint SHA-256 is `6d29d4d716b6b3b1c49bfbc9195c198bf62f142201ece28c6f0a277970378fdb`.

The user approved passes 8 through 10 on 2026-12-23. Keep the same split, optimizer state, learning rate and pass-specific shuffling. Each pass starts from its verified predecessor and validates on 242,978 decisions, including 200,208 combat choices and 19,060 macro choices. The sequential supervisor in `artifacts/s15-distill-p8-10-20261223/resume.py` checks the exported actors and rollback copies before advancing. Read `status.json` there and retain each `run/epoch-N/pass-N.json` and corresponding checkpoint. The scheduled endpoint is step 46,460. No game evaluation or PPO run starts automatically.

## Completed validation

The supervisor stopped at step 46,460 after 13,938 additional updates from pass 7. Each pass processed 4,757,022 training rows. The last six columns show RMSE for the public and privileged combat, macro and combat continuation outputs.

| Pass | Combat KL | Macro KL | Mean KL | Public combat | Public macro | Public continuation | Privileged combat | Privileged macro | Privileged continuation |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 0.101530 | 0.058286 | 0.079908 | 0.458368 | 0.475030 | 0.466699 | 0.454648 | 0.465597 | 0.458542 |
| 7 | 0.099726 | 0.055700 | 0.077713 | 0.440892 | 0.451022 | 0.448911 | 0.442840 | 0.448194 | 0.448449 |
| 8 | 0.096729 | 0.053906 | 0.075318 | 0.431277 | 0.440054 | 0.439370 | 0.429189 | 0.433600 | 0.435554 |
| 9 | 0.097189 | 0.053968 | 0.075579 | 0.444001 | 0.444773 | 0.452077 | 0.442559 | 0.444058 | 0.446293 |
| 10 | 0.094107 | 0.051855 | 0.072981 | 0.425955 | 0.424230 | 0.432996 | 0.422813 | 0.421981 | 0.429173 |

Pass 9 lost ground on all eight domain and value metrics. Pass 10 improved on both pass 8 and pass 9 across all eight. Its mean KL was 6.09% below pass 7 and 8.67% below pass 6. Neither gate passed. These comparisons use a repeated validation split, with no test of game strength or PPO stability.

All three new checkpoints, both actor exports per checkpoint and rollback copies matched their receipts. Pass 10 SHA-256 is `b62b15bfd7049a0364acd6abb3c8a6a458e149388cd0015111b83272d08f7724`. CPU readback reproduced the saved model, Adam tensors and RNG state. A 32-row validation forward pass produced finite loss.
