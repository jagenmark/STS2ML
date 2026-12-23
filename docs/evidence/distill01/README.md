# DISTILL-01 · One additional offline pass

The user requested continuation from the original pass 6 on 2026-12-23. This is separate from the [online branches](../kick02/README.md). No fresh games, practice, seed replay or PPO updates enter this comparison.

Helmer restored 35 FIT archives and verified 18,733 files against the archive manifest, including all 14,852 indexed shards. The split contains 4,757,022 training and 242,978 validation decisions. The checkpoint, model state, Adam moments and individual step counters, CPU RNG state, trainer fingerprint, teacher, seeds and data contract were checked before the first update.

- Parent under `artifacts/s15-phase3/student-4x256x768-v2/pass-6.pt` with SHA-256 `9c3163f534b4fbfbb48cd6744bb41fb5d04512e0c85dd3ab480bf3a5a2cb383a`.
- Use Schema 15 sources from `1869d8f022021455e41da0dcdef604cad1475863` and the private continuation script in `artifacts/s15-distill-p7-20261223/resume.py`. The [trainer](../../../experiments/silent_online/public_ppo/schema15/distill_train.py) supplies shuffling, batching, loss, optimizer steps, validation and export.
- Keep BF16, the 4 × 256 × 768 model, effective batch 1,024, microbatch 512, value weight 0.5 and gradient clipping at 0.5. The original cosine schedule ended at step 27,876. Hold its final Adam rate of 0.00005 for 4,646 more steps using the pass 7 shuffle.
- Read the private run's `status.json` and compare `run/student-4x256x768-v2/pass-7.json` against the original `pass-6.json`. Keep both checkpoints and the original selection intact.

Pass 6 held-out KL was 0.101530 for combat and 0.058286 for macro, averaging 0.079908 with equal domain weights. The original gates require both KL values at or below 0.05 and every public and privileged RMSE at or below 0.25. A diagnostic export does not imply these gates passed. Better imitation alone cannot establish higher win rate or retention during PPO.
