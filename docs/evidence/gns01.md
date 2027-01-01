# GNS-01 frozen gradient diagnostic

On 2026-12-27 the CPU probe recollected one synchronous v4381 rollout with 73,728 fresh, 19,485 practice and 5,091 replay rows. Gradients mix all three sources. Frozen weights and fixed controller state were used before clipping. On the first 4,096 rows the 64-row fragments differed from the 512-row reference by 0.355% in relative L2 norm. An earlier serialization attempt triggered a live memory stop after v4405. Training recovered from v4381 and passed v4423. The final probe used bounded storage and a separate memory guard.

| Parameters | Rows | Gradients | Mean cosine | Signal | Variance | GNS in rows |
|---|---:|---:|---:|---:|---:|---:|
| Actor | 4096 | 24 | 0.04279 | 0.077855 | 1.854115 | 97546 |
| Actor | 8192 | 12 | 0.08024 | 0.079046 | 0.912758 | 94594 |
| All | 4096 | 24 | 0.04329 | 0.078861 | 1.855419 | 96370 |
| All | 8192 | 12 | 0.08116 | 0.080055 | 0.913367 | 93464 |

Signal is the mean off-diagonal gradient dot product. Variance equals mean squared norm minus signal. GNS equals rows times variance divided by signal. The larger batches average adjacent pairs. The actor parameter subset includes gradients from shared losses.

For sensitivity, form the actor Gram matrix from saved splitgrad vectors. Dropping each batch in turn gave GNS 88,250–111,272. For 10,000 NumPy default_rng(4381) permutations, average successive pairs and recompute cosine. The middle 95% spanned 0.0729–0.0860. Float32 matrix products differ slightly from streaming reductions. These are within-rollout sensitivity ranges. Correlated rows, shared targets and a single checkpoint preclude independent replication.

Averaging predicts roughly half the variance by construction. The measurement cannot establish an optimal batch, effective Adam/NorMuon motion, a cause of EMA gains or win rate. No optimizer replay or rate comparison ran.
