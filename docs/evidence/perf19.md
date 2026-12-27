# PERF-19 · Selective INT8 in Schema 15 rollouts

On the Ryzen 7 9800X3D and Radeon RX 9070 XT, using INT8 for just the CPU actor’s two feedforward projections per encoder block increased steady-state throughput by **4.57%** with GPU learning active. It saved **1.26 seconds per 98,304 decisions**. Keep the production actor on BF16. The gain is consistent across this short pilot, but the actor’s decisions changed slightly and the effect on learning remains unknown.

## Paired timing

The private runs started from two verified production checkpoints. At v4100 BF16 went first. At v4127 INT8 went first. Each arm started with the same model, optimizer, moving averages and counters as its partner. Its games and subsequent updates could diverge. The comparisons pair the same step number within each starting checkpoint.

| Start | Warm pairs | BF16 decisions/s | INT8 decisions/s | Throughput change |
| --- | ---: | ---: | ---: | ---: |
| v4100 | 5 | 3,435 | 3,567 | +3.84% |
| v4127 | 4 | 3,361 | 3,545 | +5.49% |
| Pooled | 9 | 3,402 | 3,557 | **+4.57%** |

INT8 finished sooner in all nine pairs. The pooled rate divides decisions by total elapsed time. The median paired gain was 4.61%, with individual gains from 3.06% to 6.26%. Mean cycle time fell from 28.90 to 27.63 seconds. Including the first overlapped cycle at each start gives **+3.72%** across all 11 pairs. These are consecutive steps within two starts, so they give limited evidence about variation across checkpoints or longer runs.

Mean collection time fell from 28.80 to 27.54 seconds (+4.58% throughput). Mean concurrent learner time was 25.74 seconds with BF16 and 25.60 with INT8. Collection finished last in all 18 measured intervals. The 21.5% increase from [PERF-18](perf18.md) applied to isolated actor inference. The full pipeline includes simulation, observation construction, queueing and learning. The learner batches averaged 36.82 board tokens per decision under BF16 and 36.74 under INT8. Fresh-game throughput rose from 2,559 to 2,670 decisions/s (+4.36%).

## Actor fidelity and learning

On every rollout, both actors rescored 128 combat and 128 macro menus with multiple choices using that rollout’s own exported weights. This avoids mixing the effect of quantization with differences in learned weights. The sample contains 3,328 menus from each domain. Combat accounted for 1,969,281 of 2,183,899 eligible decisions, so the pooled estimate weights each collection and domain by its population.

| Menus | Changed highest-probability action | Estimated rate | Mean KL from BF16 to INT8 |
| --- | ---: | ---: | ---: |
| Combat | 24 / 3,328 | 0.72% | 0.000379 |
| Macro | 9 / 3,328 | 0.27% | 0.000058 |
| Combined | 33 / 6,656 | 0.68% weighted | 0.000347 |

The raw count is 0.50% of the balanced sample. The weighted mean total variation was 0.00646. The top-action comparison concerns the greedy choice. Training samples actions, so these numbers cannot establish how often entire games would change or how many would be won. Recomputing the queue’s action log probabilities with the selected actor gave a maximum absolute error of 0.00000321.

The PPO learner ran in BF16 throughout. All 22 private updates reported zero nonfinite values. We also checked how closely the actor that generated each batch matched the GPU learner before its update. The first update at each start used the same weight version for both. In that case the mean KL from the behavior policy to the learner was 0.000027 with BF16 and 0.000383 with INT8. The share of importance ratios outside [0.8, 1.2] rose from 0.0005% to 0.1012%. This diagnostic covers only two batches per arm.

In the nine timed updates per arm the actor was one version behind. Mean behavior-to-learner KL was 0.01294 with BF16 and 0.01578 with INT8. Relative effective sample size averaged 96.64% and 97.16% respectively, with about 10.6% of ratios outside [0.8, 1.2] in both arms. These diagnostics include policy changes, sampling and lag. Only the same-state rescoring isolates precision.

At the observed rate, a fall of roughly **4.37% in progress per decision** would erase the time advantage if everything else stayed equal. The break-even loss is one minus the ratio of BF16 to INT8 throughput. Actual progress per decision remains unknown. Measuring learning efficiency would require longer matched runs with held-out evaluations.

## Work counted

The pilot used the normal 24 simulator lanes including six practice lanes, the native batched actor queue and a concurrent two-epoch GPU update with 4,096 effective rows. The feedforward input and output projections used the private AVX-512 INT8 build. Other actor layers kept their production precision. No private weights entered the live run.

| Scope | Fresh decisions | Practice | Seed replay | Total |
| --- | ---: | ---: | ---: | ---: |
| 26 collections | 1,921,328 | 499,820 | 134,756 | 2,555,904 |
| 22 learner batches | 1,626,416 | 422,381 | 113,891 | 2,162,688 |
| 18 timed collections | 1,329,454 | 345,734 | 94,284 | 1,769,472 |
| 18 concurrent learner batches | 1,329,454 | 346,387 | 93,631 | 1,769,472 |

Each arm at each start excluded the initial collection and the first overlapped interval from timing. An interval includes actor export, the next collection and the concurrent update on the previous batch. It ends when both finish. The final collection in each arm had no subsequent update. Offline rescoring, startup, checkpoint saves, evaluations and shutdown are outside these times.

## Interruption and recovery

The first v4127 attempt exited during private host startup, after restoring the checkpoint and before recording a collection or an update. The watchdog sent a recovery notification. The precise cause is unknown. Both v4127 arms ran from the original verified snapshot on retry, with the same INT8-first order and four measured intervals per arm to preserve restart time. The journal retains every completed interval. Temporary lane logs were archived and verified before the production launch.

On 2026-12-27 the operator requested STOP at 17:14:18 UTC. The main run drained to v4127. The private pilot finished at 17:30:46. The operator verified the recovery wake, rearmed the guard and relaunched the original supervisor at 17:31:14. Full mode waited for four consecutive memory readings above the required thresholds. Free commit at admission ranged from 26.026 to 26.058 GiB. Capture resumed and the briefly paused evaluator inbox watcher restarted at 17:35:41. The first healthy production update landed at 17:36:56, **22 minutes 38 seconds** after STOP. Updates v4128–4130 were all finite, with native BF16 collection, BF16 learning, overlap enabled, gap-v7, six practice lanes and both learning rates at 0.00015. The live manifest and execution fingerprint stayed unchanged.

The [measurements and restart record](perf19.json) retain the paired events, component hashes, retry details, resource checks and production rows. The [reproduction guide](../../scripts/precision15/README.md) explains how to verify the results offline.
