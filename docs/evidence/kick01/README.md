# KICK-01 · Online fading KL

## Outcome

The v256 retention gate stopped this arm. On the 192 Block 1 games, raw went from 104 wins at v0 to 91 at v128 and 72 at v256. EMA won 98 at v128 and 106 at v256. Raw lost 47 previously won games and gained 15 against v0. The net change was −16.67 percentage points (paired 95% interval −24.48 to −8.85). The previous Schema 15 raw policy won 73 at v256. The early advantage did not persist on this panel. The separate [KICK-02](../kick02/README.md) branch starts from this arm's pinned v128. No v512 extension or final games.

The [experiment lock](lock.json) selects **β₀ = 0.30** before greedy evaluation. The [calibration record](measure.json) includes a block-only interpolation at 0.367321 under the field `beta0`. That value gives 34.48% across all shared actor parameters. The 0.30 grid point brings both measures into the requested 20–30% band. Only the lock supplies the training coefficient. The measurement digest uses the original Windows CRLF bytes. Recreate CRLF when checking a Git checkout with LF endings.

## Calibration on the warmed student

The student SHA-256 and the teacher hash embedded in pass 6 match the lock. The verified FP32 ARCH-16 EMA actor at v32096 receives public inputs only. The initialized student collected two critic-only updates in a separate calibration directory. Two restores from that v2 then collected 98,304 decisions each with and without labels. The final paired comparison matched every action, FP32 behavior log probability, reward, terminal, domain and all 24 ending PCG64 states. Earlier repeats of the unlabelled reference differed in the log probability digest alone. An independent in-process test matched actions, unrounded log probabilities, rewards, terminals and RNG across three live lanes of 512 decisions each.

The gradient screen uses the first three shuffled 8,192-row batches at the same v2 parameters, including the usual practice mix in PPO. The denominator for KL counts only fresh multi-choice decisions, weighted 1 for combat and 2 for macro. Gradients below are pre-clip means of norms. Ratios and cosines are means of per-batch measurements. Entropy includes its existing coefficient. Shared includes all actor parameters outside the combat and macro scorers. Blocks is the transformer subset.

| Region | PPO surrogate | KL at unit weight | Entropy | KL / PPO at 0.30 | KL, PPO cosine | Relative step change | Step cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blocks | 0.20434 | 0.13880 | 0.00545 | 20.42% | 0.087 | 27.76% | 0.961 |
| Shared | 0.37052 | 0.34098 | 0.01100 | 28.16% | 0.027 | 32.70% | 0.947 |
| Combat | 0.08400 | 0.07398 | 0.01093 | 25.85% | 0.130 | 26.99% | 0.963 |
| Macro | 0.01975 | 0.01840 | 0.00250 | 28.12% | 0.096 | 29.82% | 0.956 |

For β₀ 0.03, 0.10, 0.30 and 1.0, block ratios were 2.04%, 6.81%, 20.42% and 68.06%. Each cloned optimizer starts from the warmed Hybrid state and takes a real clipped PPO + AUX step with or without the additional gradient. Relative change is the norm of the step difference divided by the unanchored step norm. The actual optimizer groups contain 95 Adam and 21 NorMuon tensors, both at 1e-5 initially with unit scale and a 5e-5 peak. Momentum resets at policy update boundaries.

- The teacher covered 61,392 combat and 7,211 macro choices among 75,559 fresh decisions. Zero failures. Cached FP32 targets are reused in both epochs.
- Collection took 39.05 s without labels and 57.67 s with labels (+47.7%). The eight groups spent 139.05 summed worker seconds on labelling, including 91.50 on inference and normalization. Concurrent workstation use and host startup introduce noise.
- Timed optimizer steps averaged 0.880 s without KL and 0.881 s with KL at the interpolated coefficient, excluding the additional first-batch probes. Two three-step measurements per condition. Interpret small differences cautiously. The online journal includes staging, probes, collection and wall time.
- The beta-zero GPU comparison had maximum absolute parameter error 1.607e-5 after one step against a separately restored reference (limit 2e-5). The deterministic CPU update matched exactly. Positive KL preserved the AUX probes and PPO diagnostics. Native parity passed on 10,000 rows with zero mask errors, FP32 maximum probability error 8.94e-8, BF16 mean KL 3.68e-8 and 99.2% top-choice agreement.

## Protocol and operations

[Runner](../../../experiments/silent_online/public_ppo/schema15/fading.py) · [Loss and calibration](../../../experiments/silent_online/public_ppo/schema15/fading_loss.py) · [Collection](../../../experiments/silent_online/public_ppo/schema15/fading_collect.py) · [Supervisor](../../../scripts/schema15_kick_watch.py) · [Evaluation](../../../scripts/schema15_kick_eval.py)

The live v2 checkpoint restored on CPU with two warmups, zero policy updates, all 24 streams and identical raw and EMA actor tensors. At v3 the teacher covered all 68,603 eligible decisions with zero failures. Both epoch counts matched. Mean teacher KL was 0.09408 in combat and 0.06066 in macro. The first-batch weighted gradient ratios were 24.52% on blocks and 39.34% across all shared parameters. There is substantial batch variation. The locked coefficient uses the three-batch averages above. The learner took 32.29 s and the concurrent collection took 58.03 s.

The local namespace is `artifacts/s15-kick01`. Use the supervisor with the CPU virtual environment from the repository root. It launches one ROCm learner at a time and evaluates on CPU between segments. Use `online/STOP` for a graceful pause. Check `status.json`, the named process log, and `online/train/metrics-*.jsonl` for completed updates. The supervisor version is the publication at the last phase transition. The journal's `budget_update` is the completed update. Journal rows after an interrupted publication can be replayed and must be reconciled by segment.

- Start from the original pass 6. Student sampling and PPO use T=0.5 on both domains. KL uses T=1. Warmups v1–2 preserve the actor. Policy update 1 is v3. The last positive weight is at v129. From v130 no teacher is scored or labels produced. The bank generation counts collected updates independently of lag.
- The first effective batch of each policy update supplies separate gradient norms. Domain KL averages both epochs. The v0 fixed panel measures raw drift and entropy at behavior temperature. The existing per-update panels remain separate. Sampled win and act conversion exclude practice and replay.
- Preserve full raw and EMA at all locked points plus periodic recovery publications through the bounded horizon. Standalone EMA files use the existing 64 grid. At launch 26.13 GiB was free. The supervisor reserves 15.5 GiB plus 0.013 GiB per remaining update and 0.12 GiB per remaining requested checkpoint. The learner retains the 4/7.5/15 GiB operating and 15/26/15 restart guards. Disk waits consume no transient retries.
- At v51 compare raw against v0 on 192 disjoint safety seeds. Stop on a loss greater than 10 percentage points. At v51, v128, v256 and conditionally v512 compare raw and EMA on the 192 reused CROSS-01 Block 1 seeds against v0 and the unanchored run at the same budget. At v51 also compare the archived T=0.5 control. The original run had a temperature forwarding bug on synchronous collections. Treat differences as exploratory.
- Extend from v256 only if healthy and both raw and EMA are within 10 percentage points of v0 or better. This operational definition of retained competence reuses the safety margin. Use the paired intervals and actual encounter, rest, reward and act-entry telemetry to interpret changes. The final 1,024 games remain untouched.
