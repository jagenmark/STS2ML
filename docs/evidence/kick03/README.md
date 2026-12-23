# KICK-03 · PPO from pass 10

The user requested the latest PPO settings with the [pass 10 initialization](../distill01/README.md) on 2026-12-23. The separate Helmer run is under `artifacts/s15-kick03-pass10-20261223`. Its target is v256. Both main journals and the pass 6 trials stay separate.

## What stays fixed

- Follow [KICK-01](../kick01/README.md) to v128 and [KICK-02](../kick02/README.md) from v129. Use two critic-only warmups and start policy updates at v3. The teacher is the frozen Schema 14 EMA at v32096. The initial KL coefficient of 0.30 comes from the original pass 6 calibration. The copied measurement is historical. No fit or adjustment of this coefficient was made on pass 10.
- Weight the macro teacher term twice as much as combat at T=1. The coefficient is 0.30 at v3, 0.30/127 at v129 and zero from v130. Score no teacher decisions from v130. Combat and macro entropy bonuses are 0.01 and 0.05 through v128 and both zero starting at v129. The pass 6 journal recorded 65,982 labels at v129 and none at v130. The v192 snapshot was already well into unassisted PPO.
- Keep the hybrid NorMuon and Adam optimizer, ramp from 1e-5 to 5e-5, T=0.5 sampling and PPO, update-start reference, both GAE lambdas at 0.95, 98,304 decisions per update, two epochs and 24 steps. Keep the 512/1,024 slices, 24 lanes, original practice and replay settings, and 40M-decision EMA. Record fresh games, practice and seed replay separately.

## Comparison and stopping

Evaluate raw and EMA separately on the same 192 Block 1 seeds at v51, v128 and v256. Compare with the corresponding pass 6 endpoints and the [pass 10 starting policy](../distill01/gameplay.md). The reference won 104/192 before PPO and pass 10 won 100/192. The pass 6 raw and EMA counts were 101 and 92 at v51, 91 and 98 at v128, then 79 and 97 in KICK-02 at v256. Use paired differences and report each starting point. A single training trajectory per initialization and a reused panel limit generalization.

On the disjoint 192-game safety panel at v51, stop for a raw drop greater than 10 percentage points against this run's own v0 actor. Otherwise train through v256 and stop after evaluation. No v512 extension, final games or automatic promotion. The timing alone cannot establish what caused any regression.

## Run identity

The private source snapshot binds the student path, epoch, hash and teacher location to the verified inputs and redirects the fading arm to its own directory. The private driver applies the entropy change at the v128 segment boundary. The training execution fingerprint and native parity proof match KICK-02. Both actors at v0 export the identical BF16 bytes as pass 10. The new PPO optimizer and controller fingerprints match the original v0.

- Pass 10 SHA-256 `b62b15bfd7049a0364acd6abb3c8a6a458e149388cd0015111b83272d08f7724`
- Private lock SHA-256 `3eede32bbf4855153a748319e61e91072b59f15d7bb04a2c98bfa1ba901f3aa5`
- PPO v0 SHA-256 `b33052692b64f087643dfab814ea094cc079723ff06597c9365d6738e95adbb1`

## Launch verification

The first attempt ended at v0 after collecting a batch. The memory accounting import in `gpu_benchmark.py` needed `schema15.tests.fixtures`, missing from the private copy. No update completed. The missing package was copied from the same checkout and verified byte for byte. CPU restore verified the original v0 receipt, unchanged actor, empty stream set, bank generation zero and all clocks at zero. The supervisor resumed that checkpoint with the same lock. Exclude the abandoned collection from training totals.

At v2 the critic changed and all raw actor tensors matched v0 exactly after 48 optimizer steps. The first two policy updates covered 67,483/67,483 and 67,790/67,790 eligible teacher decisions at coefficients 0.30 and 0.2976378. All four updates had finite loss and zero nonfinite counts. The first policy batch comprised 73,728 fresh decisions, 16,711 practice decisions and 7,865 seed replay decisions. These checks verify startup only.

Keep the private scripts, source snapshot, lock, input receipts, audit, original models, fixed panel, streams, bank, pinned publications, EMA, training journals and evaluations. Check `status.json` for the current phase and `online/train/metrics-*.jsonl` for completed updates using `budget_update`. Publication version can lag the learner. Use `online/STOP` in this experiment for a graceful drain.

## v51 and recovery from v64

The private `online/eval-v51.json` recorded 92/192 raw and 100/192 EMA Block 1 wins. The disjoint safety panel recorded 91/192 raw against 97/192 initial, a change of −3.125 percentage points that passed the gate.

At 19:18 CET on 23 December the simulator raised `MissingShiv` on a card dispatch after v72. The supervisor exited with the last published checkpoint at v64. The private directory `guard/incident-64-1` preserves the failed segment, error, status and publication receipt. The restart checked the lock, model, protocol, panel and v64 SHA-256 `50a835d4fa432f3b53d1204a354b0c4ea3fcd1b129dc7938689ea7b987b36283`. It retained 62 policy updates and 1,536 optimizer steps. Discard v65–72 from segment `s1798048618521460600` for metrics and episode totals. Use the resumed segment starting at v64. Neither the simulator nor the policy settings changed.

The separate Windows guard checks the supervisor heartbeat, current training journal and evaluation files every 15 seconds. It signals the recovery agent on unexpected exit, missing heartbeat or five minutes without progress. The agent verifies the incident before intervening. Intentional stops, nonfinite values and three failures without checkpoint progress require escalation. The guard exits on verified v256 completion and never launches a learner itself.

Recovery was verified through v73. The nine replacement updates had finite loss, zero nonfinite counts and complete teacher coverage. This confirms progress beyond the previous failure point. The underlying simulator fault may recur.

## v128 and restart settings

The private `online/eval-v128.json` recorded 90/192 raw and 96/192 EMA wins. The corresponding pass 6 results were 91 and 98. The first restart attempt timed out after ten minutes with 14.72 GiB available RAM. No update was attempted. The incident archive is `guard/incident-128-1`. The user approved 14 GiB restart RAM for this run. The old waiter exited before replacement. The independent watchdog notified the recovery agent.

The private `guard/await128.py` and `restart14.py` share a restart requirement of 14 GiB available RAM, 26 GiB free commit and 15 GiB free disk. The additional disk checks remain in force. The private supervisor pins the launcher hash. The launcher checks v128 and applies the RAM setting only to this continuation. It leaves the original driver, source lock, checkpoint, optimizer, policy and teacher schedule intact. The four restart readings were 14.378, 14.372, 14.375 and 14.362 GiB available RAM. The operating floors remain 4 / 7.5 / 15 GiB, with a 7.5 GiB learner private limit.

The private `guard/verification-128.json` verified updates v129 and v130 with finite losses, 24 steps each and both entropy bonuses disabled. The last assisted update covered 65,955 eligible teacher decisions. The coefficient fell to zero and teacher labels ended at v130.

## v256 closeout

The run stopped at v256 on 23 December at 23:19 CET. The [evaluation receipt](eval-v256.json) covers all 192 paired Silent A10 v0.114.0 Block 1 seeds with each greedy actor. The v256 checkpoint SHA-256 is `2c13cad98a1caa7924213793ef236764b8d3abdc63117fe90ef00cf8b690e62f`. No promotion, extension or final panel.

| Initialization and actor | Start | v51 | v128 | v256 | Change in wins |
|---|---:|---:|---:|---:|---:|
| Pass 10 raw | 100 | 92 | 90 | 86 | −14 |
| Pass 10 EMA | 100 | 100 | 96 | 103 | +3 |
| Pass 6 raw | 104 | 101 | 91 | 79 | −25 |
| Pass 6 EMA | 104 | 92 | 98 | 97 | −7 |

| Pass 10 v256 comparison | Gains / losses on discordant pairs | Difference in pp | Paired 95% interval in pp |
|---|---:|---:|---:|
| Raw against start | 20 / 34 | −7.29 | −14.58 to +0.52 |
| EMA against start | 22 / 19 | +1.56 | −4.69 to +7.81 |
| Raw against pass 6 raw | 30 / 23 | +3.65 | −3.65 to +10.94 |
| EMA against pass 6 EMA | 25 / 19 | +3.12 | −3.65 to +9.90 |

The point estimates favor pass 10 over pass 6 at v256. All four paired intervals include zero. The raw policy still lost wins relative to its start. The EMA result does not establish a PPO gain on unseen games.

After excluding the abandoned tail, all 256 updates had finite losses and no nonfinite counts. The 25,165,824 decisions comprised 18,992,420 fresh, 4,886,903 practice and 1,286,501 seed replay decisions. The logs recorded 27,675 fresh completions, 100,683 practice episodes and 1,748 seed replay episodes. Fresh sampled wins were 2,673/6,946 at v129–192 and 2,656/7,204 at v193–256.

### Evaluation recovery

The private evaluator rejected a decision cap after 372 saved games. On `S15_BLOCK1_0000186` the raw policy played Escape Plan for at least 2,400 consecutive decisions in round five of the Act 3 floor nine elite fight. Enemy HP stayed fixed. The last two observations differed in player block, which increased from 17,242 to 17,249. The action menu included attacks and end turn. The evidence does not establish simulator parity for this interaction.

The [evaluation protocol](../../evaluation.md#what-to-report) counts a decision cap as a loss. The private evaluator now verifies the 3,000-step loss against the independently reproduced record and rejects any unexpected cap. The original supervisor ran only the remaining 12 games. All 12 matched their diagnostic replays and all 372 cached files retained their hashes. No seeds, actions, weights, step limits or training settings changed. The raw panel contains one cap and EMA contains none. Both report zero host retries. The receipt's seconds field covers only the resumed evaluation. The original failure and reproducibility checks are in the private `guard/incident-256-1` directory.
