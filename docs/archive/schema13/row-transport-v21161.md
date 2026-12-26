# Public row transport at v21161

This PERF-01 and PERF-02 study separates the cost of collecting PPO decisions from the cost of simulating many short, related branches. [Machine-readable results](../../evidence/row-transport-v21161.json) include unrounded trial measurements, timings, startup checks, memory samples, mismatch counts and paired intervals. The [operating record](../../windows-workstation.md#run-settings) specifies how to resume.

## Decision

Use row references for full-speed training. Keep ordinary replies for paced operation and tree search. Leave the inference handoff prototype in the lab. Its incremental benefit was small and one observed state differed. The work kept the reward function, the action set, model precision, search schedule and sampling rules unchanged.

## Before the experiment

On the Ryzen 7 9800X3D and Radeon RX 9070 XT, the complete v20787–21160 segment processed 9,191,424 unique decisions in 2,512.48 seconds, including startup and shutdown. It achieved 3,658 decisions/s. The steady section reached 3,733 decisions/s including 3,169 in combat. Actors finished last in 351 of 372 steady intervals. The learner waited 558.6 seconds in total and actors waited 16.7 seconds. There were 12 step limits, zero host errors and zero failed save-backed replay restores. Peak private memory was 9.37 GiB and minimum available physical memory was 6.09 GiB.

## Frozen collector comparison

The main run stopped cleanly at v21161. The collector used the v20787 EMA, 24 global lanes, SMITH commitment, tokens7, wire v4, roles v3 and normal priority. Frozen windows restart the games. They omit the learner and replay sampling. For each configuration, exclude two warmup windows and combine the two orders by total elapsed time.

| Variant | 1,024 decisions per lane | 352 decisions per lane | Both panels | Change in combined process cycles per decision |
| --- | ---: | ---: | ---: | ---: |
| A · fast17, ordinary replies | 4,097/s | 4,236/s | 4,145/s | Reference |
| B · A with inference led by a collecting thread | 4,239/s | 4,453/s | 4,313/s | −1.49% |
| C · fast18b with public row references | 4,453/s | 4,368/s | 4,422/s | −3.73% |
| D · C with inference handoff | 4,523/s | 4,498/s | 4,514/s | −5.16% |

The long panel ran A B C D D C B A with five timed windows per visit from ordinal 41432. The short panel ran C A D B B D A C with eight from 41989. This gives 245,760 and 135,168 measured decisions per variant. A and C matched in all nine recorded fields, also during warmup. C improved pooled throughput by 6.69% with a paired 95% resampling interval of +4.46 to +8.89%. C reached an extra 0.047 GiB in peak sampled actor memory and 0.067 GiB in the hosts on the long panel.

D added 2.08% over C across both panels. In the second long D trial at ordinal 41435, lane 9, one response digest differed at zero-based index 443. The next log probability and both value predictions differed, along with the preceding bootstrap. Actions, rewards, episode steps and terminal flags still matched. This disqualifies D from the parity claim. The unmodified control and C each reproduced the reference trace in both orders.

### Why the joint run diverged

At the second shop prompt (Act 3, floor 10), a mandatory card selection followed entering the room. Restoring the two missing potion `can_discard` keys as `false` on an isolated copy reproduced the exact exceptional digest. Feeding both snapshots into the same v20787 EMA model reproduced both recorded log probabilities and both value estimates exactly at FP32 precision. The selected card was index 17 out of 41 in both runs. The following selection, the return to the shop and the next potion discard all matched again. The shop offered three actions, including discarding the first potion, in both traces.

The same pair of keys fluctuated on cold entry to the earlier shop on floor 4 with the original fast17 engine and the ordinary transport. The next shop observation matched. This gives a concrete source of timing sensitivity across runs even on the control. It does not establish that all prompt differences are harmless. The policy reads those flags and the shop menu can change with full potion slots. Keep hashing the complete observation. No menu, prediction or reward rule was changed to obtain parity.

## Complete training comparison

Four isolated resumptions used A C C A from the same boundary, previous policy, optimizer state and game states. Only one GPU learner ran at a time. The native modules were checked in memory. All four runs used eight shared actor shards, 48 FP32 optimizer steps, one-generation lag and the pre-fight labels. All completed nine updates and yielded seven steady overlap intervals each. Every run had zero boundary resets, step limits and failed save-backed restores. The first behavior weights and minibatch permutation matched. Combat counts on the initial update ranged from 20,692 to 20,726, including variation between the controls. The online training streams are stochastic.

| Measure | A | C |
| --- | ---: | ---: |
| Unique decisions/s by run | 3,952 and 3,826 | 3,952 and 4,071 |
| Combined decisions/s | 3,888 | 4,011 |
| Combined combat decisions/s | 3,281 | 3,387 |
| Intervals ending on actors | 12 of 14 | 12 of 14 |
| Highest private memory | 8.22 GiB | 8.51 GiB |

C improved total throughput by 3.15% with an interval of +0.66 to +6.06% and combat throughput by 3.25% with an interval of +0.66 to +6.31%. The actor phase took 3.71% less time. The learner also took 3.37% less time even though its code did not change. Scheduling and contention matter here. All intervals use 8,192 paired draws by matched window or update position, combining repetitions first and keeping window lengths separate. Only seven distinct steady update positions were tested. These intervals describe the trial and cannot establish the long-run gain on a busy desktop.

### First live segment and independent restart

The scheduled boundary at v21293 closed 132 updates cleanly, with one fresh step cap and zero host or replay failures. The 130 warm intervals delivered **3,937 unique decisions/s** including 3,337 in combat. Actors finished last in 121 intervals. The learner waited 102.3 seconds for actors and actors waited 10.1 seconds for the learner. The full 877.04-second segment delivered **3,699 decisions/s** including startup and shutdown. Sampled private memory peaked at 9.20 GiB with at least 5.44 GiB of physical memory available. Other CPU activity varied. This window validates sustained operation. Use the paired resumptions above for the effect size.

After scheduled EMA evaluation, normal continuation at v21293 loaded the expected fast18b binary in 24 hosts and the native, role, board and canonical modules in the actors. The first three updates each had eight shared shards, 48 optimizer steps, one-version policy lag, a populated pre-fight target and zero restore failures. The CPU release tests now check both the ordinary and packed transfer layouts with dense, sparse and compact real rows. The tiny restart fixture explicitly disables the pre-fight head as it has no save-backed encounter replay. Both the standard CPU and the full-speed environment checks passed (40 cases each).

## Equal-budget PIMC control

The first timing for this arm is invalid. The A/B audit in `arena22.py` was supposed to confirm the new transport once at startup. The RPC retained a bound diagnostic method even after the class method was restored. For the reference-enabled arm that method wrote a file after every marked action. The four final serials were 13,822, 13,643, 13,744 and 13,540. The previous timing and CPU comparison cannot establish a regression. The collector benchmark inspected a lane counter after warmup and the PPO resumptions used production code. Neither used that diagnostic.

The 96 historical v18063 EMA roots were repeated twice. All 192 pairs matched decisions, gates and full search digests for 4,700 rollouts and 54,566 steps per arm. The corrected harness checks lane counters only after warmup and checks the audit files' modification times after the trial. Ordinary PIMC replies remain the default pending clean measurements.

## Reproduction and safeguards

- Build the C# host in a fresh directory with [stage-throughput.ps1](../../../experiments/silent_online/public_ppo/patch-v0114/stage-throughput.ps1) and the flags recorded in [AGENTS.md](../../windows-workstation.md#run-settings). The new switch is `-PublicRowWire`. The PIMC and training binaries remain distinct.
- Build the CPython codec with [build-schema12-wire.ps1](../../../experiments/silent_online/public_ppo/build-schema12-wire.ps1). On supported private sessions, `PUBLIC_SCHEMA13_FASTWIRE=1` and `PUBLIC_SCHEMA13_ROW_REFS=1` opt into references. The benchmark’s `--row-refs NAME` requires observed traffic on every lane of that variant. A frozen client requires the corresponding compiled module in its own directory.
- The [host patch](../../../experiments/silent_online/public_ppo/patch-v0114/headless-public-row-wire.patch) only references immutable public rows. Each opted-in action response carries a sequence and initial table size. Tables hold at most 1,024 entries per simulator and reset between responses. Definitions and references follow JSON traversal order. The [decoder](../../../experiments/silent_online/public_ppo/_response_canonical_v2.pyx) reconstructs fresh nested values and the original sorted JSON for SHA-256. Invalid streams close the session. Save files and root verification keep their original representation.
- A prototype changed the signature of the private training writer. The replay helper failed at startup, before collecting data. The accepted implementation preserves the old entry point and adds an optional one. Both clients passed the three-lane smoke comparison. The Windows lab runner also needed a string instead of a Path for its disk-space guard. It failed before launching its first training trial.
- Local evidence is under `artifacts/throughput-v20787` in `grid22`, `grid22small`, `pair23`, `protocol22.txt`, `grid22pool.py`, `labstats23.py`, `arena23.py` and `pmetrics22.py`. The immutable search responses are summarized from `artifacts/throughput-v18063/wire22r.jsonl`. Historical checkpoints, game installations and compiled binaries are local prerequisites. Do not start simultaneous GPU jobs to repeat these tests.
