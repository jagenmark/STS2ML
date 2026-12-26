# EI-01 and EI-02 · Isolated PIMC advice bridge

## EI-01 queue decision before testing

Decide which queue deserves a separately scheduled, read-only shadow test.
Compare the existing selective FIFO bridge against prioritizing newer
requests, then those within the drift limit, then disagreements. Keep four
slots including the non-preemptible worker, identical gates and the same
time window. Never use a search result to choose its place in the queue.

Use one low-priority CPU thread, no engine, optimizer or concurrent PPO.
Replay the [280 timed teacher calls](../pimc/pimc-closeout-v21618.md#which-questions-produced-confirmations)
against 35 saved eight-actor generations. Compare 32 fixed paired orders
to check sensitivity to arrival order. Poll once per learner start and
reserve the next poll for review when the current policy passes. Repeat
with every fourth poll missed and every fifth dispatched answer lost.
Check real policy changes separately, including [v17920 to v17941](../pimc/pimc-feedback-v17920.md).
Use only small aggregate evidence. Do not assign new provenance to old jobs.

Advance priority to a shadow comparison only if mean queue wait falls
by at least 25% in both conditions, mean distinct recommendations
passing the current-policy check per window does not fall in either
and no stale, duplicate or unsafe delivery escapes the fixture gates.
Stop on broken identity, mismatched clocks or accounting errors.
Keep FIFO on a mixed result. These are screening thresholds. Archived
policy checks cannot establish verified yield, safety or training cost.

## EI-01 queue results

**First screening decision on 12 December 2026. Advance priority to a separate shadow
comparison with FIFO. Keep FIFO as the default and EI-02 disabled.**
Priority met both [screening thresholds](#ei-01-queue-decision-before-testing).
The wait reduction was large. The change in the number of recommendations
worth reviewing was small and depended on arrival order. The [subsequent three-way comparison](ei-shadow.md) kept FIFO.

[Aggregate results](../../evidence/expert-queue-v21618.json) ·
[Offline replay](../../../experiments/silent_online/public_ppo/expert_queue_replay.py) ·
[Timing tests](../../../experiments/silent_online/public_ppo/test_expert_queue_replay.py)

| Polling | Queue | Mean wait, s | p95 wait, s | Age when ready, generations | Ready per window | Ready per confirmation |
|---|---|---:|---:|---:|---:|---:|
| Normal | FIFO | 16.31 | 24.51 | 2.83 | 3.41 | 83.2% |
| Normal | Priority | 3.75 | 6.89 | 0.98 | 3.59 | 78.2% |
| Missed polls and lost replies | FIFO | 19.26 | 25.46 | 3.54 | 2.16 | 81.2% |
| Missed polls and lost replies | Priority | 3.77 | 7.28 | 1.35 | 2.34 | 81.5% |

**Ready** means a confirmed move passed the first current-policy check.
A third action may still win the comparison. The archive lacks independent
four-turn and full-fight reviews for these moves, so verified yield is
unknown (`verified_usable: null`). A higher count need not imply a higher
success rate. With normal polling the mean total variation (TV) between
the raw student and teacher on returned confirmations rose from 0.105 to
0.138 under priority.

- Mean wait fell 77.0% normally and 80.4% under disruption. Ready counts
  increased by 0.1875 per 280 offers in both conditions. Of 32 paired
  orders, priority yielded more in 15, tied in seven and lost in ten
  normally. Under disruption the split was 15, eight and nine.
  The orders reuse 157 games and are a sensitivity check only.
- Of 90 selected questions per window, normal FIFO rejected 54.88 on
  capacity and expired 0.50 on average. Priority rejected 7.66 and
  displaced 47.84. It changed which questions got through. It dispatched
  32.38 versus 32.56 for FIFO. With missed polls, priority displaced
  54.66 on average and lost 4.63 answers versus 4.59 for FIFO.
- With priority, normal proposal work averaged 0.136 seconds per dispatch.
  Completed answers then waited 6.11 seconds on average for the next poll.
  Check the polling interval before adding a worker. Queue wait ends at
  dispatch. End-to-end time to the first passing check averaged 9.97 seconds
  under priority and 21.98 under FIFO.

### What the clock represents

Each 221.66-second window uses the final 35 recorded updates (v21583
through v21617) of one eight-actor segment. The original `Offer` lottery
places each actor's question between dispatch and barrier. Poll at each
learner start. A result stays in flight until polled. A policy pass
occupies one more poll for review. Review duration, model refresh, process
startup and competing workloads were not measured. The stress case skips
every fourth poll and discards every fifth dispatched answer when read.
Unfinished work stays in the denominator at the cutoff. Mean wait weights
each window equally. Percentiles, ages and ratios pool events.

The first T pass in [the saved teacher trial](../pimc/pimc-closeout-v21618.md#which-questions-produced-confirmations)
supplies per-question service times, gates and winners. Check identities and
result hashes against pass two. Assign each question once in each order by
sorting SHA-256 of `ei01/{order}/{index}` for orders 0–31. Reconstruct the
public menus without a host and check root, ordered actions and row hashes.
Use raw v21617 for routing, v21618 EMA for teacher probabilities and raw
v21618 for current choices throughout. This holds one real policy transition
fixed across the simulated delays. The wait and age figures above describe
the simulated queue. All 280 original sources were already 3,698–4,287
generations old at v21618. None could be delivered. The replay never changes
a job's generation or writes a label. A real pinned teacher accepts sources
at most four generations newer and three older. Longer trials need fresh
teachers and separate version checks.

### Measured policy changes

Raw v21617 and v21618 preferred different actions on 38 of 280 questions.
Their mean TV was 0.094 and 23 changes reached 0.25. Separately, comparing
the current raw policy with the EMA teacher left 20 of the 28 confirmed
moves worth reviewing. Drift excluded three and five had already moved
one nat. The selective rule retained nine of those 20 (seven uncertain,
two disagreements) and filtered 11 confident cases before any queue loss.
Preserve a random selection control at equal search cost.

The [older target archive](../pimc/pimc-feedback-v17920.md) reproduced all 24
teacher distributions exactly. The logged v17920 and v17941 checkpoint
completions were 181.86 seconds apart. Mean TV from v17920 EMA to the raw
policy rose from 0.095 to 0.120. Twenty-one recommendations passed at
v17920 and 19 passed independently at v17941. Only 15 of the initial 21
still passed with the comparison action locked. Three exceeded the drift
limit, two reached the goal and one changed favourite. Only five targets
had eligible original versions. Of those, four initially passed and three
survived the delayed policy check. These small counts do not measure safety.

### Reproduce the archive check

Use an idle-priority PowerShell with one BLAS thread outside measurement
windows. The project-local archives must exist. The script checks the hashes
in the [record](../../evidence/expert-queue-v21618.json) and prints only aggregates.
It reads `artifacts/throughput-v21293/teach33a.jsonl`, the `feedback-v17920`
inputs, tested-map targets and outcomes16 manifest under
`artifacts/schema13-pilots`, the two older weights under
`feedback-v18560/checkpoints`, and the saved main metrics and final weight
pair. Use the existing Schema 13 CPU setup. The patch path supplies import
metadata only. No engine starts.

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'Idle'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$p = 'experiments/silent_online/public_ppo'
py -3.14 -B -m pytest -p no:cacheprovider -q "$p/test_expert_bridge.py" "$p/test_expert_queue_replay.py" "$p/test_expert_stream.py" -k 'not test_cpu_policy_step_control_parity_and_effect'
py -3.14 -B "$p/expert_bridge_shadow.py" --mode shadow --scheduling fresh
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/pimc-restore-fast18b-cards').Path
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path 'artifacts/public-ppo-schema13-fp32/schema13_tokens7.dll').Path
$env:PUBLIC_COMMIT_SMITH = '1'
py -3.14 -B "$p/expert_queue_replay.py"
```

The two archive replays produced identical JSON. All 132 queue, bridge and
stream checks above passed. The separate synthetic CPU step is outside
this queue comparison. Burst tests matched actual bridge dispatch, drop
and review decisions for both queues. The synthetic vetoes removed unsafe
recommendations that the archive replay can only mark ready.

## EI-02 synthetic bridge

### Decision before testing

Test whether an optional, bounded teacher can deliver a verified correction for
the student's current choice to a single CPU policy step. Compare that step
with the same initialized student, optimizer and live example without advice.
Off and shadow must reproduce control exactly. The probe must improve the
advised log odds relative to control while leaving unrelated parameters alone.
Reject any split overlap, leakage, unsupported comparison, harmful guard result,
stale target, duplicate use or budget overrun. Require deterministic fixture
counts. An inconclusive result leaves the bridge disabled.

Use tiny synthetic combat menus, one low-priority CPU worker and at most
256 simulated action/world trajectories for the default fixture replay.
This is a functional check. No real search, game engine, GPU, checkpoint,
main-run change or gameplay estimate is in scope. [EI-01](../../experiments/README.md)
must establish fresh delivery and acceptable cost alongside changing policies
before any separately authorized, isolated training comparison. Follow the
[roadmap](../../roadmap.md) and [operating rules](../../windows-workstation.md#run-settings).

### Reproduce the offline check

Use a fresh PowerShell in the repository root outside timing windows. The
shadow replay needs NumPy. The last two commands use the CPU Torch environment.
The only files written by the replay are temporary synthetic offer slots.

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'Idle'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$p = 'experiments/silent_online/public_ppo'
py -3.14 -B "$p/expert_bridge_shadow.py" --mode shadow
py -3.14 -B "$p/expert_bridge_shadow.py" --mode shadow --selector all
.venv/cpu/Scripts/python.exe -B "$p/expert_bridge_shadow.py" --mode probe
.venv/cpu/Scripts/python.exe -B -m pytest -p no:cacheprovider -q "$p/test_expert_bridge.py"
```

The [entry point](../../../experiments/silent_online/public_ppo/expert_bridge_shadow.py)
defaults to off and only reads the nine [synthetic cases](../../../experiments/silent_online/public_ppo/expert_bridge_cases.json).
It accepts a smaller tree cap through `--trees`. Each tree counts one action
in one world at one horizon. Wall seconds cover worker calls in this process.
The replay drains each offer before publishing the next. It measures gate
accounting at age zero and cannot measure concurrent throughput. The
[tests](../../../experiments/silent_online/public_ppo/test_expert_bridge.py) separately
exercise blocked workers, queue expiry and policy changes during delivery.

### Measured on 12 December 2026

| Fixture selector | Offered | Confirmed | Checked against a third move | Usable | Search trees | Review trees | Usable per 100 trees |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uncertainty or disagreement | 9 | 7 | 4 | 2 | 112 | 112 | 0.893 |
| All, same order | 9 | 8 | 4 | 2 | 126 | 128 | 0.787 |

One usable correction came from each selection rule. Of the seven confirmed
suggestions, the student already chose one and drift excluded one. A third
move beat a suggestion, another suggestion lost survival and one spent an
extra potion. The all-roots control also paid to reject a confident root at
four turns. The cases were constructed to exercise these paths. The rates
give no estimate of real teaching efficiency or selector superiority.

The CPU probe applied only the first correction, action 1 against the
student's action 2. The teacher originally compared against action 0.
The resulting logit gap was −0.209470 versus −0.209861 for control
(+0.000390 nats). The preferred action did not flip. Off and shadow matched
the control parameters and Adam state byte for byte. All 34 original bridge tests
passed, including a simulated lane through the existing PIMC search and
confirmation code. A separate regression read the saved [Vantom
summary](../../evidence/pimc-horizon-v19328-69.json). Nine survival losses against
each alternative trigger the veto. That archive is only a test assertion.

### Data flow and limits

1. The [bridge](../../../experiments/silent_online/public_ppo/expert_bridge.py)
   accepts a matching local public row, EMA probabilities and raw logits.
   `ingest(folder, generation, snapshot)` uses the existing
   [Offers](../../../experiments/silent_online/public_ppo/expert_service.py) reader.
   The caller supplies a lookup from row digest to this triple. Direct
   `offer` accepts a job from [package](../../../experiments/silent_online/public_ppo/expert_stream.py),
   which excludes replay and remembered draw order risks. Enrol an explicit
   training seed list and exclude held-out games by original seed. The
   trusted private save must match the allowlist. Only the two public policies
   enter selection. Take a differing favourite or a raw top-two probability
   gap below 0.25. Suppress repeated root or encoded-row hashes for the session.
2. One dedicated background thread serializes jobs. Capacity defaults to four
   including work in flight. FIFO rejects arrivals at capacity. Only
   `mode="shadow"` accepts `scheduling="fresh"`. It orders by source
   generation, TV below 0.25 at offer time and disagreement, in that order.
   It preserves ties and displaces the last waiting question only for a
   strictly better rank. Replaced identities stay suppressed. The active
   search or review is never displaced. Both queues expire unstarted work
   after three generations. Reserve up to 16 trees for the existing pruned
   4 × 2 search and four-world confirmation. The [private adapter](../../../experiments/silent_online/public_ppo/expert_bridge_teacher.py)
   requires a preconfigured isolated, settled, low-priority worker with
   frozen EMA inference and the original feedback budget. Its owner must
   provision and verify the host and checkpoint as in the
   [existing service](../../../experiments/silent_online/public_ppo/expert_service.py).
   It checks the checkpoint hash at construction, inference identity, lane
   availability, private stop marker and memory headroom. It cannot emit
   training items. No live worker is provisioned by this change.
3. Call `take(generation, current)` periodically. It never waits on the worker.
   The callback receives only the locally retained public row and returns
   the latest unpadded raw logits. Validate the existing target format, hashes,
   EMA probabilities, version and pair. Reject age over 32 generations, total
   variation at least 0.25, a satisfied one-nat goal or an already chosen
   suggestion. Reapply these checks on delivery and reject a changed favourite.
4. Lock the suggestion, EMA favourite and current student favourite.
   Compare them on four fresh four-turn worlds, then four separate complete
   fights capped at 100 turns and 512 decisions. These are training vetoes.
   Evaluation games and historical outcome panels never supply labels.
   Reserve 16 or 24 more trees before dispatch. Charge failed calls at the
   reservation ceiling. Reject incomplete fights, any paired survival loss,
   negative total HP delta or extra aggregate potion use against either
   alternative. Require a resource or survival benefit against the current
   choice and a score gain minus one standard error of at least 0.005 against
   both. These small-sample screens have no calibrated coverage.
5. Shadow counts distinct usable corrections and emits nothing. Only the
   synthetic probe passes a local row, EMA distribution, rebound pair and
   weakest margin to [PairBatch](../../../experiments/silent_online/public_ppo/expert_learning.py).
   It uses a one-layer width-128 CPU Net13, the [distillation](../../../experiments/silent_online/public_ppo/pimc_expert_student.py)
   policy parameters, zero initial combat output weights and fixed log priors.
   A separate positive-advantage sample supplies the clipped PPO policy term
   and combat entropy. Each arm starts from identical parameters and empty
   Adam state. Critics, macro slices and shared parameters remain frozen.
   This checks one policy step only. No PPO loop, actor, engine or training
   protocol imports the bridge.

### Measuring actual delivery

`Bridge.report()` retains counts, means and maxima without storing a
decision trace. `wait_seconds` and `wait_generations` span admission through
proposal dispatch. `proposal`, `review` and `usable` metrics report source
age and pinned teacher age separately in generations, seconds since local
admission and TV at each available policy check. Only version-eligible
proposals and successful reviews reach the policy check. Time in an upstream
offer slot is outside this clock. Worker completion to poll is recorded
separately for each stage. The worker time includes cleanup.

`usable_per_offer` counts all direct offers, including filtered and rejected
ones. Slot failures are reported separately. `usable_per_proposal` divides
by confirmed proposals seen at a poll. Both return null without a denominator.
Only final verified corrections enter either numerator. On shutdown a
completed unpolled call is charged, waiting jobs are counted as abandoned
and nothing is delivered. In both drained synthetic runs, two of nine
offers and two of seven proposals survived (22.2% and 28.6%).

## Next shadow test

The [offline extension](ei-shadow.md) retained FIFO. Priority reduced wait with extra polls but fell short of random selection on locked passes per window and per proposal CPU second. An independent historical fight screen vetoed one of three policy passes for extra potion use.

Keep EI-02 disabled. Seek separate approval for an isolated EI-01 shadow
comparison with fresh training questions and changing raw and EMA policies.
Use FIFO as the control. Match CPU cost and polling frequency, log both
versions on arrival and consumption and recheck the current favourite after
independent reviews. Keep the existing split, age, survival, resource and
budget vetoes. Use a separate random selection control. Stop on any binding,
version or safety failure. Retain FIFO if priority does not reduce wait
without lowering verified yield. No concurrent run is authorized here.

A later resource study would need distinct usable advice per lost training hour,
third-action reversals, age, drift, drops, memory, throughput and independent
survival outcomes. The fixture spent half its trees on review and complete
fights may cost substantially more per tree. Check whether stopping after
failed four-turn comparisons preserves every accepted pair at lower cost.
Only after timely, affordable, independently safe delivery should a private
trial fork identical optimizer states and compare paired unaided full wins.
Keep inconclusive results isolated.
