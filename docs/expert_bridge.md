# EI-01 and EI-02 · Isolated PIMC advice bridge

## EI-01 queue decision before testing

Decide which queue deserves a separately scheduled, read-only shadow test.
Compare the existing selective FIFO bridge against prioritizing newer
requests, then those within the drift limit, then disagreements. Keep four
slots including the non-preemptible worker, identical gates and the same
time window. Never use a search result to choose its place in the queue.

Use one low-priority CPU thread, no engine, optimizer or concurrent PPO.
Replay the [280 timed teacher calls](pimc-closeout-v21618.md#which-questions-produced-confirmations)
against 35 saved eight-actor generations. Compare 32 fixed paired orders
to check sensitivity to arrival order. Poll once per learner start and
reserve the next poll for review when the current policy passes. Repeat
with every fourth poll missed and every fifth dispatched answer lost.
Check real policy changes separately, including [v17920 to v17941](pimc-feedback-v17920.md).
Use only small aggregate evidence. Do not assign new provenance to old jobs.

Advance priority to a shadow comparison only if mean queue wait falls
by at least 25% in both conditions, mean distinct recommendations
passing the current-policy check per window does not fall in either
and no stale, duplicate or unsafe delivery escapes the fixture gates.
Stop on broken identity, mismatched clocks or accounting errors.
Keep FIFO on a mixed result. These are screening thresholds. Archived
policy checks cannot establish verified yield, safety or training cost.

## EI-02 synthetic bridge

## Decision before testing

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
main-run change or gameplay estimate is in scope. [EI-01](experiments/README.md)
must establish fresh delivery and acceptable cost alongside changing policies
before any separately authorized, isolated training comparison. Follow the
[roadmap](roadmap.md) and [operating rules](../AGENTS.md#active-main-run).

## Reproduce the offline check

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

The [entry point](../experiments/silent_online/public_ppo/expert_bridge_shadow.py)
defaults to off and only reads the nine [synthetic cases](../experiments/silent_online/public_ppo/expert_bridge_cases.json).
It accepts a smaller tree cap through `--trees`. Each tree counts one action
in one world at one horizon. Wall seconds cover worker calls in this process.
The replay drains each offer before publishing the next. It measures gate
accounting at age zero and cannot measure concurrent throughput. The
[tests](../experiments/silent_online/public_ppo/test_expert_bridge.py) separately
exercise blocked workers, queue expiry and policy changes during delivery.

## Measured on 12 December 2026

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
the control parameters and Adam state byte for byte. All 34 bridge tests
passed, including a simulated lane through the existing PIMC search and
confirmation code. A separate regression read the saved [Vantom
summary](evidence/pimc-horizon-v19328-69.json). Nine survival losses against
each alternative trigger the veto. That archive is only a test assertion.

## Data flow and limits

1. The [bridge](../experiments/silent_online/public_ppo/expert_bridge.py)
   accepts a matching local public row, EMA probabilities and raw logits.
   `ingest(folder, generation, snapshot)` uses the existing
   [Offers](../experiments/silent_online/public_ppo/expert_service.py) reader.
   The caller supplies a lookup from row digest to this triple. Direct
   `offer` accepts a job from [package](../experiments/silent_online/public_ppo/expert_stream.py),
   which excludes replay and remembered draw order risks. Enrol an explicit
   training seed list and exclude held-out games by original seed. The
   trusted private save must match the allowlist. Only the two public policies
   enter selection. Take a differing favourite or a raw top-two probability
   gap below 0.25. Suppress repeated root or encoded-row hashes for the session.
2. One dedicated background thread serializes jobs. Capacity defaults to four
   including work in flight. Drop full queues and expire unstarted requests
   after three generations. Reserve up to 16 trees for the existing pruned
   4 × 2 search and four-world confirmation. The [private adapter](../experiments/silent_online/public_ppo/expert_bridge_teacher.py)
   requires a preconfigured isolated, settled, low-priority worker with
   frozen EMA inference and the original feedback budget. Its owner must
   provision and verify the host and checkpoint as in the
   [existing service](../experiments/silent_online/public_ppo/expert_service.py).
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
   weakest margin to [PairBatch](../experiments/silent_online/public_ppo/expert_learning.py).
   It uses a one-layer width-128 CPU Net13, the [distillation](../experiments/silent_online/public_ppo/pimc_expert_student.py)
   policy parameters, zero initial combat output weights and fixed log priors.
   A separate positive-advantage sample supplies the clipped PPO policy term
   and combat entropy. Each arm starts from identical parameters and empty
   Adam state. Critics, macro slices and shared parameters remain frozen.
   This checks one policy step only. No PPO loop, actor, engine or training
   protocol imports the bridge.

## Decision

Keep EI-02 disabled. First run a separately scheduled EI-01 shadow comparison
with changing raw and EMA policies. Compare the selector with random offers
at matched CPU cost. Record distinct usable advice per lost training hour,
third-action reversals, age, drift, drops, memory, throughput and independent
survival outcomes. The fixture spent half its trees on review and complete
fights may cost substantially more per tree. Check whether stopping after
failed four-turn comparisons preserves every accepted pair at lower cost.
Only after timely, affordable, independently safe delivery should a private
trial fork identical optimizer states and compare paired unaided full wins.
Keep inconclusive results isolated.
