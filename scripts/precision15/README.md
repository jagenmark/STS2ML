# Schema 15 precision experiments

## PERF-18 frozen screen

PERF-18 measures the existing native BF16 actor and an isolated AVX-512 VNNI variant. It also checks ROCm scaled products, a packed public policy forward and backward pass, and concurrent replay. It never advances an optimizer or writes to a checkpoint. Only use the timed commands in a coordinated window after a verified clean stop. See the [operating guide](../../docs/windows-workstation.md) for restart gates and watchdog requirements.

From the repository root, under PowerShell, choose a new output directory. The CPU preparation reads the pinned v4096 checkpoint, verifies component hashes and builds a second DLL in that directory. The source loader requires the original Schema 15 manifest, execution fingerprint and production native hash.

```powershell
$cpu = ".venv/cpu/Scripts/python.exe"
$gpu = ".venv/rocm/Scripts/python.exe"
$src = "scripts/precision15"
$out = "artifacts/perf18-example"
New-Item -ItemType Directory -Path $out
& $cpu -B "$src/common.py"
& $cpu -B "$src/build.py" "$out/native"
& $cpu -B "$src/actor.py" $out --smoke
& $cpu -B "$src/gpu.py" $out --smoke
& $cpu -B -m pytest "$src/test_precision.py" -q
```

With the main run paused and exclusive access confirmed, run these in sequence. The second command takes the existing qualification lock. Each command checks the planned stop and refuses to continue after 30 minutes from the marker timestamp. The operator owns the stop and restart.

```powershell
& $cpu -B "$src/common.py" --latest
& $cpu -B -u "$src/actor.py" $out
& $gpu -B -u "$src/gpu.py" $out gpu
```

The CPU sample follows all 405 recorded decisions on four frozen public trajectories. It scores the 366 menus with multiple choices. Timing includes native validation and policy computation on prepared inputs. It excludes simulation, projection, queue scheduling, actor export and the native queue's inter-decision cache. The INT8 weights come from the production BF16 export, with one signed scale per output. Each token uses an unsigned affine activation scale and zero point, or a symmetric scale with a fixed offset of 128 in the symmetric variant. Integer dot products accumulate into int32. Bias and residual additions use FP32.

The GPU matrix tests use seeded tensors at approximately the observed board-token count per 512 decisions. The policy test repeats real observations to 512 rows, aligning the board-token count to 16. The same centered random vector on legal logits tests the policy gradients without choosing actions. The weight casts and transposes are cached outside timed passes. Activation and gradient scaling, casts and required transposes are included in the dynamic measurements. The combined test overlaps fixed actor and policy workloads. There are no value targets, critic, optimizer, simulation or new games in these timings. Compare training throughput and sample efficiency separately before adoption.

## PERF-19 full-size collection

[Rollout timing](rollout.py) uses the normal scratch learner, optimizer, replay bank, native queue, simulator and eight groups of three lanes. The only actor change is the [worker factory](rollout_actor.py) in private INT8 processes. It selects the two encoder feedforward projections in the pinned PERF-18 DLL. Both arms export a BF16 actor. Only the candidate converts those weights at load, including the packing cost in collection time. Each process group starts with restored lane streams and games in progress. Both checkpoint copies retain the full optimizer, EMA, RNGs, bank, protocols and receipts. Experimental updates remain in memory. There is no live journal, promotion or publication.

The operator coordinated one 25-minute stop. It included the verified restart of the unmodified main run. The private parent [watchdog](rollout_watch.py) uses the workstation's existing recovery route, tracks the job journal and requests cancellation on a stall or after 18 minutes from the stop marker. The ROCm process also checks marker identity, time, watcher presence and memory. The approved window is closed. The code pins that window's marker, native build and first checkpoint. A repeat needs a new, separately approved window, independent wake verification, matching new pins, a new output directory and the normal [stop and resume checks](../../docs/windows-workstation.md#stop-and-continue-the-main-run).

For each block, exclude the initial non-overlapped rollout and the first overlapped interval. For each later interval, measure from actor export through the slower of a new collection and a full two-epoch GPU update on the preceding collection. The final collection contributes to throughput and drift but has no subsequent learner step. The journal stores that new collection under `collection` and `collect_s`. The nested `update` records the preceding batch. Sum equal-work wall times for the throughput ratio. Pair observations by starting checkpoint and step. Different sampled actions can change the game trajectory, so equal positions in time need not contain the same observations.

For each collection, score the existing uniform combat and macro reservoirs with both native actors outside the timed interval. Use the exact exported weights that generated the batch. Check the actual queue log probabilities against the selected precision. Weight stratum means by the number of eligible decisions in that domain and collection. Forced decisions contribute to training throughput and are excluded from the fidelity sample.

The first v4127 attempt stopped during host startup before any complete collection. The operator ran both v4127 arms with `--late-only` using the same snapshot in the sibling directory ending in `-b`. The report retains the interrupted restore separately and checks the retry receipts, execution settings and arm order. Each arm completed six private updates at v4100 and five at v4127.

The [results](../../docs/evidence/perf19.md) use the preplanned warm intervals. The report also includes all overlapped intervals and the first, zero-lag updates separately. To reproduce the figures and verify the recorded restart, use the JSON report. With the original journals and private snapshots available locally, the second command also checks the source copies and reconstructs the measurements. Neither launches a simulator or a training job.

```powershell
py -3.14 scripts/precision15/report_rollout.py docs/evidence/perf19.json
py -3.14 scripts/precision15/report_rollout.py artifacts/perf19-20261227
```
