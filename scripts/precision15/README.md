# Schema 15 precision screen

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
