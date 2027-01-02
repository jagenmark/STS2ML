# S16 offline qualification

The public APIs and build commands are in [the package guide](__init__.py).
This checklist covers the isolated scratch implementation. It grants no
permission to launch training, activate a live collector or modify S15.

## Inputs

Use a CPU window agreed with the owner. Check live processes and available
RAM, commit and disk before each job. Run a single check at a time with the
CPU interpreter, one Torch thread and an idle process priority. Keep builds,
working copies, reports and checkpoint outputs outside the checkout and live
artifact tree. The staged v114 host must contain the selection patches and
public reward capture. Each host has a separate reader and child environment.

The migration input is a verified, read-only S15 scratch copy. Pass its
original receipt to [migration.convert](migration.py). Use a new empty
directory for each conversion. Runtime changes invalidate the execution
fingerprint. The native builder prints the separate ABI 2 DLL path and digest.
The collector requires a matching, already built S15 encoder. The optional
[public codec](public_codec.py) is a separate CPython extension. Build it
with the CPU interpreter in a fresh external directory. Record its path
and SHA-256 separately from the actor DLL. No runtime path builds it.

```powershell
$env:PYTHONPATH = (Resolve-Path 'experiments/silent_online/public_ppo').Path
& .venv/cpu/Scripts/python.exe -B -m schema16.public_codec $emptyCodecDirectory
```

In a process dedicated to these checks, set the following PowerShell variables
from the repository root. Values prefixed with a dollar sign on the right
refer to the independently verified inputs.

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'Idle'
$python = '.venv/cpu/Scripts/python.exe'
$env:PYTHONPATH = (Resolve-Path 'experiments/silent_online/public_ppo').Path
$s16 = Join-Path $env:PYTHONPATH 'schema16'
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = $env:HIP_VISIBLE_DEVICES = ''
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:S16_ABI2 = $isolatedDll
$env:S16_ABI2_SHA256 = $dllDigest
$env:S16_PUBLIC_CODEC = $verifiedCodecPath
$env:S16_PUBLIC_CODEC_SHA256 = $codecDigest
$env:S16_HOST = $stagedBundle
$env:S16_ORIGINAL = $verifiedCopy
$env:S16_HISTORICAL_ARCHIVE = $migratedArchive
$env:S16_HISTORICAL_RECEIPT = $migrationReceipt
& $python -B -m pytest -p no:cacheprovider -q $s16
```

Use both codec settings for accelerated checks. Omit both in another process
for reference checks. A partial setting, stale source name or wrong digest
fails closed. Trained checkpoint identity includes the enabled binary hash.
Use the same pinned runtime throughout a restore or retry.

[Historical tests](test_historical.py) pin the approved v6144 source receipt,
the host bundle digest and the bank entries they inspect. Check skips. Each
of these extra tests requires an independent CPU window. Set its switch
only for the indicated invocation. The three-host test checks for idle
priority and limits its process and children to one logical CPU.

| Switch set to `1` | Test file and pytest selector | Coverage |
| --- | --- | --- |
| `S16_ALL_LANES` | `test_historical.py -k all_migrated_cursors` | All original S15 transcripts followed by complete S16 proof replay |
| `S16_REAL_GROUP` | `test_historical.py -k interleaved_real_worker` | Three fresh lanes, ready-first RPC, shared-memory actor, nine blocks, panel reply and checkpoint replay |
| `S16_FULL_CLOCKS` | `test_checkpoint.py -k trained_round_trip` | Disposable synthetic CPU fixture with 24 Hybrid steps per update, 16 four-record micros per step, both EMAs and exact next-update comparison |
| `S16_ACTIVE_BOUNDARY` | `test_active_boundary.py` | All eight groups in sequence, original roster-backed selection, real 24-lane staging and active nonzero checkpoint continuation on the group that drew a human deck |

The clock fixture checks the production schedule with tiny repeated inputs.
The [scratch fixture](test_scratch.py) separately checks all 24 owners and
eight groups with reduced geometry. It checks an on-time generation and a
second generation carrying a one-update-old behavior policy. Neither test
publishes a continuation for a real run. No host launches unless historical
tests are explicitly enabled.

The [active boundary test](test_active_boundary.py) also requires
`S16_HUMAN_ROSTERS` to point to a readable directory containing the six
original reset rosters. It verifies their pinned hashes and creates separate
temporary copies. Three hosts and the worker share one logical CPU. Each
group collects 16 rows per lane with a synchronous in-process endpoint.
The test stages these rows, including private critic inputs and cut values,
and discards them. Its optimizer uses only the four synthetic records from
the clock fixture. It checks the complete serialized stream bytes, the
human save's tuple-to-JSON-array representation, bank and updated solver
debt. After restoring, the same native actor must reproduce the next 48
rows from three active lanes. The disposable model and roster copies are
removed on exit.

## Inference evidence

Use [native_qualification.audit](native_qualification.py) on actual public
decisions with an explicit headroom guard. Retain the report, its
`streams.digest`, the source and actor fingerprints, distinct input count,
passes and ordering, and the complete trajectory receipts. Verify the pinned
report with `native_qualification.verify`. It rechecks the original S15 gate,
current execution, encoder and both DLLs.

The comparisons use individual FP32 and matching-precision packed oracles.
FP32 uses maximum absolute **probability** error. Raw logit error is reported
separately. BF16 uses mean KL and top-choice agreement. Require exact legal
masks, S15 zero-adapter results, combat scores and queued logits. Record how
the nonzero weights were obtained. A seeded perturbation establishes
sensitivity and numerical agreement only.

Benchmark the same macro menus with one CPU thread. Keep actor construction
and host RPC out of the prepared, direct, checked and packed timings. Include
staging, memo, queue lifetime and forest completion in queue timing. Count
forced menus in the denominator even though the collector retains their rows
without scoring. Report queue and complete collection separately, with
medians, spread, CPU and wall costs. Compare trajectory identity at zero.
Account for changed choices when comparing a nonzero policy.

## Collection checks

Run [the codec and cache attacks](test_public_codec.py) with the pinned
extension. They check exact receipt bytes, nested public edits, changed
owners, signed zero, malformed data and capacity. The Python fingerprint
remains the reference. The native cache retains up to 2,048 prefixes per
lane, each with at most 768 encoded bytes and its checked immutable fields.
Every owner, sparse row, prior and child is read again at dispatch.
An unsupported representation uses the original canonical encoder.

The history comparison retains one entry per owner and revisits mutable
fields on every call. Only a verified immutable topology may be omitted
from comparison. Changes regenerate the original SHA-256. Snapshots always
recompute the full public payload. Event and encounter summaries retain
at most 128 immutable snapshots each. Projected card fields are capped at
1,024 entries with at most 4,096 encoded key bytes each. Every returned
decision owns its feature maps. The forest wire encoding compresses positive
zero words without dropping known columns or negative zero. Validation
still checks the original logical arrays and the enclosing block digest.

For matched collection timings keep the same hosts, lane seeds, adapters,
actor generation, block length, CPU limits and transfer boundaries. Rotate
the first arm and repeat in reverse order. Include scoring, simulator RPC,
reward reads, stream creation, shard serialization, panel transfer and
validation. Report collector plus simulator CPU and wall separately, along
with payload sizes, paired dispersion and changed decisions. A benchmark
that serializes every reservoir candidate overstates the production panel
traffic. Report that assumption explicitly. A collector-only cost ratio
cannot establish training throughput under overlap.

The performance gate is at least **93% of paired unmodified production S15
end-to-end throughput**, including the overlapping GPU learner. Both arms
must start from the same verified scratch checkpoint. Use eight groups of
three hosts, six practice lanes, gap-v9, 98,304 decisions per update,
8,192 effective rows, 512-row microbatches, two epochs and 24 optimizer
steps. Both rates are 0.00015 for updates 6145 through 7168 and 0.000125
from update 7169 under SCRATCH-05. Retain
BF16, private critic inputs, legal bindings, every forced row, the global
panel, receiver checks and a trained checkpoint readback.

Measure the initial fill, steady overlapping cycles, final drain, publication
and recovery separately. Include group tails, synchronization, practice,
fresh and seed-replay counts, and combined worker and simulator CPU per
decision. A collection-only cost ratio of 1/0.93 (about 1.0753) would use
the whole allowable time increase if collection were the sole bottleneck.
Only matched end-to-end trials can establish the gate. A pass grants no
permission to migrate or promote a model.

## Recovery boundary

Use [checkpoint.cursors](checkpoint.py) before starting worker handoff. At
version zero the stream set is empty. Later checkpoints require all 24 lanes.
Keep the original scratch protocols, practice markers, bank and solver debt.
The migration archive is step zero for the two new Adam slots. At a trained
boundary their expected step is the cumulative inherited step minus the
migration step. The original Adam and NorMuon slots remain cumulative.

Only an externally pinned latest receipt can authorize a trained restore.
Preserve immutable data and receipt pairs after interruption. A retry may
reuse an orphan only if the regenerated bytes match. Verify both EMAs, bank,
streams, clocks, protocol bytes and source before installing the recovered
RNG. Use `expected_previous` for the next publication. Do not recover by
editing a marker, advancing a version manually or replacing an existing file.

The [interruption tests](test_checkpoint.py) exercise both failure points
between writing data, linking the receipt and switching the latest pointer.
They check that the prior pointer remains readable and that replaying an
update produces exactly the same files. Keep the two EMA dictionaries in
model order with shared parameter-name objects after restore. PyTorch
serializes object references, so two equal sets of keys can otherwise
produce different archive bytes. A conflicting retry leaves the committed
pointer and existing orphan in place for investigation.

## Outstanding qualification

ROCm transfer, full-size memory and throughput, eight simultaneous worker
groups with the real human-pool path, full-size update continuity, trained-policy
evaluation, operational watchdogs and live activation require separate
approval and evidence.
