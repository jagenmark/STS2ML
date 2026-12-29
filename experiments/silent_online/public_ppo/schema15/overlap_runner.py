"""Native overlap for qualification and the Phase 4 student."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes
from dataclasses import replace
import hashlib
import json
import multiprocessing as mp
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
import os
import pickle
import random
import shutil
import threading
from time import perf_counter, sleep
import zlib

import numpy as np
import psutil

from .kickstart import LIVE, environment, initialize
from .overlap_collect import ROOT, ROWS, PER_LANE, FreshBank, worker, bundle

GIB = 2**30
RECYCLE_PRIVATE = 7 * GIB
HARD_PRIVATE = 15 * GIB // 2
OPERATING = (4, 7.5, 15)
RESTART = (15, 26, 15)
SHAPES = ((4, 256, 512), (4, 256, 768), (6, 256, 512))
STOP = bundle.ROOT / "public-ppo-schema14-v114-main" / "STOP"


def free():
    status = (ctypes.c_ulonglong * 8)()
    status[0] = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Cannot sample headroom")
    return [v / GIB for v in (status[2], status[4], shutil.disk_usage(ROOT).free)]


def safe(sample, limits):
    return all(x >= y for x, y in zip(sample, limits, strict=True))


def isolated():
    if not STOP.is_file() or (ROOT / "STOP").exists():
        raise InterruptedError("Qualification stopped or main no longer paused")
    if ROOT.resolve() != bundle.ROOT.resolve() / ROOT.name:
        raise ValueError("Unexpected qualification root")


def restart_gate(timeout=600):
    samples = []
    deadline = perf_counter() + timeout
    while True:
        isolated()
        reading = free()
        if safe(reading, RESTART):
            samples.append(reading)
            if len(samples) == 4:
                return samples
        else:
            samples.clear()
        if perf_counter() >= deadline:
            raise RuntimeError(f"Four-sample restart gate unavailable: {reading}")
        sleep(2)


class Monitor:
    def __init__(self, cancel):
        self.cancel = cancel
        self.done = threading.Event()
        self.process = psutil.Process()
        self.minimum = [float("inf")] * 3
        self.peak = 0
        self.failure = None
        self.samples = 0
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def sample(self):
        isolated()
        sample = free()
        private = self.process.memory_info().private
        self.minimum = list(map(min, self.minimum, sample))
        self.peak = max(self.peak, private)
        self.samples += 1
        if not safe(sample, OPERATING) or private >= HARD_PRIVATE:
            raise RuntimeError(f"Helmer guard tripped: free={sample} private={private / GIB}")

    def check(self):
        if self.failure:
            raise self.failure
        if self.cancel.is_set():
            raise InterruptedError("Worker cancelled")

    def watch(self):
        try:
            while not self.done.wait(0.25):
                self.sample()
        except BaseException as exc:
            self.failure = exc
            self.cancel.set()

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()
        if self.failure:
            raise self.failure

    def metrics(self):
        import torch

        return dict(
            min_ram_commit_disk_gib=self.minimum,
            peak_private_bytes=self.peak,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            samples=self.samples,
        )


class Rollout:
    def __init__(self, version, count):
        self.version = version
        self.count = count
        self.lanes = {}
        self.blocks = {}
        self.samples = {}
        self.counts = [0, 0]
        self.metrics = Counter()
        self.bytes = 0
        self.expansion = Counter()

    def accept(self, descriptors):
        for key, (name, size, crc) in descriptors.items():
            if key in self.blocks:
                raise ValueError("Duplicate lane block")
            self.blocks[key] = (SharedMemory(name), size, crc)
            self.bytes += size

    def pop(self, key):
        h, size, crc = self.blocks.pop(key)
        try:
            data = h.buf[:size]
            try:
                if zlib.crc32(data) != crc:
                    raise ValueError("Corrupt lane block")
                # Copy before closing the Windows mapping. No external pickle sources.
                return pickle.loads(bytes(data))
            finally:
                data.release()
        finally:
            h.close()

    def close(self):
        while self.blocks:
            self.blocks.popitem()[1][0].close()

    def join(self, name):
        return np.concatenate([self.lanes[i][name] for i in range(24)])


class Groups:
    def __init__(self, folder, shape, monitor, bank, streams, frozen=None):
        self.frozen = frozen
        self.folder, self.shape, self.monitor = folder, shape, monitor
        self.bank, self.streams = bank, streams
        self.fresh_only = isinstance(bank, FreshBank)
        self.procs = {}

    def receive(self):
        pending = set(self.procs)
        deadline = perf_counter() + 240
        while pending:
            self.monitor.check()
            if perf_counter() > deadline:
                raise TimeoutError("Actor group timeout")
            for conn in wait(pending, timeout=0.25):
                pending.remove(conn)
                result = conn.recv()
                if isinstance(result, str) and result != "ready":
                    raise RuntimeError(result)
                yield conn, result

    def __enter__(self):
        ctx = mp.get_context("spawn")
        try:
            for i in range(8):
                parent, child = ctx.Pipe()
                streams = {j: self.streams[j] for j in range(i, 24, 8)} if self.streams else {}
                proc = ctx.Process(
                    target=worker,
                    kwargs=dict(fresh_only=True) if self.fresh_only else {},
                    args=(
                        child,
                        self.monitor.cancel,
                        self.folder,
                        i,
                        self.shape,
                        streams,
                        self.frozen,
                    ),
                )
                proc.start()
                child.close()
                self.procs[parent] = (i, proc)
            for _, msg in self.receive():
                if msg != "ready":
                    raise ValueError("Incomplete worker startup")
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *exc):
        self.monitor.cancel.set()
        for conn in self.procs:
            try:
                conn.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
            conn.close()
        for _, proc in self.procs.values():
            proc.join(20)
            if proc.is_alive():
                proc.terminate()
                proc.join()
            proc.close()

    def collect(self, version, actor, count, target, temperature=1.0):
        from schema14_workers import _panel

        started = perf_counter()
        batch = Rollout(version, count)
        plans = self.bank.plan()
        reports = {}
        priorities = [[], []]
        try:
            with ExitStack() as stack:
                if self.shape:
                    block = SharedMemory(create=True, size=len(actor))
                    stack.callback(block.close)
                    block.buf[: len(actor)] = actor
                    publication = (block.name, len(actor), zlib.crc32(actor))
                else:
                    publication = stack.enter_context(_panel(actor))
                for conn, (group, _) in self.procs.items():
                    conn.send(
                        (
                            version,
                            self.bank.generation,
                            publication,
                            plans.get(group, []),
                            count,
                            target,
                            temperature,
                        )
                    )
                for conn, (lanes, desc, report, metrics, counts, keys) in self.receive():
                    i = self.procs[conn][0]
                    if set(lanes) != set(range(i, 24, 8)) or any(
                        len(r["choice"]) != count or r["stream"]["last_version"] != version
                        for r in lanes.values()
                    ):
                        raise ValueError("Incomplete actor group")
                    batch.accept(desc)
                    batch.lanes.update(lanes)
                    batch.metrics.update(metrics)
                    reports[i] = report
                    for j in (0, 1):
                        batch.counts[j] += counts[j]
                        priorities[j].extend(keys[j])
                requested = {
                    key for bucket in priorities for _, key in sorted(bucket, reverse=True)[:128]
                }
                for conn in self.procs:
                    conn.send(requested)
                for _, samples in self.receive():
                    batch.samples.update(samples)
                if set(batch.samples) != requested or len(requested) != sum(
                    min(n, 128) for n in batch.counts
                ):
                    raise ValueError("Incomplete KL panel")
            if sum(
                v for k, v in batch.metrics.items() if k.startswith("gap_") and k.endswith("_rows")
            ) != count * (0 if self.fresh_only else 6):
                raise ValueError("Incomplete gap-v4 accounting")
            if self.fresh_only and any(
                lane["practice"]
                or lane["replay"]
                or "practice" in lane["stream"]
                or any(e.get("practice") or e.get("seed_replay") for e in lane["episodes"])
                for lane in batch.lanes.values()
            ):
                raise ValueError("Non-fresh collection")
            self.bank.finish(reports, plans)
            self.streams = {i: r["stream"] for i, r in batch.lanes.items()}
            batch.finished = perf_counter()
            batch.seconds = batch.finished - started
            return batch
        except BaseException as exc:
            if not self.monitor.cancel.is_set():
                self.monitor.failure = exc
                self.monitor.cancel.set()
            batch.close()
            raise


def snapshot(model, shape, version):
    if shape:
        from .export import export_actor

        return export_actor(model.actor, bf16=True)
    from schema14_native import NativeActor, checked_bf16
    from schema14_collect import FrozenBehavior, _digest
    from schema14_calc import vocabulary

    actor = NativeActor(
        checked_bf16(),
        model.actor.trunk,
        model.actor.policy,
        behavior={k: t.cpu() for k, t in model.actor.state_dict().items()},
    )
    return FrozenBehavior(actor, version, "s15-control", _digest(vocabulary()[0]))


def freeze(batch, learner, control=None, device="cuda"):
    import torch
    from .packed_batch import collate
    from .packed_learner import FixedPanel

    ids = sorted(batch.samples)
    rows, logs = zip(*(batch.samples[i] for i in ids), strict=True)
    if control:
        commands = rows
        public = control.slice([i * batch.count + j for i, j in ids], None).public
    else:
        commands = [r.bindings for r in rows]
        public = collate(rows).to(device).public
    padded = torch.nn.utils.rnn.pad_sequence(
        [torch.from_numpy(a) for a in logs], batch_first=True, padding_value=-torch.inf
    )
    return FixedPanel.freeze(
        public,
        commands,
        (batch.version, learner.version),
        batch.counts,
        padded.to(device),
        learner.model,
        temperature=learner.temperature,
    )


def student_batches(batch, target, micro, device):
    import torch
    from .block_transfer import Bounds, Transfers, pack_micro
    from .packed_batch import collate

    # Pop and pack micro-slices once per 1,024-row block, coalescing tensors into
    # leased pinned host buffers on a single reused GPU copy stream. The resulting
    # micro-slices serve both target_pass and the two PPO training epochs.
    dev = torch.device(device)
    pool = Transfers(dev, prefetch=dev.type == "cuda")
    bounds = Bounds()
    cuts = []
    private = []
    try:
        for i in range(24):
            r = batch.lanes[i]
            for j in range(0, batch.count, target):
                block = batch.pop((i, j))
                batch.expansion.update(
                    packed_records=len(block.tag_ids),
                    board_tokens=int(block.lengths.sum()),
                    board_pairs=int(block.lengths @ block.lengths),
                    menu_tokens=int(block.menus.sum()),
                    menu_pairs=int(block.menus @ block.menus),
                )
                if not np.array_equal(block.macro, r["macro"][j : j + target]):
                    raise ValueError("Domain order mismatch")
                slices = pack_micro(block, r, j, target, micro, pool, bounds, f"lane{i}_block{j}")
                yield None, slices
            if r["cut"] is not None:
                cuts.append(r["cut"])
                private.append(r["private"][:, -1])
        if cuts:
            from torch.nn.utils.rnn import pad_sequence

            priv = tuple(
                pad_sequence([torch.from_numpy(x[k]).long() for x in private], batch_first=True)
                for k in (0, 1)
            )
            yield pool.move(collate(cuts, private=priv)), []
    finally:
        pool.close()


def control_generation(batch, device):
    from schema14_packed import GpuGeneration
    from schema14_shard import FlatBatch, decode_flat
    from .benchmark_control import Generation

    parts = [decode_flat(batch.pop((i, 0)), i, batch.version, "s15-control")[0] for i in range(24)]
    obj = Generation.__new__(Generation)
    flat = FlatBatch(parts)
    del parts
    obj.generation = GpuGeneration(flat, device)
    return obj


def control_batches(batch, generation, target, micro, device):
    import torch

    aux = torch.from_numpy(batch.join("aux")).to(device)
    n = batch.count * 24
    for start in range(0, n, target):
        yield (
            generation.slice(range(start, start + target), None),
            [
                generation.slice(range(j, j + micro), aux[j : j + micro])
                for j in range(start, start + target, micro)
            ],
        )
    if generation.generation.flat.n_obs > n:
        yield generation.slice(range(n, generation.generation.flat.n_obs), None), []


def successors(terminal, count):
    cuts = terminal.copy()
    cuts[count - 1 :: count] = True
    successor = np.arange(1, len(cuts) + 1)
    successor[terminal] = 0
    successor[cuts & ~terminal] = len(cuts) + np.arange(np.count_nonzero(cuts & ~terminal))
    return cuts, successor


def stage_ordered(batch, learner, shape, micro, generation, monitor, device):
    import torch
    from .packed_learner import target_pass

    n = batch.count * 24
    batches = (
        student_batches(batch, micro * 2, micro, device)
        if shape
        else control_batches(batch, generation, micro * 2, micro, device)
    )
    training = []
    predicted = []
    macro = []
    for boot, train in batches:
        monitor.check()
        if boot is not None:
            predicted.append(target_pass(learner.model, boot, temperature=learner.temperature))
            macro.append(boot.public.macro)
        else:
            for sl in train:
                predicted.append(target_pass(learner.model, sl, temperature=learner.temperature))
                macro.append(sl.public.macro)
        training.extend(train)
    if batch.blocks or len(training) * micro != n:
        raise ValueError("Lost rollout rows")
    return training, torch.cat(predicted), torch.cat(macro)


def update_ema(ema, state, rows, ema5m=None):
    import torch

    with torch.no_grad():
        for values, half in ((ema, 40_000_000), (ema5m, 5_000_000)):
            if values is not None:
                torch._foreach_lerp_(
                    list(values.values()), [state[k] for k in values], 1 - 0.5 ** (rows / half)
                )


def update(batch, learner, ema, shape, micro, monitor, device="cuda"):
    import torch
    from .packed_learner import importance_stats, targets
    from .gpu_benchmark import storage_bytes

    start = perf_counter()
    version = learner.version
    warmup = learner.warming
    count = batch.count
    n = count * 24
    fine = getattr(learner, "shuffle_chunk", 512) == 8
    effective_rows = learner.rows_for_update(version + 1) if fine else 8192
    if fine and (
        shape != SHAPES[1] or micro != 512 or count != PER_LANE or getattr(learner, "fading", None)
    ):
        raise ValueError("Invalid fine shuffle geometry")
    if batch.version not in (version, version - 1) or count % (2 * micro) or n % effective_rows:
        raise ValueError("Unexpected lag or slice")
    if learner.kickstart and version <= 2 and batch.version != version:
        raise ValueError("Kickstart requires fresh synchronized behavior")
    generation = None if shape else control_generation(batch, device)
    fixed = freeze(batch, learner, generation, device)
    arm = getattr(learner, "fading", None)
    if arm is not None:
        arm.begin(learner, batch, fixed)
    scores = [fixed.score(learner.model, at_start=True)]
    if warmup:
        # Compare actual BF16 behavior logits. The GPU training scatter uses
        # floating-point atomics, which can vary across identical forwards.
        from .native_actor import NativeActor, Prepared

        menus = Prepared(batch.samples[k][0] for k in sorted(batch.samples))

        def behavior_logits():
            actor = NativeActor(snapshot(learner.model, shape, version))
            result = actor.bind(menus).run()
            return result.logits[result.legal]

        before = behavior_logits()
        frozen = state_fingerprint(learner.model.actor.state_dict())
    learner.begin_update()
    if fine:
        from . import mix

        training, perm, predicted, macro_all = mix.stage(batch, learner, monitor, device)
    else:
        training, predicted, macro_all = stage_ordered(
            batch, learner, shape, micro, generation, monitor, device
        )
    terminal = batch.join("terminal")
    cuts, successor = successors(terminal, count)
    if len(predicted) != n + np.count_nonzero(cuts & ~terminal):
        raise ValueError("Missing or extra cut predictions")
    behavior = torch.from_numpy(batch.join("logp")).to(device)
    labels = targets(
        predicted,
        behavior,
        batch.join("reward"),
        terminal,
        cuts,
        macro_all.cpu().numpy(),
        successor,
    )
    iw_stats = importance_stats(predicted[:n, 0], behavior, macro_all[:n])
    staging = perf_counter() - start
    if fine:
        training = mix.attach(training, labels, perm)
        schedule = mix.epochs(len(training), version, effective_rows)
    else:
        training = [
            replace(b, targets=t) for b, t in zip(training, labels.split(micro), strict=True)
        ]
        rng = random.Random(15 + version)
    steps = 0
    group = effective_rows // micro
    if arm is not None and arm.dry:
        rng.shuffle(training)
        return arm.measure(learner, training, group, monitor)
    for _ in range(2):
        if not fine:
            rng.shuffle(training)
        for k in range(0, len(training), group):
            monitor.check()
            learner.step([training[i] for i in next(schedule)] if fine else training[k : k + group])
            steps += 1
        scores.append(fixed.score(learner.model))
        if warmup and (
            state_fingerprint(learner.model.actor.state_dict()) != frozen
            or not np.array_equal(before, behavior_logits())
        ):
            raise ValueError("Policy changed during critic warmup")
    stats = learner.end_update()
    if steps * effective_rows != 2 * n or stats["aux_microbatches"] * micro != (
        0 if warmup else 2 * n
    ):
        raise ValueError("Incomplete epochs")
    with torch.no_grad():
        state = learner.model.state_dict()
        tensors = list(state.values()) + [
            v
            for opt in learner.optimizer.state.values()
            for v in opt.values()
            if isinstance(v, torch.Tensor) and v.device.type != "cpu"
        ]
        if not torch.stack([x.isfinite().all() for x in tensors]).all():
            raise ValueError("Nonfinite weights")
        if not warmup:
            update_ema(ema, state, n, getattr(learner, "ema5m", None))
    if device == "cuda":
        torch.cuda.synchronize()
    practice = sum(r["practice"] for r in batch.lanes.values())
    replay = sum(r["replay"] for r in batch.lanes.values())
    reserved = getattr(learner, "practice_lanes", 6)
    if replay != batch.metrics["gap_seed_rows"] or not 0 <= practice + replay <= reserved * count:
        raise ValueError("Invalid practice or seed accounting")
    return dict(
        version=version + 1,
        optimizer=learner.kind,
        normuon_lr=learner.optimizer.param_groups[1]["lr"]
        if learner.kind == "normuon" and not warmup
        else None,
        policy_update=learner.controller.completed,
        aux_ramp=min(1, learner.controller.completed / 64),
        critic_only=warmup,
        terminal=int(terminal.sum()),
        macro_decisions=int(batch.join("macro").sum()),
        combat_decisions=int(n - batch.join("macro").sum()),
        **learner.metrics(),
        **(arm.metrics(learner, batch) if arm is not None else {}),
        rows=n,
        steps=steps,
        epochs=2,
        nonfinite=0,
        micro=micro,
        target=2 * micro,
        lag=version - batch.version,
        panel_versions=fixed.versions,
        panel_choice_counts=fixed.counts,
        panel=scores,
        panel_bytes=storage_bytes(fixed),
        sampled_start_log_ratio=float((predicted[:n, 0] - behavior).mean()),
        ppo_reference="start",
        temperature=learner.temperature,
        importance_weights=iw_stats,
        aux=stats,
        lr=learner.optimizer.param_groups[0]["lr"],
        stage_and_target_s=staging,
        learner_s=perf_counter() - start,
        collect_s=batch.seconds,
        shard_bytes=batch.bytes,
        per_decision={k: v / n for k, v in batch.expansion.items()},
        practice=practice,
        seed_replay=replay,
        fresh=n - practice - replay,
        gap={k: v for k, v in batch.metrics.items() if k.endswith("_rows")},
    )


def write_json(path, value):
    raw = json.dumps(value, allow_nan=False, indent=2)
    temp = path.with_suffix(".tmp")
    temp.write_text(raw + "\n", encoding="utf8")
    temp.replace(path)


def archive_live_ema(journal, version, ema, ema5m=None):
    """Keep standalone snapshots on the absolute 64-update publication grid."""
    if version % 64 == 0:
        from .live import archive_ema

        archive_ema(journal, version, ema, ema5m)


def recycle(origin, version, private):
    return (
        version > origin
        and version % 64 == 0
        and (version - origin >= 256 or private >= RECYCLE_PRIVATE)
    )


def configure_curriculum(practice_lanes):
    if practice_lanes == 6:
        environment()
    elif practice_lanes == 0:
        for key in ("STS2_S14_BANK", "STS2_S14_HUMAN", "STS2_S14_GAP"):
            os.environ.pop(key, None)
        os.environ.update(STS2_S14_NATIVE_BF16="1", STS2_S14_GROUP_CACHE="1")
    else:
        raise ValueError("Expected zero or six practice lanes")


def verify_native_parity(shape):
    from .manifest import manifest_hash, execution_fingerprint
    from .native_actor import DLL

    proof = json.loads(
        (DLL.parent / ("report-" + "x".join(map(str, shape)) + ".json")).read_bytes()
    )
    gate = proof["gate"]
    if (
        proof["manifest"] != manifest_hash()
        or proof.get("execution_fingerprint") != execution_fingerprint()
        or proof["shape"] != list(shape)
        or proof["dll_sha256"] != hashlib.sha256(DLL.read_bytes()).hexdigest()
        or gate["mask_errors"]
        or gate["rows"] < 10000
        or not 0 <= gate["fp32_max_error"] <= 2e-5
        or not 0 <= gate["bf16_mean_kl"] <= 0.001
        or not 0.99 <= gate["bf16_top1"] <= 1
    ):
        raise RuntimeError("Missing or stale native parity")
    return proof["dll_sha256"]


def run(
    folder,
    shape,
    micro,
    updates,
    resume=False,
    *,
    preflight=None,
    optimizer="adam",
    normuon_lr=5e-5,
    temperature=1.0,
    init_from_student=None,
    live=False,
    fading=None,
    shuffle_chunk=512,
    effective_rows=8192,
    practice_lanes=6,
):
    from schema14_curriculum import Bank
    from .manifest import manifest_hash, execution_fingerprint
    import torch
    from .packed_learner import Learner, ScratchLearner
    from .packed_model import PackedSchema15Model
    from .benchmark_control import ControlModel
    from schema14_main import release_update_cache

    isolated()
    scratch = shuffle_chunk == 8
    if scratch:
        if (
            not live
            or fading
            or init_from_student is not None
            or micro != 512
            or effective_rows not in (4096, 8192)
            or optimizer != "normuon"
            or normuon_lr != ScratchLearner.LR
            or temperature != 1.0
        ):
            raise ValueError("Invalid scratch configuration")
    elif (shuffle_chunk, effective_rows, practice_lanes) != (512, 8192, 6):
        raise ValueError("Invalid legacy configuration")
    if live:
        expected = LIVE if fading is None else fading.folder
        if (
            folder.resolve() != expected
            or shape != SHAPES[1]
            or (not scratch and (init_from_student is None) != resume)
        ):
            raise ValueError("Invalid Phase 4 configuration")
        if (folder / "STOP").exists():
            raise InterruptedError("Live training paused")
    elif folder.resolve().parent != ROOT or init_from_student is not None:
        raise ValueError("Invalid qualification directory or initialization")
    if folder.is_symlink() or micro not in (256, 512):
        raise ValueError("Invalid run directory or slice")
    configure_curriculum(practice_lanes)
    native = verify_native_parity(shape) if shape else None
    if live:
        from .accelerated import kernels

        kernels()
    torch.set_num_threads(1)
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Exclusive Helmer ROCm window required")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(515)
    cancel = mp.get_context("spawn").Event()
    monitor = Monitor(cancel)
    origin = 0
    evidence = dict(
        preflight=preflight,
        shape=shape,
        micro=micro,
        target=2 * micro,
        pid=os.getpid(),
        manifest=manifest_hash(),
        execution_fingerprint=execution_fingerprint(),
        native=native,
        bundle=bundle.SIGNATURE,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        updates=[],
    )
    if resume and not folder.is_dir():
        raise FileNotFoundError(folder)
    folder.mkdir(exist_ok=resume or scratch)
    path = folder / ("resume.json" if resume else "run.json")
    journal = None
    reason = "error"
    train = folder / "train" if live else folder
    if live and not resume:
        train.mkdir()
    try:
        with monitor:
            model = (PackedSchema15Model(shape, bf16=True) if shape else ControlModel()).to("cuda")
            if init_from_student is not None:
                initialize(model, init_from_student)
            learner = (
                ScratchLearner(model, effective_rows=effective_rows, practice_lanes=practice_lanes)
                if scratch
                else Learner(
                    model,
                    seed=9,
                    optimizer=optimizer,
                    normuon_lr=normuon_lr,
                    kickstart=live,
                    temperature=temperature,
                )
            )
            learner.fading = fading
            ema = {
                k: x.clone()
                for k, x in model.state_dict().items()
                if not k.startswith("aux_heads.")
            }
            bank = Bank(None, 0) if practice_lanes else FreshBank(None, 0)
            streams = {}
            if resume:
                bank, streams, evidence["restore"] = restore(train, shape, micro, learner, ema)
                origin = learner.version
                if scratch:
                    evidence["next_update_lr"] = learner.rate_for_update(origin + 1)
                    evidence["next_effective_rows"] = learner.rows_for_update(origin + 1)
                    print("Scratch next update", origin + 1, evidence["next_update_lr"],
                          evidence["next_effective_rows"], flush=True)
            if live:
                from .live import Segment

                if not scratch and origin < 51:
                    updates = min(updates, 51 - origin)
                journal = Segment(
                    folder,
                    origin,
                    optimizer,
                    normuon_lr,
                    temperature=temperature,
                    shuffle_chunk=shuffle_chunk,
                    effective_rows=effective_rows,
                    practice_lanes=practice_lanes,
                )
            from contextlib import nullcontext

            print("Starting hosts", shape, monitor.metrics(), flush=True)
            with (
                fading.teacher(origin) if fading else nullcontext() as frozen,
                Groups(folder, shape, monitor, bank, streams, frozen) as groups,
                ThreadPoolExecutor(1) as pool,
            ):
                if live and not resume:
                    publish(train, shape, micro, learner, ema, groups)
                if live and (folder / "STOP").exists():
                    reason = "stop"
                    return
                evidence["ready"] = perf_counter()
                evidence["restored_streams"] = len(streams)
                actor = snapshot(model, shape, origin)
                batch = groups.collect(origin, actor, PER_LANE, 2 * micro, temperature)
                print("Initial collection", batch.seconds, monitor.metrics(), flush=True)
                for age in range(1, updates + 1):
                    start = perf_counter()
                    version = learner.version
                    stopping = live and (folder / "STOP").exists()
                    episodes = (
                        [e for lane in batch.lanes.values() for e in lane["episodes"]]
                        if live
                        else []
                    )
                    actor = snapshot(model, shape, version)
                    boundary = (version + 1) % 64 == 0 or (
                        fading is not None and version + 1 in fading.keep
                    )
                    pending = (
                        pool.submit(
                            groups.collect, version, actor, PER_LANE, 2 * micro, temperature
                        )
                        if age < updates and not boundary and not (stopping or learner.warming)
                        else None
                    )
                    try:
                        row = update(batch, learner, ema, shape, micro, monitor)
                        end = perf_counter()
                        if fading is not None and fading.dry:
                            batch.close()
                            reason = "measured"
                            return
                        if (
                            (age == 1 or age % 16 == 0)
                            and torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
                            >= 1.5 * GIB
                        ):
                            row["trim"] = release_update_cache(torch, desktop=False)
                        batch.close()
                        if pending:
                            batch = pending.result()
                            row.update(
                                learner_last=end >= batch.finished, next_collect_s=batch.seconds
                            )
                    except BaseException:
                        cancel.set()
                        batch.close()
                        raise
                    monitor.check()
                    stopping = live and (stopping or (folder / "STOP").exists())
                    if boundary or (
                        live and not pending and (stopping or age == updates or version == 1)
                    ):
                        if pending:
                            raise RuntimeError("Publication requires a drained generation")
                        evidence["publication"] = publish(train, shape, micro, learner, ema, groups)
                    row.update(
                        start_time=start,
                        elapsed=perf_counter() - start,
                        overlap=bool(pending),
                        private=monitor.process.memory_info().private,
                    )
                    if journal:
                        archive_live_ema(journal, version + 1, ema, getattr(learner, "ema5m", None))
                        row.update(learner_start=start, learner_end=end)
                        if scratch:
                            journal.effective_rows = learner.rows_for_update(version + 1)
                            if row["steps"] * journal.effective_rows != 2 * row["rows"]:
                                raise ValueError("Scratch batch schedule mismatch")
                        journal.record(row, episodes, free())
                    evidence["updates"].append(row)
                    evidence["memory"] = monitor.metrics()
                    write_json(path, evidence)
                    print(
                        row["version"],
                        row["elapsed"],
                        row["learner_s"],
                        row.get("next_collect_s"),
                        evidence["memory"],
                        flush=True,
                    )
                    if stopping and not pending:
                        reason = "stop"
                        break
                    if recycle(origin, version + 1, row["private"]):
                        reason = "recycle"
                        break
                    if not pending and age < updates:
                        actor = snapshot(model, shape, version + 1)
                        batch = groups.collect(version + 1, actor, PER_LANE, 2 * micro, temperature)
                else:
                    reason = "safety" if learner.kickstart and learner.version == 51 else "complete"
    except BaseException as exc:
        evidence["error"] = str(exc)
        raise
    finally:
        if journal:
            journal.close(reason)
        evidence["memory"] = monitor.metrics()
        write_json(path, evidence)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def state_fingerprint(value):
    """Hash nested optimizer and controller tensors independently of device and pickle layout."""
    import torch

    h = hashlib.sha256()

    def visit(x):
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu().contiguous()
            if not torch.isfinite(t).all():
                raise ValueError("Nonfinite checkpoint")
            h.update(str((t.dtype, tuple(t.shape))).encode())
            h.update(t.numpy().tobytes())
        elif isinstance(x, (tuple, list, dict)):
            h.update(str((type(x), len(x))).encode())
            if isinstance(x, dict):
                for key in sorted(x, key=str):
                    visit(key)
                    visit(x[key])
            else:
                for v in x:
                    visit(v)
        else:
            h.update(json.dumps(x, allow_nan=False).encode() + b"\0")

    visit(value)
    return h.hexdigest()


def training_sources():
    """Bind new learner dependencies without changing the student's public manifest."""
    from .manifest import HERE

    return {
        name: hashlib.sha256((HERE / name).read_text(encoding="utf8").encode()).hexdigest()
        for name in ("normuon.py", "kickstart.py", "live.py")
    }


def clocks(learner, micro):
    state = learner.controller.state_dict()
    version = state["completed"]
    if hasattr(learner, "ema5m"):
        from .normuon import Hybrid

        steps = learner.optimizer_steps_at(version, ROWS)
        opt = learner.optimizer
        lr = learner.rate_for_update(version)
        if (
            learner.version != version
            or learner.kickstart
            or learner.warmed
            or micro != 512
            or type(opt) is not Hybrid
            or len(opt.param_groups) != 2
            or any(g["lr"] != lr for g in opt.param_groups)
            or opt.param_groups[0]["eps"] != 1e-5
            or opt.param_groups[1].get("beta") != 0.8
            or not opt.param_groups[1].get("rms_matched")
            or state["controller"]["microbatches"] * micro != version * 2 * ROWS
            or any(opt.state.get(p, {}).get("step", 0) != steps for p in learner.model.parameters())
        ):
            raise ValueError("Invalid scratch clock")
        return dict(
            version=version,
            policy_updates=version,
            warmups=0,
            optimizer_steps=steps,
            lr=lr,
            normuon_lr=lr,
            aux_ramp=min(1, version / 64),
        )
    if getattr(learner, "kickstart", False):
        budget = learner.version
        lr = 1e-5 + 4e-5 * min(1, max(0, version - 1) / 63)
        critic = set(learner.model.critic.parameters())
        opt = learner.optimizer
        if (
            learner.warmed != min(2, budget)
            or state["controller"]["microbatches"] * micro != version * 2 * ROWS
            or any(g["lr"] != lr * g.get("lr_scale", 1) for g in opt.param_groups)
        ):
            raise ValueError("Invalid kickstart clock")
        for p in learner.model.parameters():
            expected = (budget if p in critic else version) * 24
            if int(opt.state.get(p, {}).get("step", 0)) != expected:
                raise ValueError("Incomplete optimizer clock")
        return dict(
            version=budget,
            policy_updates=version,
            warmups=learner.warmed,
            optimizer_steps=budget * 24,
            lr=lr,
            aux_ramp=min(1, version / 64),
        )
    lr = 1e-5 + 4e-5 * min(1, (version - 1) / 63)
    steps = {int(s["step"]) for s in learner.optimizer.state.values()}
    if (
        version <= 0
        or version % 64
        or steps != {version * 24}
        or state["controller"]["microbatches"] * micro != version * 2 * ROWS
        or any(g["lr"] != lr * g.get("lr_scale", 1) for g in learner.optimizer.param_groups)
    ):
        raise ValueError("Incomplete publication clock")
    return dict(version=version, optimizer_steps=version * 24, lr=lr, aux_ramp=min(1, version / 64))


def components(learner, ema):
    state = dict(
        raw=learner.model.state_dict(),
        optimizer=learner.optimizer.state_dict(),
        controller=learner.controller.state_dict(),
        ema=ema,
    )
    if hasattr(learner, "ema5m"):
        state["ema5m"] = learner.ema5m
    return state


def publish(folder, shape, micro, learner, ema, groups):
    import torch
    from .manifest import manifest_hash, execution_fingerprint
    from .native_actor import DLL

    started = perf_counter()
    clock = clocks(learner, micro)
    version = clock["version"]
    if (
        not shape
        or groups.bank.generation != version
        or set(groups.streams) != set(range(24 if version else 0))
    ):
        raise ValueError("Wrong publication generation")
    path = folder / f"v{version}.pt"
    receipt = path.with_suffix(".json")
    if path.exists() or receipt.exists():
        raise FileExistsError(path)
    state = components(learner, ema)
    hashes = {k: state_fingerprint(v) for k, v in state.items()}
    contract = dict(
        schema=15,
        format=1,
        training_sources=training_sources(),
        optimizer=getattr(learner, "kind", "adam"),
        kickstart=getattr(learner, "kickstart", False),
        shape=list(shape),
        micro=micro,
        manifest=manifest_hash(),
        execution_fingerprint=execution_fingerprint(),
        bundle=bundle.SIGNATURE,
        native=digest(DLL),
        clock=clock,
        hashes=hashes,
    )
    if hasattr(learner, "ema5m"):
        if isinstance(groups.bank, FreshBank) != (learner.practice_lanes == 0):
            raise ValueError("Inconsistent practice bank")
        contract["scratch"] = scratch_geometry(learner, version, learner.practice_lanes)
    if getattr(learner, "fading", None) is not None:
        contract["fading"] = learner.fading.contract(clock)
    # Normalize lane tuples just as the save adapter's JSON replay protocol does.
    streams = json.dumps(groups.streams, allow_nan=False, separators=(",", ":"))
    bank = json.dumps(groups.bank.checkpoint(), allow_nan=False, separators=(",", ":"))
    payload = dict(state, contract=contract, streams=streams, bank=bank, rng=torch.get_rng_state())
    temp = path.with_suffix(".partial")
    with temp.open("xb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    temp.rename(path)
    result = dict(
        contract=contract,
        sha256=digest(path),
        bytes=path.stat().st_size,
        seconds=perf_counter() - started,
    )
    write_json(receipt, result)
    pins = learner.fading.keep if getattr(learner, "fading", None) else (0, 51)
    if (contract["kickstart"] and version in pins) or (
        "scratch" in contract and version in (0, 256, 512)
    ):
        path.with_suffix(".pin").touch(exist_ok=False)
    write_json(folder / "latest.json", dict(version=version, receipt=digest(receipt)))
    return result


# Explicit prior execution fingerprints verified compatible for resume across
# compatible changes (identical manifest, bundle, native DLL, model and optimizer state).
COMPATIBLE_RESUME_EXECUTION_FINGERPRINTS = frozenset(
    {
        # Original SCRATCH-01 and pre-promotion tracked runtime.
        "0e06f125b960c7fd553b66b7e744f16f9f60e1b474490ed52c25faca41b349f4",
        # KICK-01 before the opt-in entropy ablation. Default loss and state are unchanged.
        "7e99f63f6f95d5988d20a2641bb13df52d347d11cff2dfaae1b23d655cceb655",
        # v512 predates standalone EMA archive thinning. Full checkpoint content is unchanged.
        "bab4a2afcaf53c397e07280928ed7992e193c7479e025503bbb3023c1dd59671",
        # 3fe5d028 -> c960c647: forward temperature on synchronous post-warmup/post-drain collect.
        "f3c8f006f8fb7e6dd842d8830eeb0c306ea676b6eaf6cb041225e7e96e76b095",
        # Pre-optimization HEAD prior to native route odds, staging, forest and learner speedups.
        "c35a1adbb8b64c4fc7effc07a12ff8ba2b5fc019301ba96e94223dc410241257",
    }
)
COMPATIBLE_RESUME_NATIVE_DIGESTS = frozenset(
    {
        # Prior ABI 1 AVX-512 BF16 actor DLL used by v512 before kernel optimization.
        "cec653f3f5242350e0608e7c923ac2eda7612b086d19e4350e2c480016dda61a",
    }
)


# This receipt binds the entire original source map, checkpoint, and all component hashes.
SCRATCH_V512_RECEIPT = "e86fca114ace093b09d5980eebae23da296e3a2f13d4d8fbcc0a9073fe733fac"
PRE_PROMOTION_LIVE = "af6f572aeda99e174de0ad555a5f223abe6f76b3ad754f5e5901bb964bde2a09"
PRE_GAPV9_SOURCES = {
    "kickstart.py": "053df91353eb8c0cce933e2a8667d8d0f77af6717e578a9a222549b59b39a661",
    "live.py": "bca85a74ee9160de1e22a19a3fbda1cfb73ed67ce31b96eb5539521873fca20f",
}
PRE_GAPV10_SOURCES = {
    "kickstart.py": "45989a65ab514dc6a2896bacce4f792890007f0f82ed3f63ea83d4d553445a88",
    "live.py": "44bea75e3040ab806615fa73654e30e179b8ba56d4380263ef03cf6272bb4ca0",
}


def compatible_sources(contract, receipt, scratch):
    current = training_sources()
    if scratch:
        allowed = (
            current,
            {**current, **PRE_GAPV9_SOURCES},
            {**current, **PRE_GAPV10_SOURCES},
        )
        return receipt == SCRATCH_V512_RECEIPT or (
            "scratch" in contract and contract.get("training_sources") in allowed
        )
    previous = {**current, "live.py": PRE_PROMOTION_LIVE}
    return "scratch" not in contract and contract.get("training_sources") in (current, previous)


def scratch_geometry(learner, version, lanes):
    rows = learner.rows_for_update(version)
    settings = dict(shuffle_chunk=learner.shuffle_chunk, effective_rows=rows, practice_lanes=lanes)
    if rows != learner.effective_rows:
        settings.update(initial_rows=learner.effective_rows, switch_after=learner.BATCH_BOUNDARY)
    return settings


def restore_scratch_bank(folder, learner, contract, state, streams, version):
    from schema14_curriculum import Bank
    from .live import scratch_protocol

    # Format 1 in the original experiment predates the explicit scratch section.
    settings = contract.get("scratch", dict(shuffle_chunk=8, effective_rows=4096, practice_lanes=0))
    lanes = settings["practice_lanes"]
    if settings != scratch_geometry(learner, version, lanes):
        raise ValueError("Incompatible scratch geometry")
    protocol = scratch_protocol(learner.effective_rows, lanes)
    path = folder / "protocol.json"
    if not path.is_file():
        raise ValueError("Missing SCRATCH-01 protocol")
    original = json.loads(path.read_bytes())
    if lanes == 6 and original == dict(protocol, practice_lanes=0):
        original = json.loads((folder / "protocol-practice.json").read_bytes())
    if original != protocol:
        raise ValueError("Incompatible scratch protocol")
    if any(("practice" in stream) != bool(lanes) for stream in streams.values()):
        raise ValueError("Inconsistent practice streams")
    if lanes == 0:
        bank = FreshBank(state, version)
        # No historic tickets exist. Start the new bank at the same generation,
        # retaining all in-flight fresh games and their per-lane RNGs.
        return Bank(None, version) if learner.practice_lanes else bank
    if learner.practice_lanes != 6:
        raise ValueError("Cannot discard an active curriculum")
    return Bank(state, version)


# Last scratch executable before the rate schedule. Its clock is valid through v3072.
PRE_SCRATCH02_EXECUTION = "dd9ab7876a6233ac7c101f7cdd9d1b722cee09140ec067790863fe066e77d7ba"
PRE_SCRATCH03_EXECUTION = "b01252bc98d719dd77783923e37f8e78c3e9cdee315ca461f6cf616750fb91bc"
PRE_SCRATCH04_EXECUTION = "c858f2bcd5453acfbbb54e46b4a32947e4ef5ff7df9ccb92eecf0db3b0642b9b"
PRE_SCRATCH05_EXECUTION = "90f6400d0f8614636e3f9c4437b52a98cebdef018842101ed6d003405a5ce966"
PRE_REPLAY_EXECUTION = "fbdd9210c2208d0bfecc2807415d6b283c151f410a3318d50f9dd0c414ff739c"
PRE_GAPV10_EXECUTION = "ccbde26b90f7102474ac66e3155c82515dfbd1e0591edcb23f7d33f27254e577"


def restore(folder, shape, micro, learner, ema):
    import torch
    from schema14_curriculum import Bank
    from .manifest import manifest_hash, execution_fingerprint
    from .native_actor import DLL

    started = perf_counter()
    latest = json.loads((folder / "latest.json").read_bytes())
    version = latest["version"]
    live = getattr(learner, "kickstart", False)
    scratch = hasattr(learner, "ema5m")
    if (
        type(version) is not int
        or version < 0
        or (not (live or scratch) and (not version or version % 64))
    ):
        raise ValueError("Invalid publication version")
    path = folder / f"v{version}.pt"
    receipt = path.with_suffix(".json")
    if digest(receipt) != latest["receipt"]:
        raise ValueError("Invalid receipt")
    info = json.loads(receipt.read_bytes())
    if digest(path) != info["sha256"]:
        raise ValueError("Invalid checkpoint digest")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    contract = payload["contract"]
    allowed_execution = {execution_fingerprint()} | COMPATIBLE_RESUME_EXECUTION_FINGERPRINTS
    if scratch and version <= 3072:
        allowed_execution.add(PRE_SCRATCH02_EXECUTION)
    if scratch and version <= 4608:
        allowed_execution.add(PRE_SCRATCH03_EXECUTION)
    if scratch and version <= 6144:
        allowed_execution.add(PRE_SCRATCH04_EXECUTION)
    if scratch and version <= 7168:
        allowed_execution.add(PRE_SCRATCH05_EXECUTION)
    if scratch and version <= 7191:
        allowed_execution.add(PRE_REPLAY_EXECUTION)
    if scratch and version <= 8192:
        allowed_execution.add(PRE_GAPV10_EXECUTION)
    if (
        contract != info["contract"]
        or not compatible_sources(contract, latest["receipt"], scratch)
        or contract.get("optimizer", "adam") != getattr(learner, "kind", "adam")
        or contract.get("kickstart", False) != live
        or contract["schema"] != 15
        or contract["format"] != 1
        or contract["shape"] != list(shape)
        or contract["micro"] != micro
        or contract["manifest"] != manifest_hash()
        or contract.get("execution_fingerprint") not in allowed_execution
        or contract["bundle"] != bundle.SIGNATURE
        or contract["native"] not in ({digest(DLL)} | COMPATIBLE_RESUME_NATIVE_DIGESTS)
        or contract["clock"]["version"] != version
        or payload["ema"].keys() != ema.keys()
        or ("ema5m" in payload) != scratch
        or (scratch and payload["ema5m"].keys() != learner.ema5m.keys())
    ):
        raise ValueError("Incompatible checkpoint")
    arm = getattr(learner, "fading", None)
    if contract.get("fading") != (arm.contract(contract["clock"]) if arm else None):
        raise ValueError("Incompatible fading schedule, teacher, clock or calibration")
    learner.model.load_state_dict(payload["raw"], strict=True)
    learner.optimizer.load_state_dict(payload["optimizer"])
    learner.controller.load_state_dict(payload["controller"])
    if live:
        learner.warmed = contract["clock"]["warmups"]
    torch.set_rng_state(payload["rng"])
    for k, t in ema.items():
        t.copy_(payload["ema"][k])
    if scratch:
        for k, t in learner.ema5m.items():
            t.copy_(payload["ema5m"][k])
    hashes = {k: state_fingerprint(v) for k, v in components(learner, ema).items()}
    if hashes != contract["hashes"] or clocks(learner, micro) != contract["clock"]:
        raise ValueError("Restored tensors or clocks differ")
    streams = {int(k): v for k, v in json.loads(payload["streams"]).items()}
    if set(streams) != set(range(24 if version else 0)) or any(
        s["lane"] != i for i, s in streams.items()
    ):
        raise ValueError("Missing or reordered streams")
    state = json.loads(payload["bank"])
    bank = (
        restore_scratch_bank(folder, learner, contract, state, streams, version)
        if scratch
        else Bank(state, version)
    )
    return (
        bank,
        streams,
        dict(hashes=hashes, clock=contract["clock"], seconds=perf_counter() - started),
    )
