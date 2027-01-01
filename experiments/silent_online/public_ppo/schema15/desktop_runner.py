"""Low-RAM serial wave-collection desktop mode for Schema 15.

Preserves the exact 24-lane training contract, curriculum bank, KL panel
selection, checkpoint format, manifest_hash and execution_fingerprint while
bounding concurrent .NET hosts to 3 * active_groups (default 6 hosts instead
of 24), running collection and learning strictly serially (never overlapping),
applying BELOW_NORMAL priority to workers/hosts, and trimming GPU/Windows
working set after every update.
"""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, nullcontext
import ctypes
import gc
import multiprocessing as mp
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import shutil
import threading
from time import perf_counter, sleep
import zlib

import psutil

from .kickstart import LIVE, initialize
from .overlap_collect import PER_LANE, FreshBank, worker, bundle
from .overlap_runner import (
    GIB,
    ROOT,
    SHAPES,
    STOP,
    Rollout,
    archive_live_ema,
    configure_curriculum,
    free,
    freeze,
    isolated,
    publish,
    restore,
    safe,
    snapshot,
    state_fingerprint,
    successors,
    update,
    update_ema,
    verify_native_parity,
    write_json,
)

DESKTOP_RESTART = (4.8, 7.2, 15.0)
DESKTOP_OPERATING = (1.5, 0.8, 15.0)
DESKTOP_RECYCLE_PRIVATE = 5 * GIB
DESKTOP_HARD_PRIVATE = 13 * GIB // 2


def _is_reparse(path: Path) -> bool:
    try:
        st = os.lstat(path)
        return bool(getattr(st, "st_file_attributes", 0) & 0x400)
    except OSError:
        return True


def cleanup_wave_lanes(folder: Path, before: set[str]) -> int:
    """Delete finished `lane-*` temp directories created by an exited wave."""
    removed = 0
    try:
        entries = list(folder.iterdir())
    except OSError:
        return 0
    for entry in entries:
        if entry.name in before or not entry.name.startswith("lane-"):
            continue
        if _is_reparse(entry) or not entry.is_dir():
            continue
        try:
            shutil.rmtree(entry)
            removed += 1
        except OSError:
            pass
    return removed


def set_below_normal_priority(pid: int) -> None:
    """Lower process and child priority on Windows so foreground apps stay smooth."""
    if os.name != "nt":
        return
    try:
        proc = psutil.Process(pid)
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        for child in proc.children(recursive=True):
            try:
                child.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                pass
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        pass


def trim_windows_working_set() -> dict:
    """Decommit idle heap blocks and trim calling process working set on Windows."""
    proc = psutil.Process()
    before_rss = proc.memory_info().rss
    before_priv = getattr(proc.memory_info(), "private", before_rss)
    heap_ok = False
    ws_ok = False
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            # HeapOptimizeResources = 3, with HEAP_OPTIMIZE_RESOURCES_INFORMATION {Version=1, Flags=0}
            class _HeapOptInfo(ctypes.Structure):
                _fields_ = [("Version", ctypes.c_uint32), ("Flags", ctypes.c_uint32)]

            info = _HeapOptInfo(1, 0)
            heap_ok = bool(
                k32.HeapSetInformation(
                    None, 3, ctypes.byref(info), ctypes.sizeof(info)
                )
            )
        except Exception:
            heap_ok = False
        try:
            psapi = ctypes.windll.psapi
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ws_ok = bool(psapi.EmptyWorkingSet(handle))
        except Exception:
            ws_ok = False
    after_mi = proc.memory_info()
    return dict(
        rss_before=before_rss,
        rss_after=after_mi.rss,
        private_before=before_priv,
        private_after=getattr(after_mi, "private", after_mi.rss),
        heap_optimized=heap_ok,
        working_set_trimmed=ws_ok,
    )


def trim_desktop_memory(torch_mod=None) -> dict:
    """Release CUDA/ROCm cache, collect Python cycles, and trim Windows working set."""
    metrics = {}
    if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None:
        try:
            if torch_mod.cuda.is_available():
                from schema14_main import release_update_cache

                metrics.update(release_update_cache(torch_mod, desktop=True))
        except Exception:
            pass
    gc.collect()
    metrics["win32"] = trim_windows_working_set()
    return metrics


def desktop_restart_gate(folder: Path | None = None, timeout: float = 180.0):
    """Wait for 4 consecutive desktop-headroom samples, exiting promptly on STOP."""
    samples = []
    deadline = perf_counter() + timeout
    while True:
        isolated()
        if folder is not None and (folder / "STOP").exists():
            raise InterruptedError("Live training paused")
        reading = free()
        if safe(reading, DESKTOP_RESTART):
            samples.append(reading)
            if len(samples) == 4:
                return samples
        else:
            samples.clear()
        if perf_counter() >= deadline:
            raise RuntimeError(f"Desktop four-sample restart gate unavailable: {reading}")
        sleep(2)


class DesktopMonitor:
    """Resource guard with desktop RAM/commit limits while preserving 15 GiB disk floor."""

    def __init__(self, cancel, limits=DESKTOP_OPERATING, hard_private=DESKTOP_HARD_PRIVATE):
        self.cancel = cancel
        self.limits = limits
        self.hard_private = hard_private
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
        mi = self.process.memory_info()
        private = getattr(mi, "private", mi.rss)
        self.minimum = list(map(min, self.minimum, sample))
        self.peak = max(self.peak, private)
        self.samples += 1
        if not safe(sample, self.limits) or private >= self.hard_private:
            raise RuntimeError(
                f"Helmer desktop guard tripped: free={sample} private={private / GIB}"
            )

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

        alloc = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        resv = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
        return dict(
            min_ram_commit_disk_gib=self.minimum,
            peak_private_bytes=self.peak,
            peak_allocated=alloc,
            peak_reserved=resv,
            samples=self.samples,
        )


def _receive_wave(procs, monitor, timeout=360.0):
    pending = set(procs)
    deadline = perf_counter() + timeout
    while pending:
        monitor.check()
        if perf_counter() > deadline:
            raise TimeoutError("Desktop actor wave timeout")
        for conn in wait(pending, timeout=0.25):
            pending.remove(conn)
            result = conn.recv()
            if isinstance(result, str) and result != "ready":
                raise RuntimeError(result)
            yield conn, result


def _close_wave(procs, cancel=None):
    for conn in list(procs):
        try:
            conn.send(None)
        except (BrokenPipeError, EOFError, OSError):
            pass
        try:
            conn.close()
        except OSError:
            pass
    for _, proc in procs.values():
        proc.join(20)
        if proc.is_alive():
            proc.terminate()
            proc.join()
        proc.close()
    procs.clear()


class DesktopGroups:
    """Staggered wave collector keeping at most `3 * active_groups` hosts alive at once.

    Closes every wave before starting the next and leaves 0 hosts alive during
    learner updates so host memory and learner memory never overlap.
    """

    def __init__(
        self,
        folder,
        shape,
        monitor,
        bank,
        streams,
        frozen=None,
        *,
        active_groups: int = 2,
        worker_fn=worker,
    ):
        if active_groups not in (1, 2, 4):
            raise ValueError("active_groups must be 1, 2, or 4")
        self.folder = Path(folder)
        self.shape = shape
        self.monitor = monitor
        self.bank = bank
        self.streams = streams
        self.frozen = frozen
        self.fresh_only = isinstance(bank, FreshBank)
        self.active_groups = active_groups
        self.worker_fn = worker_fn
        self._active_procs = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._active_procs:
            self.monitor.cancel.set()
            _close_wave(self._active_procs, self.monitor.cancel)

    def _run_wave(self, wave, version, publication, plans, count, target, temperature, batch, reports, priorities, all_samples):
        ctx = mp.get_context("spawn")
        procs = {}
        self._active_procs = procs
        try:
            before_lanes = {
                e.name for e in self.folder.iterdir() if e.name.startswith("lane-")
            }
        except OSError:
            before_lanes = set()
        try:
            for i in wave:
                parent, child = ctx.Pipe()
                streams = {j: self.streams[j] for j in range(i, 24, 8)} if self.streams else {}
                proc = ctx.Process(
                    target=self.worker_fn,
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
                set_below_normal_priority(proc.pid)
                child.close()
                procs[parent] = (i, proc)

            for conn, msg in _receive_wave(procs, self.monitor):
                if msg != "ready":
                    raise ValueError("Incomplete desktop worker startup")
                _, proc = procs[conn]
                set_below_normal_priority(proc.pid)

            for conn, (group, _) in procs.items():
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

            wave_keys = set()
            for conn, (lanes, desc, report, metrics, counts, keys) in _receive_wave(procs, self.monitor):
                i = procs[conn][0]
                if set(lanes) != set(range(i, 24, 8)) or any(
                    len(r["choice"]) != count or r["stream"]["last_version"] != version
                    for r in lanes.values()
                ):
                    raise ValueError("Incomplete desktop actor group")
                batch.accept(desc)
                batch.lanes.update(lanes)
                batch.metrics.update(metrics)
                reports[i] = report
                for j in (0, 1):
                    batch.counts[j] += counts[j]
                    priorities[j].extend(keys[j])
                    for _, k in keys[j]:
                        wave_keys.add(k)

            for conn in procs:
                conn.send(wave_keys)
            for _, samples in _receive_wave(procs, self.monitor):
                all_samples.update(samples)
        finally:
            _close_wave(procs)
            self._active_procs = {}
            cleanup_wave_lanes(self.folder, before_lanes)

    def collect(self, version, actor, count, target, temperature=1.0):
        from schema14_workers import _panel

        started = perf_counter()
        batch = Rollout(version, count)
        plans = self.bank.plan()
        reports = {}
        priorities = [[], []]
        all_samples = {}
        try:
            with ExitStack() as stack:
                if self.shape:
                    block = SharedMemory(create=True, size=len(actor))
                    stack.callback(block.close)
                    block.buf[: len(actor)] = actor
                    publication = (block.name, len(actor), zlib.crc32(actor))
                else:
                    publication = stack.enter_context(_panel(actor))

                waves = [
                    list(range(start, 8, 1))[0 : self.active_groups]
                    for start in range(0, 8, self.active_groups)
                ]
                for wave in waves:
                    self.monitor.check()
                    self._run_wave(
                        wave,
                        version,
                        publication,
                        plans,
                        count,
                        target,
                        temperature,
                        batch,
                        reports,
                        priorities,
                        all_samples,
                    )

            requested = {
                key for bucket in priorities for _, key in sorted(bucket, reverse=True)[:128]
            }
            batch.samples = {k: all_samples[k] for k in requested if k in all_samples}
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
                self.monitor.failure = self.monitor.failure or exc
                self.monitor.cancel.set()
            batch.close()
            raise


def _clone_cpu_tensors(obj):
    from dataclasses import fields, replace
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().contiguous().clone()
    if isinstance(obj, tuple):
        return tuple(_clone_cpu_tensors(x) for x in obj)
    if hasattr(obj, "__dataclass_fields__"):
        return replace(obj, **{f.name: _clone_cpu_tensors(getattr(obj, f.name)) for f in fields(obj)})
    return obj


def desktop_stage(batch, learner, monitor, device, stage_dir: Path):
    """Stream microbatches through GPU for target_pass and spill CPU micros to NVMe.

    Bit-exact equivalent of mix.stage() that holds at most ONE PackedBatch (~10 MiB)
    in CPU RAM and GPU VRAM at a time, cutting total RAM + WDDM commit by ~4-5 GiB.
    """
    import numpy as np
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from . import mix
    from .block_transfer import Bounds, Transfers
    from .packed_batch import collate
    from .packed_learner import target_pass

    stage_dir.mkdir(parents=True, exist_ok=True)
    pool = Transfers(torch.device("cpu"), prefetch=False)
    predicted, micro_paths, order = [], [], []
    try:
        for idx, (ids, sl) in enumerate(mix.training_batches(batch, learner.version, pool, Bounds())):
            monitor.check()
            gpu_sl = sl.to(device)
            predicted.append(target_pass(learner.model, gpu_sl, temperature=learner.temperature))
            del gpu_sl
            mp_path = stage_dir / f"m{idx:03d}.pt"
            torch.save(_clone_cpu_tensors(sl), mp_path)
            del sl
            micro_paths.append(mp_path)
            order.append(ids)
        ids = np.concatenate(order)
        if batch.blocks or not np.array_equal(np.sort(ids), np.arange(mix.LANES * batch.count)):
            raise ValueError("Lost rollout rows")
        perm_cpu = torch.from_numpy(ids)
        perm_dev = perm_cpu.to(device)
        outputs = torch.cat(predicted)
        outputs = torch.empty_like(outputs).index_copy_(0, perm_dev, outputs)
        macro = batch.join("macro")
        cuts = [batch.lanes[i] for i in range(mix.LANES) if batch.lanes[i]["cut"] is not None]
        if cuts:
            private = tuple(
                pad_sequence(
                    [torch.from_numpy(r["private"][k, -1]).long() for r in cuts], batch_first=True
                )
                for k in range(2)
            )
            rows = [r["cut"] for r in cuts]
            packed = collate(rows, private=private)
            boot = target_pass(learner.model, packed.to(device), temperature=learner.temperature)
            outputs = torch.cat((outputs, boot))
            macro = np.concatenate((macro, [d.macro for d in rows]))
        return micro_paths, perm_cpu, outputs, torch.from_numpy(macro).to(device)
    finally:
        pool.close()


def desktop_update(batch, learner, ema, shape, micro, monitor, device="cuda", stage_root: Path | None = None):
    """Low-RAM + low-VRAM equivalent of overlap_runner.update() for fine scratch mode."""
    fine = getattr(learner, "shuffle_chunk", 512) == 8
    if not fine or not shape or getattr(learner, "fading", None) is not None:
        return update(batch, learner, ema, shape, micro, monitor, device=device)

    from dataclasses import replace
    import tempfile
    import numpy as np
    import torch
    from . import mix
    from .gpu_benchmark import storage_bytes
    from .packed_learner import importance_stats, targets

    start = perf_counter()
    version = learner.version
    warmup = learner.warming
    count = batch.count
    n = count * 24
    effective_rows = (
        learner.rows_for_update(version + 1)
        if hasattr(learner, "rows_for_update")
        else getattr(learner, "effective_rows", 8192)
    )
    if shape != SHAPES[1] or micro != 512 or count != PER_LANE:
        raise ValueError("Invalid fine shuffle geometry")
    if batch.version not in (version, version - 1) or count % (2 * micro) or n % effective_rows:
        raise ValueError("Unexpected lag or slice")
    if learner.kickstart and version <= 2 and batch.version != version:
        raise ValueError("Kickstart requires fresh synchronized behavior")

    fixed = freeze(batch, learner, None, device)
    scores = [fixed.score(learner.model, at_start=True)]
    learner.begin_update()
    stage_dir = Path(tempfile.mkdtemp(dir=stage_root, prefix="desktop-stage-"))
    try:
        micro_paths, perm_cpu, predicted, macro_all = desktop_stage(
            batch, learner, monitor, device, stage_dir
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
        sampled_start_log_ratio = float((predicted[:n, 0] - behavior).mean())
        staging = perf_counter() - start
        target_slices = tuple(labels.detach().cpu()[perm_cpu].split(mix.MICRO))
        del labels, predicted, macro_all, behavior, perm_cpu
        if device == "cuda":
            torch.cuda.empty_cache()

        schedule = mix.epochs(len(micro_paths), version, effective_rows)
        steps = 0
        group = effective_rows // micro
        for _ in range(2):
            for _k in range(0, len(micro_paths), group):
                monitor.check()
                step_ids = next(schedule)
                gpu_step = [
                    replace(
                        torch.load(micro_paths[i], map_location="cpu", weights_only=False),
                        targets=target_slices[i],
                    ).to(device)
                    for i in step_ids
                ]
                learner.step(gpu_step)
                del gpu_step
                steps += 1
            scores.append(fixed.score(learner.model))
            if device == "cuda":
                torch.cuda.empty_cache()
        del target_slices
    finally:
        if not _is_reparse(stage_dir) and stage_dir.is_dir():
            shutil.rmtree(stage_dir, ignore_errors=True)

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
        sampled_start_log_ratio=sampled_start_log_ratio,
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


def desktop_recycle(origin, version, private):
    return (
        version > origin
        and version % 64 == 0
        and (version - origin >= 256 or private >= DESKTOP_RECYCLE_PRIVATE)
    )


def run_desktop(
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
    desktop_groups=2,
):
    from schema14_curriculum import Bank
    from .manifest import manifest_hash, execution_fingerprint
    import torch
    from .packed_learner import Learner, ScratchLearner
    from .packed_model import PackedSchema15Model
    from .benchmark_control import ControlModel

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
    if desktop_groups not in (1, 2, 4):
        raise ValueError("desktop_groups must be 1, 2, or 4")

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
    monitor = DesktopMonitor(cancel)
    origin = 0
    evidence = dict(
        desktop=True,
        desktop_groups=desktop_groups,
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
                    print(
                        "Scratch desktop next update",
                        origin + 1,
                        evidence["next_update_lr"],
                        evidence["next_effective_rows"],
                        f"groups={desktop_groups}",
                        flush=True,
                    )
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

            evidence["restore_trim"] = trim_desktop_memory(torch)
            print(
                f"Starting desktop waves (groups={desktop_groups}, hosts={3 * desktop_groups})",
                shape,
                monitor.metrics(),
                flush=True,
            )
            with (
                fading.teacher(origin) if fading else nullcontext() as frozen,
                DesktopGroups(
                    folder,
                    shape,
                    monitor,
                    bank,
                    streams,
                    frozen,
                    active_groups=desktop_groups,
                ) as groups,
            ):
                if live and not resume:
                    publish(train, shape, micro, learner, ema, groups)
                if live and (folder / "STOP").exists():
                    reason = "stop"
                    return
                evidence["ready"] = perf_counter()
                evidence["restored_streams"] = len(streams)
                for age in range(1, updates + 1):
                    start = perf_counter()
                    version = learner.version
                    actor = snapshot(model, shape, version)
                    batch = groups.collect(version, actor, PER_LANE, 2 * micro, temperature)
                    if age == 1:
                        print("Initial desktop collection", batch.seconds, monitor.metrics(), flush=True)
                    episodes = (
                        [e for lane in batch.lanes.values() for e in lane["episodes"]]
                        if live
                        else []
                    )
                    try:
                        row = desktop_update(
                            batch, learner, ema, shape, micro, monitor, stage_root=folder
                        )
                        end = perf_counter()
                    except BaseException:
                        cancel.set()
                        batch.close()
                        raise
                    finally:
                        batch.close()

                    row["trim"] = trim_desktop_memory(torch)
                    monitor.check()
                    boundary = (version + 1) % 64 == 0 or (
                        fading is not None and version + 1 in fading.keep
                    )
                    stopping = live and (folder / "STOP").exists()
                    if boundary or (live and (stopping or age == updates or version == 1)):
                        evidence["publication"] = publish(train, shape, micro, learner, ema, groups)
                        trim_desktop_memory(torch)
                    row.update(
                        start_time=start,
                        elapsed=perf_counter() - start,
                        overlap=False,
                        desktop=True,
                        desktop_groups=desktop_groups,
                        private=getattr(monitor.process.memory_info(), "private", monitor.process.memory_info().rss),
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
                        f"desktop {row['version']} {row['elapsed']:.2f}s "
                        f"collect={row['collect_s']:.2f}s learn={row['learner_s']:.2f}s",
                        evidence["memory"],
                        flush=True,
                    )
                    if stopping:
                        reason = "stop"
                        break
                    if desktop_recycle(origin, version + 1, row["private"]):
                        reason = "recycle"
                        break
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
