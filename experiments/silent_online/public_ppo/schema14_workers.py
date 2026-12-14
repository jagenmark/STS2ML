"""Private persistent actor groups. Only local child processes receive the pipe handles."""
from contextlib import ExitStack, contextmanager, nullcontext
import gc
import os
import hashlib
import multiprocessing as mp
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
import time
import traceback
import zlib

import numpy as np

from schema14_collect import Collector, FrozenBehavior, Prepared, _digest
from schema14_native import NativeActor, actor_layout
from schema14_packed import Encoder
from schema14_shard import FlatBatch, decode, decode_flat, encode


@contextmanager
def _mapping(size):
    block = SharedMemory(create=True, size=size)
    try:
        yield block
    finally:
        block.close()
        block.unlink()


@contextmanager
def _panel(behavior):
    actor = behavior.actor
    arrays = actor._trunk.panels + actor._policy.panels
    with _mapping(sum(a.nbytes for a in arrays)) as block:
        offset = 0
        for array in arrays:
            block.buf[offset:offset+array.nbytes] = memoryview(array).cast("B")
            offset += array.nbytes
        yield (block.name, offset, zlib.crc32(block.buf[:offset]), behavior.version,
               behavior.manifest, behavior.vocab_hash, actor._dll.schema14_abi_version())


@contextmanager
def _load(panel, dll, vocab_size, config, manifest, vocab_hash):
    name, size, crc, version, tag, digest, abi = panel
    if tag != manifest or digest != vocab_hash:
        raise ValueError("Incompatible actor publication")
    layout = actor_layout(vocab_size, config)
    block = SharedMemory(name=name)
    try:
        if size > block.size or zlib.crc32(block.buf[:size]) != crc:
            raise ValueError("Corrupt actor publication")
        states, offset = [], 0
        for shapes in layout:
            state = {}
            for key, shape in shapes.items():
                state[key] = np.ndarray(shape, np.float32, buffer=block.buf, offset=offset)
                state[key].flags.writeable = False
                offset += state[key].nbytes
            states.append(state)
        if offset != size:
            raise ValueError("Bad actor size")
        native = NativeActor.from_publication(dll, vocab_size, config, *states, abi)
        try:
            yield FrozenBehavior(native, version, tag, digest)
        finally:
            # Drop both borrowed tables before unmapping, even on cancellation.
            native._trunk = native._policy = None
    finally:
        block.close()


class _NativeQueue:
    """Overlap a single FP32 DLL call with decoding the next sibling response."""

    def __init__(self):
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=1)

    def start(self, actor, menu):
        return None if menu.forced is not None else self.pool.submit(actor._score_encoded, menu.batch)

    def finish(self, menus):
        return [m.forced if future is None else future.result() for _, m, future in menus]

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def _interleaved(lanes, count, behavior, encoder, cancel, queue=None):
    """Issue one command per host. Never let response timing reorder the practice pool."""
    pending = {i: lane.pending_collection(count, behavior, encoder=encoder, cancel=cancel,
                                          deferred=queue is not None)
               for i, lane in lanes.items()}
    sent = dict.fromkeys(lanes, 0)
    ready = []

    def flush():
        if ready:
            logits = queue.finish(ready)
            for (i, _, _), scores in zip(ready, logits, strict=True):
                if pending[i].send(scores) is not None:
                    raise RuntimeError("Expected one ordinary dispatch")
            ready.clear()

    def schedule(i, event):
        if queue is not None:
            if not isinstance(event, Prepared):
                raise RuntimeError("Expected a validated public menu")
            token = queue.start(behavior.actor, event)
            if isinstance(queue, _NativeQueue):
                flush()  # Send the previous action as soon as the DLL is busy again.
            ready.append((i, event, token))
        elif event is not None:
            raise RuntimeError("Expected one ordinary dispatch")
        sent[i] += 1

    try:
        for _ in range(count):
            for i, stream in pending.items():
                if sent[i] == count:
                    continue
                event = next(stream)
                if event == "restore":
                    flush()
                    for _ in range(12):
                        for j in pending:
                            if i != j and sent[j] < count:
                                schedule(j, next(pending[j]))
                        flush()
                    event = next(stream)
                schedule(i, event)
            flush()
    finally:
        # In particular, never unmap a borrowed panel while native code is using it.
        if isinstance(queue, _NativeQueue):
            queue.close()

    # Finish sibling outcomes before snapshotting the shared ticket pool.
    finished = {i: next(stream) for i, stream in pending.items()}
    for i, lane in lanes.items():
        rows = finished.pop(i)
        if not rows or len(rows) != count:
            raise RuntimeError("Incomplete interleaved collection")
        yield i, rows, lane.checkpoint()


@contextmanager
def _bundle(payloads):
    """One mapping per worker. Preserve each lane's independent bounded stream."""
    sizes = tuple(map(len, payloads))
    with _mapping(sum(sizes)) as block:
        start = 0
        for data in payloads:
            block.buf[start:start + len(data)] = data
            start += len(data)
        yield block.name, sizes, zlib.crc32(block.buf[:start])


def _receive(conn, item, seq, indices, behavior, count, *, flat=False):
    tag, name, sizes, crc = item
    if (tag != seq or type(sizes) is not tuple or len(sizes) != len(indices)
            or any(type(n) is not int or not 0 < n <= 256 * 1024**2 for n in sizes)):
        raise ValueError("Unexpected actor shard")
    block = SharedMemory(name=name)
    try:
        size = sum(sizes)
        if size > block.size or zlib.crc32(block.buf[:size]) != crc:
            raise ValueError("Corrupt actor shard")
        # This reader holds an independent handle until every lane is decoded.
        conn.send(seq)
        start = 0
        result = []
        for i, n in zip(indices, sizes, strict=True):
            with block.buf[start:start+n] as view:
                if flat:
                    shard, stream = decode_flat(view, i, behavior.version, behavior.manifest,
                                                verify_crc=False)
                    if len(shard) != count or stream["last_version"] != behavior.version:
                        raise ValueError("Mismatched actor shard")
                    result.append((i, shard, stream, n))
                else:
                    rows, stream = decode(view, i, behavior.version, behavior.manifest)
                    if (len(rows) != count or stream["last_version"] != behavior.version
                            or any(r.observation.lane != i or r.behavior_version != behavior.version
                                   for r in rows)):
                        raise ValueError("Mismatched actor shard")
                    result.append((i, rows, stream, n))
            start += n
        return result
    finally:
        block.close()


def _worker(conn, cancel, factory, indices, contract, manifest, dll, streams, profile=None, desktop=False):
    try:
        if os.name == "nt":
            try:
                import psutil
                psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if desktop else psutil.BELOW_NORMAL_PRIORITY_CLASS)
            except Exception:
                pass
        # Desktop groups start their hosts only after receiving a collection slot.
        first = None
        if desktop:
            first = conn.recv()
            if first is None:
                return
        # Most small objects die at each dispatch or shard handoff.
        gc.set_threshold(32768, *gc.get_threshold()[1:])
        vocab = contract["vocab"]
        if hashlib.sha256(dll.read_bytes()).hexdigest() != contract["dll"]:
            raise ValueError("Worker DLL mismatch")
        config = tuple(contract["shape"][key] for key in ("width", "heads", "layers", "ffn"))
        encoder = Encoder(vocab)
        if directory := os.getenv("STS2_S14_CPU"):
            from schema14_cpu import configure
            configure(encoder, vocab, directory, single=os.getenv("STS2_S14_SINGLE") == "1")
        if profile:
            import schema14_profile as timing
        digest = _digest(vocab)
        with ExitStack() as stack:
            lanes = {}
            from schema14_practice import LANES, OPENINGS, Practice, RULE
            from schema14_selection import Selection, SELECTOR
            selection = Selection() if os.environ.get("STS2_S14_SELECTOR") == SELECTOR else None
            queue = []
            enabled = os.environ.get("STS2_S14_PRACTICE") == RULE and any(i in LANES for i in indices)
            openings = os.getenv("STS2_S14_OPENINGS")
            if openings and (openings != OPENINGS or selection is None or os.getenv("STS2_S14_PRACTICE") != RULE):
                raise ValueError("Unknown or incompatible practice opening rule")
            if enabled and (bundle := os.getenv("STS2_S14_SAVE")):
                if selection is None or os.getenv("STS2_S14_RESTORE") != "1":
                    raise ValueError("Private map saves require the active selector and restore schedule")
                from functools import partial
                from schema14_save import SavedPractice, SaveCache
                factory = partial(factory, save_bundle=bundle)
                Practice = partial(SavedPractice, cache=SaveCache())
            for i in indices:
                env = factory()
                if hasattr(env, "close"):
                    stack.callback(env.close)
                lanes[i] = Collector(env, lane=i, seed=contract["seed"] + i, vocab=vocab,
                                     private_vocab=contract["private_vocab"], manifest=manifest,
                                     capture_private=contract["capture_private"])
                if enabled:
                    lanes[i].practice = Practice(lanes[i], queue, selection, openings=bool(openings))
                    lanes[i].overlap_restore = (i in LANES and os.getenv("STS2_S14_RESTORE") == "1")
                if streams:
                    lanes[i].restore(streams[i])
            while True:
                job, first = (conn.recv() if first is None else first), None
                if job is None:
                    return
                seq, panel, count = job
                received = time.perf_counter_ns() if profile else None
                with (_load(panel, dll, len(vocab), config, manifest, digest) as behavior,
                      (timing.worker(profile, seq, lanes, count, encoder, behavior)
                       if profile and timing.active(seq) else nullcontext()) as probe):
                    if selection:
                        selection.metrics.clear()
                    payloads = []
                    scoring = _NativeQueue() if os.getenv("STS2_S14_OVERLAP_NATIVE") == "1" else None
                    for i, rows, stream in _interleaved(lanes, count, behavior, encoder, cancel, scoring):
                        if lanes[i].practice:
                            stream["practice_counts"] = [lanes[i].practice.rows, lanes[i].practice.rejected]
                            if selection and lanes[i].practice.reserved:
                                stream["selection_metrics"] = dict(selection.metrics)
                        payloads.append(encode(rows, dict(stream, episodes=lanes[i].episodes)))
                        del rows
                    with _bundle(payloads) as descriptor:
                        payloads.clear()
                        if probe:
                            probe.data.update(received=received, sending=time.perf_counter_ns())
                        conn.send((seq, *descriptor))
                        if conn.recv() != seq:
                            return
                    del behavior
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        conn.send(traceback.format_exc())
    finally:
        conn.close()


class Workers:
    def __init__(self, pipeline, factory, groups, guard=None, *, desktop=False):
        self.desktop = desktop
        self.active_groups = min(4, groups) if desktop else groups
        self.pipeline = pipeline
        self.factory, self.groups, self.guard = factory, groups, guard
        self.ctx = mp.get_context("spawn")
        self.cancel = self.ctx.Event()
        self.processes = {}
        self.sequence = 0
        self.profile = None

    def __enter__(self):
        p = self.pipeline
        if directory := os.getenv("STS2_S14_PROFILE"):
            from schema14_profile import reserve
            self.profile = reserve(directory)
        lanes = p.contract["lanes"]
        if self.groups < 1 or lanes % self.groups:
            raise ValueError("Require equal nonempty actor groups")
        try:
            for j in range(self.groups):
                if self.guard:
                    self.guard()
                parent, child = self.ctx.Pipe()
                indices = tuple(range(j, lanes, self.groups))
                streams = {i: p.run.streams[i] for i in indices} if p.run.streams else {}
                proc = self.ctx.Process(target=_worker, args=(child, self.cancel, self.factory,
                                       indices, p.contract, p.manifest, p.dll, streams, self.profile, self.desktop))
                proc.start()
                child.close()
                self.processes[parent] = (proc, indices)
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *exc):
        self.cancel.set()
        for conn in self.processes:
            try:
                conn.send(None)
            except (OSError, EOFError):
                pass
            conn.close()
        for proc, _ in self.processes.values():
            proc.join()
            proc.close()

    def collect(self, behavior, count, on_lane):
        if callable(behavior):
            behavior = behavior()
        self.sequence += 1
        seq = self.sequence
        use_flat = self.pipeline.run.device.type == "cuda"
        batches, streams, total = {}, {}, 0
        receive, ready, probe = _receive, wait, None
        if self.profile:
            import schema14_profile as timing
            if timing.active(seq):
                probe = timing.Times(self.profile, seq, "parent", behavior.version, count)
                receive, ready = probe.receiver(_receive), probe.timed("wait", wait)
        with _panel(behavior) as panel:
            waiting = iter(self.processes)
            pending = {}

            def dispatch():
                while len(pending) < self.active_groups:
                    conn = next(waiting, None)
                    if conn is None:
                        return
                    pending[conn] = self.processes[conn][1]
                    conn.send((seq, panel, count))

            dispatch()
            deadline = time.monotonic() + 180
            while pending:
                if self.guard:
                    self.guard()
                if time.monotonic() > deadline:
                    raise TimeoutError("Actor group stopped progressing")
                for conn in ready(list(pending), timeout=.5):
                    item = conn.recv()
                    if isinstance(item, str):
                        raise RuntimeError(item)
                    lanes = receive(conn, item, seq, pending.pop(conn), behavior, count, flat=use_flat)
                    for i, rows, stream, size in lanes:
                        batches[i], streams[i] = rows, stream
                        total += size
                        if on_lane:
                            on_lane(i)
                    dispatch()
                    deadline = time.monotonic() + 180
        if probe:
            probe.finish()
        ordered = [batches[i] for i in sorted(batches)]
        if use_flat:
            return FlatBatch(ordered), streams, total
        return [r for lane_rows in ordered for r in lane_rows], streams, total
