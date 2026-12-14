"""Private persistent actor groups. Only local child processes receive the pipe handles."""
from contextlib import ExitStack, contextmanager, nullcontext
import os
import hashlib
import multiprocessing as mp
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
import time
import traceback
import zlib

import numpy as np
import torch

from schema14_collect import Collector, FrozenBehavior, _digest
from schema14_heads import PublicPolicy
from schema14_model import PublicTrunk
from schema14_native import NativeActor, _trunk_shapes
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
def _load(panel, dll, trunk, policy, manifest, vocab_hash):
    name, size, crc, version, tag, digest, abi = panel
    if tag != manifest or digest != vocab_hash:
        raise ValueError("Incompatible actor publication")
    shapes = _trunk_shapes(trunk.feature.num_embeddings, trunk.width, trunk.layers, trunk.ffn)
    layout = [("trunk." + k, shape) for k, shape in shapes.items()]
    layout.extend(("policy." + k, tuple(v.shape)) for k, v in policy.state_dict().items())
    block = SharedMemory(name=name)
    try:
        if size > block.size or zlib.crc32(block.buf[:size]) != crc:
            raise ValueError("Corrupt actor publication")
        state, offset = {}, 0
        for key, shape in layout:
            state[key] = np.ndarray(shape, np.float32, buffer=block.buf, offset=offset)
            state[key].flags.writeable = False
            offset += state[key].nbytes
        if offset != size:
            raise ValueError("Bad actor size")
        native = NativeActor(dll, trunk, policy, behavior=state, _published_abi=abi)
        try:
            yield FrozenBehavior(native, version, tag, digest)
        finally:
            # Drop both borrowed tables before unmapping, even on cancellation.
            native._trunk = native._policy = None
    finally:
        block.close()


def _interleaved(lanes, count, behavior, encoder, cancel):
    """Keep up to one command outstanding per host, using one inference thread."""
    pending = {i: lane.pending_collection(count, behavior, encoder=encoder, cancel=cancel)
               for i, lane in lanes.items()}
    # Only one reserved lane per worker. Hide prefix replay behind a
    # deterministic amount of other work, never racing replies for tickets.
    sent = dict.fromkeys(lanes, 0)
    def advance(i):
        if next(pending[i]) is not None:
            raise RuntimeError("Expected one ordinary dispatch")
        sent[i] += 1

    for _ in range(count):
        for i, stream in pending.items():
            if sent[i] == count:
                continue
            event = next(stream)
            if event == "restore":
                for _ in range(12):
                    for j in pending:
                        if i != j and sent[j] < count:
                            advance(j)
                advance(i)
            elif event is None:
                sent[i] += 1
            else:
                raise RuntimeError("Lane finished before the requested boundary")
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


def _worker(conn, cancel, factory, indices, contract, manifest, dll, streams, profile=None):
    try:
        if os.name == "nt":
            try:
                import psutil
                psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            except Exception:
                pass
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        vocab = contract["vocab"]
        if hashlib.sha256(dll.read_bytes()).hexdigest() != contract["dll"]:
            raise ValueError("Worker DLL mismatch")
        with torch.device("meta"):
            trunk = PublicTrunk(len(vocab), **contract["shape"])
            policy = PublicPolicy(trunk.width)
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
                job = conn.recv()
                if job is None:
                    return
                seq, panel, count = job
                received = time.perf_counter_ns() if profile else None
                with (_load(panel, dll, trunk, policy, manifest, digest) as behavior,
                      (timing.worker(profile, seq, lanes, count, encoder, behavior)
                       if profile and timing.active(seq) else nullcontext()) as probe):
                    if selection:
                        selection.metrics.clear()
                    payloads = []
                    for i, rows, stream in _interleaved(lanes, count, behavior, encoder, cancel):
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
    def __init__(self, pipeline, factory, groups, guard=None):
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
                                       indices, p.contract, p.manifest, p.dll, streams, self.profile))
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
            pending = {c: indices for c, (_, indices) in self.processes.items()}
            for conn in pending:
                conn.send((seq, panel, count))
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
                    deadline = time.monotonic() + 180
        if probe:
            probe.finish()
        ordered = [batches[i] for i in sorted(batches)]
        if use_flat:
            return FlatBatch(ordered), streams, total
        return [r for lane_rows in ordered for r in lane_rows], streams, total
