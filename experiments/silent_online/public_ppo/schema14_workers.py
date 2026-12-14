"""Private persistent actor groups. Only local child processes receive the pipe handles."""
from contextlib import ExitStack, contextmanager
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
from schema14_shard import encode, decode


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
    for _ in range(count):
        for stream in pending.values():
            if next(stream) is not None:
                raise RuntimeError("Lane finished before the requested boundary")
    for i, lane in lanes.items():
        rows = next(pending.pop(i))
        if not rows or len(rows) != count:
            raise RuntimeError("Incomplete interleaved collection")
        yield i, rows, lane.checkpoint()


def _worker(conn, cancel, factory, indices, contract, manifest, dll, streams):
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        vocab = contract["vocab"]
        if hashlib.sha256(dll.read_bytes()).hexdigest() != contract["dll"]:
            raise ValueError("Worker DLL mismatch")
        with torch.device("meta"):
            trunk = PublicTrunk(len(vocab), **contract["shape"])
            policy = PublicPolicy(trunk.width)
        encoder = Encoder(vocab)
        digest = _digest(vocab)
        with ExitStack() as stack:
            lanes = {}
            for i in indices:
                env = factory()
                if hasattr(env, "close"):
                    stack.callback(env.close)
                lanes[i] = Collector(env, lane=i, seed=contract["seed"] + i, vocab=vocab,
                                     private_vocab=contract["private_vocab"], manifest=manifest,
                                     capture_private=contract["capture_private"])
                if streams:
                    lanes[i].restore(streams[i])
            while True:
                job = conn.recv()
                if job is None:
                    return
                seq, panel, count = job
                with _load(panel, dll, trunk, policy, manifest, digest) as behavior:
                    for i, rows, stream in _interleaved(lanes, count, behavior, encoder, cancel):
                        data = encode(rows, stream)
                        del rows
                        with _mapping(len(data)) as block:
                            block.buf[:len(data)] = data
                            conn.send((seq, i, block.name, len(data), zlib.crc32(data)))
                            del data
                            if conn.recv() != (seq, i):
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

    def __enter__(self):
        p = self.pipeline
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
                                       indices, p.contract, p.manifest, p.dll, streams))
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
        self.sequence += 1
        seq = self.sequence
        batches, streams, total = {}, {}, 0
        with _panel(behavior) as panel:
            pending = {c: set(indices) for c, (_, indices) in self.processes.items()}
            for conn in pending:
                conn.send((seq, panel, count))
            deadline = time.monotonic() + 180
            while pending:
                if self.guard:
                    self.guard()
                if time.monotonic() > deadline:
                    raise TimeoutError("Actor group stopped progressing")
                for conn in wait(list(pending), timeout=.5):
                    item = conn.recv()
                    if isinstance(item, str):
                        raise RuntimeError(item)
                    tag, i, name, size, crc = item
                    if tag != seq or i not in pending[conn] or not 0 < size <= 256 * 1024**2:
                        raise ValueError("Unexpected actor shard")
                    block = SharedMemory(name=name)
                    try:
                        if size > block.size or zlib.crc32(block.buf[:size]) != crc:
                            raise ValueError("Corrupt actor shard")
                        # The reader now owns an open handle to this exact mapping.
                        # Acknowledge receipt so the worker can encode its next lane.
                        # Decode and validate before admitting the shard to training.
                        conn.send((seq, i))
                        rows, stream = decode(block.buf[:size], i, behavior.version, behavior.manifest)
                    finally:
                        block.close()
                    if (len(rows) != count or stream["last_version"] != behavior.version
                            or any(r.observation.lane != i or r.behavior_version != behavior.version
                                   for r in rows)):
                        raise ValueError("Mismatched actor shard")
                    batches[i], streams[i] = rows, stream
                    total += size
                    pending[conn].remove(i)
                    if not pending[conn]:
                        del pending[conn]
                    if on_lane:
                        on_lane(i)
                    deadline = time.monotonic() + 180
        return [r for i in sorted(batches) for r in batches[i]], streams, total
