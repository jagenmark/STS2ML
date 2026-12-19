"""Private persistent actor groups. Only local child processes receive the pipe handles."""
from contextlib import ExitStack, contextmanager, nullcontext
import gc
from functools import lru_cache
import os
import hashlib
import importlib.util
import multiprocessing as mp
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import sysconfig
import time
import traceback
import zlib

import numpy as np

from schema14_collect import Collector, FrozenBehavior, Prepared, _digest
from schema14_native import NativeActor, actor_layout, MODE_ABIS, publication_layout, checked_bf16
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
    layout = actor_layout(vocab_size, config, abi in MODE_ABIS)
    block = SharedMemory(name=name)
    try:
        if size > block.size or zlib.crc32(block.buf[:size]) != crc:
            raise ValueError("Corrupt actor publication")
        states, offset = [], 0
        for shapes in layout:
            state = {}
            for key, shape in shapes.items():
                shape, dtype = publication_layout(key, shape, abi)
                state[key] = np.ndarray(shape, dtype, buffer=block.buf, offset=offset)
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


def overlap_source():
    code = (Path(__file__).with_name("schema14_overlap.pyx").read_bytes() + b"\n" +
            Path(__file__).with_name("schema14_rowcache.py").read_bytes())
    return "_schema14_overlap_" + hashlib.sha256(code).hexdigest()[:16], code


@lru_cache(maxsize=1)
def overlap_extension():
    name, _ = overlap_source()
    folder = Path(__file__).resolve().parents[3] / "artifacts/schema14-wire-py311"
    target = folder / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    if not target.is_file():
        raise FileNotFoundError(target)
    spec = importlib.util.spec_from_file_location(name, target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _NativeQueue:
    """Overlap a single native DLL call with decoding the next sibling response."""

    def __init__(self, actor=None):
        if actor is not None:
            scorer = overlap_extension().Scorer(actor)
            self.start, self.finish, self.close = scorer.start, scorer.finish, scorer.close
            return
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
    # Each suspended generator still owns its row list at the final yield.
    # Close it now so a consumed lane can die before encoding its siblings.
    for stream in pending.values():
        stream.close()
    for i, lane in lanes.items():
        rows = finished.pop(i)
        if not rows or len(rows) != count:
            raise RuntimeError("Incomplete interleaved collection")
        yield i, rows, lane.checkpoint()
        del rows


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


def _receive(conn, item, seq, indices, behavior, count, *, flat=False, timing=None):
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
        if timing is not None:
            timing["decode_start_ns"] = time.perf_counter_ns()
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
        if timing is not None:
            timing["decode_end_ns"] = time.perf_counter_ns()
        return result
    finally:
        block.close()


def _release_idle_pages(lanes):
    """Only trim our own idle Windows group, after its mappings are released."""
    if os.name != "nt":
        return
    import ctypes
    # A queued group can start before this group sees low headroom. Release
    # pages on every desktop handoff, before the next wave or learner peaks.
    trim = ctypes.windll.psapi.EmptyWorkingSet
    # Retained Popen handles avoid PID lookup/reuse. No other desktop apps.
    for lane in lanes.values():
        proc = getattr(lane.env._host, "_proc", None)
        if proc is not None and getattr(proc, "_handle", None):
            trim(ctypes.c_void_p(int(proc._handle)))
    trim(ctypes.c_void_p(-1))


def _worker(conn, cancel, factory, indices, contract, manifest, dll, streams, profile=None, desktop=False,
            channel=None, acknowledge=False, bf16=False, aux234=False):
    original_thresholds = gc.get_threshold()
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
            if first is None or cancel.is_set():
                return
        # Most small objects die at each dispatch or shard handoff.
        grouped = os.getenv("STS2_S14_GROUP_CACHE") == "1"
        gc.set_threshold(1048576 if grouped else 32768, *original_thresholds[1:])
        vocab = contract["vocab"]
        if hashlib.sha256(dll.read_bytes()).hexdigest() != contract["dll"]:
            raise ValueError("Worker DLL mismatch")
        if bf16:
            dll = checked_bf16()
            if dll is None:
                raise RuntimeError("Worker lacks requested AVX-512 BF16")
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
            client = None
            if channel is not None:
                from schema14_gfx_queue import worker_channel
                client = stack.enter_context(worker_channel(channel, conn))
            from schema14_practice import LANES, OPENINGS, Practice, RULE
            from schema14_selection import Selection, SELECTOR
            selection = Selection() if os.environ.get("STS2_S14_SELECTOR") == SELECTOR else None
            queue = []
            enabled = os.environ.get("STS2_S14_PRACTICE") == RULE and any(i in LANES for i in indices)
            openings = os.getenv("STS2_S14_OPENINGS")
            bank = os.getenv("STS2_S14_BANK")
            if bank:
                from schema14_bank import VERSION, LANES, Report, bank_practice
                if bank == "silent-mix-v2":
                    from schema14_curriculum import VERSION, LANES, Report, bank_practice
                if bank != VERSION or not selection or not openings or not os.getenv("STS2_S14_SAVE"):
                    raise ValueError("Invalid shared practice configuration")
                enabled = True
                selection = Report()
                if os.getenv("STS2_S14_HUMAN") and indices[0] in LANES:
                    from schema14_human_pool import VERSION as human_version, RESET_VERSION, CHAIN_VERSION, live_pool, replacement_report
                    if bank != "silent-mix-v2" or os.environ["STS2_S14_HUMAN"] not in (human_version, RESET_VERSION, CHAIN_VERSION):
                        raise ValueError("Invalid human mix")
                    root = Path(__file__).resolve().parents[3] / "artifacts/human-decks"
                    reset = os.environ["STS2_S14_HUMAN"] in (RESET_VERSION, CHAIN_VERSION)
                    selection = replacement_report(live_pool(root, indices[0], reset=reset))
            if openings and (openings != OPENINGS or selection is None or os.getenv("STS2_S14_PRACTICE") != RULE):
                raise ValueError("Unknown or incompatible practice opening rule")
            if enabled and (bundle := os.getenv("STS2_S14_SAVE")):
                if selection is None or os.getenv("STS2_S14_RESTORE") != "1":
                    raise ValueError("Private map saves require the active selector and restore schedule")
                from functools import partial
                from schema14_save import SavedPractice, SaveCache
                factory = partial(factory, save_bundle=bundle)
                Practice = partial(bank_practice() if bank else SavedPractice, cache=SaveCache())
            for i in indices:
                if cancel.is_set():
                    return
                env = factory()
                if hasattr(env, "close"):
                    stack.callback(env.close)
                lanes[i] = Collector(env, lane=i, seed=contract["seed"] + i, vocab=vocab,
                                     private_vocab=contract["private_vocab"], manifest=manifest,
                                     capture_private=contract["capture_private"], aux234=aux234)
                if enabled:
                    lanes[i].practice = Practice(lanes[i], queue, selection, openings=bool(openings))
                    lanes[i].overlap_restore = (i in LANES and os.getenv("STS2_S14_RESTORE") == "1")
                if streams:
                    try:
                        lanes[i].restore(streams[i])
                    except ValueError as exc:
                        exc.add_note(f"Restoring Schema 14 lane {i}")
                        raise
            if acknowledge:
                conn.send(("restored", indices))
            while True:
                job, first = (conn.recv() if first is None else first), None
                if job is None or cancel.is_set():
                    return
                if bank:
                    if os.getenv("STS2_S14_HUMAN") == "human-mix-v3":
                        seq, panel, count, tickets, generation = job
                        selection.chain_generation = generation
                    else:
                        seq, panel, count, tickets = job
                    selection.reset_batch(tickets)
                else:
                    seq, panel, count = job
                received = time.perf_counter_ns() if profile else None
                with (_load(panel, dll, len(vocab), config, manifest, digest) as behavior,
                      (timing.worker(profile, seq, lanes, count, encoder, behavior)
                       if profile and timing.active(seq) else nullcontext()) as probe):
                    if selection:
                        selection.metrics.clear()
                    payloads = []
                    mode = os.getenv("STS2_S14_OVERLAP_NATIVE", "0")
                    if mode not in ("0", "1"):
                        raise ValueError("Invalid native overlap mode")
                    if client is not None:
                        if mode != "0":
                            raise ValueError("Select exactly one scoring queue")
                        scoring = client.begin(seq)
                    else:
                        scoring = _NativeQueue(behavior.actor) if mode == "1" else None
                    for i, rows, stream in _interleaved(lanes, count, behavior, encoder, cancel, scoring):
                        if aux234:
                            stream["aux234"] = lanes[i].take_aux()
                        if lanes[i].practice:
                            stream["practice_counts"] = [lanes[i].practice.rows, lanes[i].practice.rejected]
                            if selection and lanes[i].practice.reserved:
                                stream["selection_metrics"] = dict(selection.metrics)
                        if bank and i == indices[0]:
                            stream["bank_report"] = selection.export()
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
                if grouped:
                    # Reference counting still releases ordinary replies immediately.
                    # Scan cycles after the reader has acknowledged all three lanes.
                    gc.collect()
                if desktop:
                    _release_idle_pages(lanes)
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        # A failed parent may already have abandoned this publication.
        if not cancel.is_set():
            traceback.print_exc()
            conn.send(traceback.format_exc())
    finally:
        gc.set_threshold(*original_thresholds)
        conn.close()


class Workers:
    def __init__(self, pipeline, factory, groups, guard=None, *, desktop=False, broker=None):
        self.desktop = desktop
        if broker is not None and (groups != 8 or pipeline.contract["lanes"] != 24):
            raise ValueError("Device batch requires the phase 2 topology")
        self.broker, self.channels = broker, ExitStack()
        self.active_groups = min(4, groups) if desktop else groups
        self.pipeline = pipeline
        self.factory, self.groups, self.guard = factory, groups, guard
        self.ctx = mp.get_context("spawn")
        self.cancel = self.ctx.Event()
        self.processes = {}
        self.sequence = 0
        self.profile = None
        self.bank = None

    def __enter__(self):
        p = self.pipeline
        self.bank = None
        if os.getenv("STS2_S14_BANK"):
            from schema14_bank import VERSION, from_run
            if os.environ["STS2_S14_BANK"] == "silent-mix-v2":
                from schema14_curriculum import VERSION, from_run
            if os.environ["STS2_S14_BANK"] != VERSION or self.groups != 8 or p.contract["lanes"] != 24:
                raise ValueError("Unsupported practice bank topology")
            self.bank = from_run(p.run)
        elif getattr(p.run, "queues", {}).get("combat_bank") is not None:
            raise ValueError("Bank checkpoint requires shared practice")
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
                channel = self.broker.allocate(self.channels, parent) if self.broker is not None else None
                # Stage native resume so no weight dispatch can mask a restore failure.
                acknowledge = bool(streams) and not self.desktop and self.broker is None
                proc = self.ctx.Process(target=_worker, args=(child, self.cancel, self.factory,
                                       indices, p.contract, p.manifest, p.dll, streams, self.profile,
                                       self.desktop, channel, acknowledge, p.bf16, p.aux234))
                proc.start()
                child.close()
                self.processes[parent] = (proc, indices)
                if acknowledge:
                    deadline = time.monotonic() + 90
                    while not parent.poll(.5):
                        if self.guard:
                            self.guard()
                        if time.monotonic() >= deadline or not proc.is_alive():
                            raise RuntimeError(f"Missing restore confirmation for {indices}")
                    message = parent.recv()
                    if message != ("restored", indices):
                        raise RuntimeError(f"Restore failed for {indices}: {message}")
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
        self.channels.close()

    @contextmanager
    def _publishing(self, behavior):
        with _panel(behavior) as panel:
            try:
                yield panel
            except BaseException:
                # Tell queued desktop workers before their borrowed mapping goes away.
                self.cancel.set()
                raise

    def collect(self, behavior, count, on_lane):
        # A fresh record per collection. A subsequent prefetch must never
        # mutate the preceding receipt. No per-request clocks on desktop.
        self.collection_group_times = None
        timed = self.groups == 8 and not self.desktop and self.broker is None
        if timed:
            start_ns = time.perf_counter_ns()
            sent, responses = {}, []
            wait_ns = wait_calls = 0
        if callable(behavior):
            behavior = behavior()
        self.sequence += 1
        seq = self.sequence
        if self.broker is not None:
            self.broker.begin(seq, behavior.actor)
        use_flat = self.pipeline.run.device.type == "cuda"
        batches, streams, total = {}, {}, 0
        # These checks run in the collector, often during a different learner
        # update. Keep a separate minimum per collected batch.
        collection_min = {}
        plans = self.bank.plan() if self.bank is not None else None
        receive, ready, probe = _receive, wait, None
        if self.profile:
            import schema14_profile as timing
            if timing.active(seq):
                probe = timing.Times(self.profile, seq, "parent", behavior.version, count)
                receive, ready = probe.receiver(_receive), probe.timed("wait", wait)
        with self._publishing(behavior) as panel:
            waiting = iter(self.processes)
            pending = {}

            def dispatch():
                while len(pending) < self.active_groups:
                    conn = next(waiting, None)
                    if conn is None:
                        return
                    pending[conn] = self.processes[conn][1]
                    job = (seq, panel, count)
                    if plans is not None:
                        job += (plans.get(pending[conn][0], []),)
                        if os.getenv("STS2_S14_HUMAN") == "human-mix-v3":
                            job += (self.bank.generation,)
                    if timed:
                        sending = time.perf_counter_ns()
                    conn.send(job)
                    if timed:
                        sent[conn] = dict(group=pending[conn][0], send_start_ns=sending,
                                          send_end_ns=time.perf_counter_ns())

            slots = self.active_groups
            dispatch()
            deadline = time.monotonic() + 180
            check_at = 0.
            while pending:
                # Device requests are frequent. Recheck at 100 ms and per shard.
                if self.broker is None or time.monotonic() >= check_at:
                    if self.cancel.is_set():
                        raise RuntimeError("Collection cancelled")
                    if self.guard:
                        free = self.guard()
                        if isinstance(free, dict):
                            for key in ("ram", "commit", "disk"):
                                if key in free:
                                    collection_min[key] = min(collection_min.get(key, free[key]), free[key])
                    check_at = time.monotonic() + .1
                if time.monotonic() > deadline:
                    raise TimeoutError("Actor group stopped progressing")
                requests = []
                if timed:
                    waiting_ns = time.perf_counter_ns()
                available = ready(list(pending), timeout=.5)
                if timed:
                    # The whole returned set shares one observation. Its
                    # iteration order says nothing about worker finish times.
                    observed = time.perf_counter_ns()
                    wait_calls += 1
                    wait_ns += observed - waiting_ns
                for conn in available:
                    if timed:
                        reading = time.perf_counter_ns()
                    item = conn.recv()
                    if timed:
                        received = time.perf_counter_ns()
                    if isinstance(item, str):
                        raise RuntimeError(item)
                    if self.broker is not None and isinstance(item, tuple) and len(item) == 5:
                        requests.append((conn, item))
                        continue
                    check_at = 0.
                    stamp = None
                    if timed:
                        stamp = sent[conn]
                        stamp.update(wait_call=wait_calls, waited_ns=wait_ns,
                                     wait_start_ns=waiting_ns, ready_ns=observed,
                                     read_start_ns=reading, read_end_ns=received)
                        responses.append(stamp)
                    lanes = receive(conn, item, seq, pending.pop(conn), behavior, count,
                                    flat=use_flat, timing=stamp)
                    if timed:
                        stamp["processed_ns"] = time.perf_counter_ns()
                    for i, rows, stream, size in lanes:
                        batches[i], streams[i] = rows, stream
                        total += size
                        if on_lane:
                            on_lane(i)
                    dispatch()
                    deadline = time.monotonic() + 180
                if requests:
                    self.broker.serve(requests)
        if probe:
            probe.finish()
        if plans is not None:
            reports = {i: streams[i].pop("bank_report") for i in range(self.groups)}
            used = [key for report in reports.values() for key in report["used"]]
            self.bank.finish(reports, plans)
            self.pipeline.run.queues["combat_bank"] = self.bank.checkpoint()
            streams[0]["selection_metrics"].update(bank_distinct=len(set(used)), bank_entries=len(self.bank.items),
                                                  bank_bytes=self.bank.size())
        ordered = [batches[i] for i in sorted(batches)]
        self.collection_min_headroom_gib = collection_min
        batch = FlatBatch(ordered) if use_flat else [r for lane_rows in ordered for r in lane_rows]
        if timed:
            self.collection_group_times = dict(start_ns=start_ns, end_ns=time.perf_counter_ns(),
                                               slots=slots, sequence=seq, wait_ns=wait_ns,
                                               wait_calls=wait_calls, responses=responses)
        return batch, streams, total
