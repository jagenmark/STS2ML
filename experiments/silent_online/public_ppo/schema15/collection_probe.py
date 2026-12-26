"""One opt-in Phase 4 audit. No training module or checkpoint format changes."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import cProfile
import ctypes
import gc
import json
import os
from time import perf_counter_ns as now, thread_time_ns
import tracemalloc
from unittest.mock import patch

import psutil

from . import overlap_collect as oc


# Index by Bank generation (zero-based). The learner consumes g-1 during g.
# Initial, two warmups, first policy overlap, then interleaved controls.
MODES = ("off",) * 5 + ("time", "sample", "time", "off", "time", "sample", "time", "off", "alloc")


def cycle_reader():
    """GetThreadTimes quantizes short calls. Weight its full-window CPU by scheduled cycles."""
    if os.name != "nt":
        return thread_time_ns
    api = ctypes.PyDLL("kernel32")
    query = api.QueryThreadCycleTime
    query.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64))
    counter = ctypes.c_uint64()
    pointer = ctypes.byref(counter)
    api.GetCurrentThread.restype = ctypes.c_void_p
    handle = api.GetCurrentThread()

    def read():
        if not query(handle, pointer):
            raise OSError("QueryThreadCycleTime")
        return counter.value

    return read


class Exclusive:
    """Assign every interval to its innermost scope. Never charge suspended generators."""

    def __init__(self, initial):
        self.wall, self.cycles, self.calls = Counter(), Counter(), Counter()
        self.read = cycle_reader()
        self.current = initial
        self.pending = None
        self.cpu_start = thread_time_ns()
        self.tick = self.read()
        self.start = self.last = now()

    def switch(self, key):
        previous = self.current
        stamp = now()
        tick = self.read()
        self.wall[previous] += stamp - self.last
        if self.pending is not None:
            self.pending[previous] += stamp - self.last
        self.cycles[previous] += tick - self.tick
        self.current, self.last, self.tick = key, stamp, tick
        return previous

    def wrap(self, fn, name):
        def measured(*args, **kwargs):
            self.calls[name] += 1
            prev = self.switch(name)
            try:
                return fn(*args, **kwargs)
            finally:
                self.switch(prev)

        return measured

    def finish(self):
        self.switch("finished")
        cpu = thread_time_ns() - self.cpu_start
        scale = cpu / sum(self.cycles.values())
        return dict(
            start_ns=self.start,
            end_ns=self.last,
            cpu_ns=cpu,
            self_ns=dict(self.wall),
            self_cpu_ns={k: c * scale for k, c in self.cycles.items()},
            calls=dict(self.calls),
        )


class Overlay:
    """Override a caller's module reference without mutating shared libraries."""

    def __init__(self, module, **overrides):
        self.module = module
        vars(self).update(overrides)

    def __getattr__(self, attr):
        return getattr(self.module, attr)


def replace(stack, obj, name, value):
    stack.enter_context(patch.object(obj, name, value))


def resumed(fn, clock, label):
    def instrument(*args, **kwargs):
        generator = fn(*args, **kwargs)
        step = clock.wrap(generator.send, label)
        message = None
        try:
            while True:
                try:
                    value = step(message)
                except StopIteration as done:
                    return done.value
                message = yield value
        finally:
            generator.close()

    return instrument


class Allocations:
    """Short isolated probes. Peak is high-water growth, net counts only survivors."""

    def __init__(self):
        self.samples = defaultdict(list)
        self.calls = Counter()

    def wrap(self, fn, name, every, offset):
        def sampled(*args, **kwargs):
            self.calls[name] += 1
            if self.calls[name] % every != offset or tracemalloc.is_tracing():
                return fn(*args, **kwargs)
            tracemalloc.start(1)
            try:
                result = fn(*args, **kwargs)
                net, peak = tracemalloc.get_traced_memory()
                blocks = len(tracemalloc.take_snapshot().traces)
            finally:
                tracemalloc.stop()
            self.samples[name].append((net, peak, blocks))
            return result

        return sampled


class AuditProfile:
    def __init__(self, stack, lanes, conn, path):
        self.path, self.conn, self.lanes = path, conn, lanes
        self.process = psutil.Process()
        self.hosts = [psutil.Process(c.env._host._proc.pid) for c in lanes.values()]
        self.search = next(iter(lanes.values())).facts.search
        self.group = min(lanes)
        self.stride = int(os.environ["S15_PROFILE_STRIDE"])
        self.index = -1
        self.hooks = ExitStack()
        stack.callback(self.hooks.close)

    def begin(self):
        self.index += 1
        self.mode = MODES[self.index]
        self.times, self.calls = Counter(), Counter()  # Scorer.close contract
        self.result = dict(mode=self.mode, group=self.group)
        if self.mode == "time":
            self.timed()
        else:
            # Off controls disable even the native scorer's diagnostic stopwatch.
            scorer = oc.Scorer
            replace(self.hooks, oc, "Scorer", lambda actor, profile: scorer(actor, None))
            if self.mode == "sample":
                self.sampled()
            elif self.mode == "alloc":
                self.allocations()

    def sampled(self):
        self.profiles = {k: cProfile.Profile() for k in ("combat", "other", "calc")}
        original = oc.project
        index = 0

        def project(state, *args, **kwargs):
            nonlocal index
            index += 1
            if (index + self.group) % self.stride:
                return original(state, *args, **kwargs)
            primary = self.profiles["combat" if state["decision"] == "combat_play" else "other"]
            after = self.profiles["calc"]
            dispatch = kwargs.pop("on_projected", None)

            def boundary():
                primary.disable()
                if dispatch:
                    dispatch()
                after.enable()

            primary.enable()
            try:
                return original(state, *args, **kwargs, on_projected=boundary)
            finally:
                after.disable()
                primary.disable()

        replace(self.hooks, oc, "project", project)

    def allocations(self):
        from schema14_aux_labels import Trace
        import schema14_collect
        from . import calc

        self.alloc = Allocations()
        original = oc.project
        index = 0

        def public(state, *args, **kwargs):
            nonlocal index
            index += 1
            if index % 128 != 3 or state["decision"] != "combat_play":
                return original(state, *args, **kwargs)
            dispatch = kwargs.pop("on_projected", None)

            def boundary():
                net, peak = tracemalloc.get_traced_memory()
                blocks = len(tracemalloc.take_snapshot().traces)
                tracemalloc.stop()
                self.alloc.samples["combat_projection"].append((net, peak, blocks))
                if dispatch:
                    dispatch()

            tracemalloc.start(1)
            try:
                return original(state, *args, **kwargs, on_projected=boundary)
            finally:
                tracemalloc.stop()

        replace(self.hooks, oc, "project", public)
        for owner, attr, name, every, offset in (
            (oc, "project", "project_with_calc", 128, 1),
            (calc, "calculate_combat", "combat_calc", 128, 13),
            (oc.FastRows, "snapshot", "snapshot", 128, 27),
            (oc.FastRows, "annotated", "annotate", 512, 61),
            (oc.Staged, "accelerated", "pack", 128, 19),
            (oc.ForestBlock, "__init__", "forest_1024", 12, 4),
            (oc.Shards, "add", "shard_1024", 12, 6),
            (schema14_collect, "_sample", "sample", 128, 43),
            (Trace, "before", "trace_before", 128, 51),
            (oc.Lane, "_publish", "frame", 128, 71),
        ):
            replace(
                self.hooks, owner, attr, self.alloc.wrap(getattr(owner, attr), name, every, offset)
            )

    def timed(self):
        from schema14_aux_labels import Trace
        import schema14_collect
        import schema14_aux_wire
        from . import calc, calc_combat, packed_forest

        hooks = self.hooks
        self.clock = clock = Exclusive("setup_tail")
        self.before = (self.search.hits, self.search.fallback)
        self.host_start = self.host_cpu()
        self.proc_start = sum(self.process.cpu_times()[:2])
        self.counts = counts = Counter()

        def hook(owner, method, name):
            replace(hooks, owner, method, clock.wrap(getattr(owner, method), name))

        def instrument_host(h):
            command = "other"
            send, read = clock.wrap(h._send, "send"), h._read

            def request(payload):
                nonlocal command
                command = payload.get("action") or payload["cmd"]
                return send(payload)

            def reply():
                return clock.wrap(read, "pipe_" + command)()

            replace(hooks, h, "_send", request)
            hook(h, "_receive", "receive")
            replace(hooks, h, "_read", reply)
            hook(h._wire, "choice", "decode")

        for lane in self.lanes.values():
            instrument_host(lane.env._host)
        for method in ("before", "raw", "after", "finish"):
            hook(Trace, method, "aux_" + method)
        for cls in {type(lane.practice) for lane in self.lanes.values()}:
            for method in ("transition", "take", "start", "capture_map"):
                hook(cls, method, "practice_" + method)
        for owner, method, key in (
            (oc.Student, "_reset", "reset"),
            (oc.Student, "_observe", "observe"),
            (oc.Student, "checkpoint", "checkpoint"),
            (oc.Lane, "_publish", "frame"),
            (schema14_collect, "_sample", "sample"),
            (schema14_aux_wire, "pack_targets", "aux_pack"),
            (schema14_aux_wire, "take_targets", "aux_take"),
            (oc, "sleep", "poll_sleep"),
            (oc.Staged, "accelerated", "pack"),
            (oc.kernels(), "prepare_actor", "pack_native"),
            (calc, "calculate_combat", "combat_loop"),
            (oc.FastRows, "predict_all", "forecast"),
            (oc.FastRows, "snapshot", "snapshot"),
            (calc, "snapshot", "snapshot_full"),
            (oc.FastRows, "operation", "variant"),
            (calc, "operation", "variant_build"),
            (oc.FastRows, "annotated", "annotate"),
            (oc.FastRows, "outcome", "outcome"),
            (calc, "end_projection", "end_projection"),
            (calc_combat, "additive_dp", "additive"),
            (type(self.search), "__call__", "group_search"),
            (self.search, "solve", "solve_native"),
            (calc_combat, "coupled_search", "fallback"),
            (oc.PublicForest, "__init__", "public_forest"),
            (oc.kernels(), "forest", "forest_native"),
            (oc.kernels(), "forest_block", "forest_native"),
            (oc.Shards, "add", "shard_copy_rest"),
        ):
            hook(owner, method, key)

        # The fallback search calls play internally. Keep those resolutions
        # with the fallback, separate from direct menu evaluation.
        original_play = calc_combat.play
        direct = clock.wrap(original_play, "play")

        def play(*args, **kwargs):
            if clock.current == "fallback":
                counts["fallback_plays"] += 1
                return original_play(*args, **kwargs)
            return direct(*args, **kwargs)

        replace(hooks, calc_combat, "play", play)

        # If the subsequent wait still blocks, speeding up intervening work
        # may just lengthen that wait. Keep this sensitivity separate from self time.
        blocked = self.result["before_stall_ns"] = Counter()
        submit = clock.wrap(oc.ScoreQueue.submit, "submit")
        wait = oc.ScoreQueue.wait

        def score(queue, staged):
            scores = submit(queue, staged)
            clock.pending = Counter()
            return scores

        def drain(queue):
            if queue.pending is None:
                return wait(queue)
            prev = clock.switch("score_wait")
            work, clock.pending = clock.pending, None
            start = clock.last
            try:
                return wait(queue)
            finally:
                clock.switch(prev)
                clock.calls["score_wait"] += 1
                if clock.last - start >= 50_000:
                    clock.calls["score_stall"] += 1
                    blocked.update(work)

        replace(hooks, oc.ScoreQueue, "submit", score)
        replace(hooks, oc.ScoreQueue, "wait", drain)

        # Only the runnable parts of each generator own time. An early dispatch
        # can resume a second lane during the first lane's projection.
        for owner, attr, name in (
            (oc.Student, "pending_collection", "trajectory"),
            (oc.Lane, "pending_step", "transition"),
            (oc, "pipeline", "loop_other"),
        ):
            replace(hooks, owner, attr, resumed(getattr(owner, attr), clock, name))
        pipeline = oc.pipeline
        ready = clock.wrap(oc.readable, "ready")
        replace(hooks, oc, "pipeline", lambda *a, **kw: pipeline(*a, **kw, ready=ready))
        ends = self.result["last_menu_ns"] = {}
        offer = clock.wrap(oc.Panel.offer, "panel")

        def panel(panel, domain, key, decision, logits):
            if key[1] == oc.PER_LANE - 1:
                ends[key[0]] = now()
            return offer(panel, domain, key, decision, logits)

        replace(hooks, oc.Panel, "offer", panel)
        summary = clock.wrap(oc.summarize, "summary")

        def summarize(*args):
            value = summary(*args)
            clock.switch("private_tail")
            return value

        replace(hooks, oc, "summarize", summarize)

        original = oc.project

        def project(state, *args, **kwargs):
            dispatch = kwargs.pop("on_projected", None)
            combat = state["decision"] == "combat_play"
            key = "combat_projection" if combat else "other_projection"
            clock.calls[key] += 1
            prev = clock.switch(key)

            def boundary():
                clock.switch("loop_other")
                if dispatch:
                    dispatch()
                clock.switch("combat_post" if combat else "other_post")

            try:
                return original(state, *args, **kwargs, on_projected=boundary)
            finally:
                clock.switch(prev)

        replace(hooks, oc, "project", project)
        # ForestBlock and PublicForest use separate NumPy references.
        array = oc.np.array
        owner_array = clock.wrap(array, "owner_arrays")

        def as_array(*args, **kwargs):
            convert = owner_array if clock.current == "owner_loop" else array
            return convert(*args, **kwargs)

        replace(hooks, oc, "np", Overlay(oc.np, array=as_array))
        replace(
            hooks,
            packed_forest,
            "np",
            Overlay(
                packed_forest.np,
                array=clock.wrap(array, "public_arrays"),
                fromiter=clock.wrap(oc.np.fromiter, "public_arrays"),
            ),
        )
        init = clock.wrap(oc.ForestBlock.__init__, "owner_loop")
        assign = oc.ForestBlock.__setattr__

        def setattr_block(block, name, value):
            # PublicForest's last section scans two history roles per owner.
            if name in ("history", "hist"):
                clock.switch("history")
            assign(block, name, value)

        replace(hooks, oc.ForestBlock, "__setattr__", setattr_block)

        def forest(block, decisions):
            init(block, decisions)
            counts.update(
                blocks=1,
                live=block.live.size,
                history=block.hist.size,
                actions=block.act.size,
                records=block.tag_ids.size,
                owners=len(decisions),
                owner_bytes=sum(
                    getattr(block, k).nbytes
                    for k in "live hist act refs groups order routes scale bias lengths menus macro mode".split()
                ),
            )

        replace(hooks, oc.ForestBlock, "__init__", forest)
        replace(hooks, oc, "pickle", Overlay(oc.pickle, dumps=clock.wrap(oc.pickle.dumps, "dumps")))
        mapping = oc.SharedMemory
        create = clock.wrap(mapping, "mapping")
        replace(
            hooks,
            oc,
            "SharedMemory",
            lambda *a, **kw: (create if kw.get("create") else mapping)(*a, **kw),
        )
        original_crc = oc.zlib.crc32
        crc = clock.wrap(original_crc, "crc")
        replace(
            hooks,
            oc,
            "zlib",
            Overlay(
                oc.zlib,
                crc32=lambda data: (crc if clock.current == "shard_copy_rest" else original_crc)(
                    data
                ),
            ),
        )
        send = self.conn.send

        def gc_time(phase, info):
            if phase == "start":
                self.gc_start = now()
            else:
                self.times["gc"] += now() - self.gc_start

        gc.callbacks.append(gc_time)
        hooks.callback(gc.callbacks.remove, gc_time)

        def transmit(value):
            if "end_ns" in self.result:
                return send(value)
            self.result["send_start_ns"] = now()
            clock.wrap(send, "ipc")(value)
            self.result.update(clock.finish())
            self.result.update(
                host_cpu_s=self.host_cpu() - self.host_start,
                process_cpu_s=sum(self.process.cpu_times()[:2]) - self.proc_start,
                counts=counts,
                hits=self.search.hits - self.before[0],
                fallback=self.search.fallback - self.before[1],
                inference_ns=self.times["inference"],
            )

        replace(hooks, self.conn, "send", transmit)

    def host_cpu(self):
        return sum(sum(p.cpu_times()[:2]) for p in self.hosts)

    def finish(self, generation, rows, barrier):
        end = now()
        self.hooks.close()
        if generation != self.index:
            raise ValueError("Audit requires a fresh, contiguous diagnostic run")
        if self.mode == "sample":
            for key, profile in self.profiles.items():
                profile.dump_stats(str(self.path.with_suffix(f".{generation}.{key}.prof")))
        if self.mode == "alloc":
            self.result["allocations"] = self.alloc.samples
        self.result.update(
            generation=generation,
            rows=rows,
            barrier_ns=barrier,
            finish_ns=end,
            private=self.process.memory_info().private,
            gc_ns=self.times["gc"],
        )
        with self.path.open("a", encoding="utf8") as f:
            print(json.dumps(self.result), file=f)
