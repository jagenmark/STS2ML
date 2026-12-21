"""Private PERF-15 cache probes. Install for one generation in one worker."""

from collections import Counter, defaultdict
from statistics import median
import sys
from time import perf_counter_ns as now, thread_time_ns
from weakref import WeakKeyDictionary, WeakValueDictionary

from .accelerated import FastRows, kernels
from .collection_probe import cycle_reader, replace


class Table:
    """Observe actual membership tests without copying shared template dictionaries."""

    def __init__(self, data, family, probe):
        self.data, self.family, self.probe = data, family, probe

    def __len__(self):
        return len(self.data)

    def clear(self):
        self.probe.resets[self.family] += 1
        self.data.clear()

    def __contains__(self, key):
        family = key[0]
        if family in ("card", "make", "pile"):
            family += "." + key[1]
        name = self.family + "." + family
        hit = self.probe.timed("membership", self.data.__contains__, key)
        self.probe.lookups[name][not hit] += 1
        return hit

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value

    def get(self, key):
        result = self.probe.timed("membership", self.data.get, key)
        self.probe.lookups[self.family][result is None] += 1
        return result


class Mirror:
    """Model native.cpp Entry and native_stage.h root reuse. Never inspect a capsule.

    A real occupied slot pins its row until eviction. Store only integer addresses.
    Initially warm entries are unknown, so first touches can undercount reuse.
    """

    def __init__(self, lookups):
        self.slots = {}
        self.lookups = lookups

    def access(self, rows, key, bit):
        stats = self.lookups[key]
        for row in rows:
            address = id(row)
            h = address >> 4
            index = (h ^ (h >> 12)) % 4096
            entry = self.slots.get(index)
            if not entry or entry[0] != address:
                entry = self.slots[index] = [address, 0]
            if entry[1] & bit:
                stats[0] += 1
                continue
            stats[1] += 1
            if bit == 1:
                # A nonlocal preview must recheck its destination every time.
                if any(
                    c.target is not None or any(g.target is not None for g in c.children)
                    for c in row.children
                ):
                    continue
            elif 1 + len(row.children) + sum(len(c.children) for c in row.children) > 64:
                continue
            entry[1] |= bit

    def validate(self, decision, step):
        self.access(decision.board, "model.validate." + step, 1)

    def pack(self, board, menu):
        self.access(board, "model.csr.board", 2)
        if len(menu) > 64:
            self.access(menu, "model.csr.large_menu", 2)

    def prepare(self, decision):
        self.validate(decision, "stage")
        self.pack(decision.board, decision.menu)
        self.access(decision.board, "model.stage.parts", 4)


class Probe:
    def __init__(self):
        self.lookups = defaultdict(lambda: [0, 0])
        self.times = defaultdict(lambda: [0, 0, 0])
        self.byte_counts, self.resets = Counter(), Counter()
        self.originals = WeakKeyDictionary()
        self.mirrors = WeakValueDictionary()
        self.cycles = cycle_reader()

        # Charge the call and clocks equally to real and empty leaves.
        def empty(_):
            pass

        costs = []
        for _ in range(1024):
            self.timed("clock", empty, None)
            costs.append(self.times.pop("clock"))
        self.bias = [median(ch) for ch in zip(*costs, strict=True)]
        self.start = thread_time_ns()
        self.tick = self.cycles()

    def timed(self, name, fn, *args):
        t = self.times[name]
        before = self.cycles()
        a = now()
        result = fn(*args)
        b = now()
        after = self.cycles()
        t[0] += 1
        t[1] += b - a
        t[2] += after - before
        return result

    def attach(self, cache):
        if cache in self.originals:
            return
        original = cache.encode
        mirror = Mirror(self.lookups)
        self.originals[cache] = cache.records, cache.templates, cache.operations, original, mirror
        # The capsule is not weak-referenceable. Keep only the mirror in the
        # weak dictionary, indexing it by capsule address on the native calls.
        cache.records = Table(cache.records, "records", self)
        cache.templates = Table(cache.templates, "templates", self)
        cache.operations = Table(cache.operations, "operations", self)

        def encode(raw):
            label = "encode." + sys._getframe(1).f_code.co_name
            data = self.timed(label, original, raw)
            self.byte_counts[label] += len(data)
            return data

        cache.encode = encode
        self.mirrors[id(cache.payloads)] = mirror

    def restore(self):
        for cache, old in self.originals.items():
            cache.records, cache.templates, cache.operations, cache.encode, _ = old
        self.originals.clear()
        self.mirrors.clear()

    def count(self, label, calls, misses):
        if not 0 <= misses <= calls:
            raise ValueError(f"Cache size changed unexpectedly for {label}")
        pair = self.lookups[label]
        pair[0] += calls - misses
        pair[1] += misses

    def install(self, stack):
        native = kernels()
        context = FastRows.context
        cards, commands, timeline = native.cards, native.commands, native.timeline
        validate, prepare, pack = native.validate, native.prepare_actor, native.pack

        def start(cache, *args):
            self.attach(cache)
            return context(cache, *args)

        def card_batch(*args):
            # Bounded eviction happens before entering the native loop.
            raw, role, _, _, _, memo, _, counted, _, _ = args
            before, grouped = len(memo), len(counted)
            result = cards(*args)
            self.count("native.cards." + role, len(raw), len(memo) - before)
            if result is not None:
                self.count("native.counted." + role, len(result), len(counted) - grouped)
            return result

        def menu(*args):
            before = len(args[4])
            out = commands(*args)
            self.count("native.commands", len(out[0]), len(args[4]) - before)
            return out

        def history(items, memo, encode, build, record, sparse):
            misses = ages = 0

            def base(*args):
                nonlocal misses
                misses += 1
                return build(*args)

            def aged(*args):
                nonlocal ages
                ages += 1
                return record(*args)

            result = timeline(items, memo, encode, base, aged, sparse)
            self.count("native.history.base", len(result), misses)
            self.count("native.history.age", len(result), ages)
            return result

        def checked(*args):
            mirror = self.mirrors.get(id(args[-1]))
            if mirror is None:
                return validate(*args)
            out = self.timed("validate", validate, *args)
            mirror.validate(args[0], "projection")
            return out

        def staged(*args):
            out = self.timed("prepare_actor", prepare, *args)
            mirror = self.mirrors.get(id(args[-1]))
            if mirror is not None:
                mirror.prepare(args[0])
            return out

        def packed(*args):
            out = pack(*args)
            mirror = self.mirrors.get(id(args[-1]))
            if mirror is not None:
                mirror.pack(*args[:2])
            return out

        stack.callback(self.restore)
        for obj, name, fn in (
            (FastRows, "context", start),
            (native, "cards", card_batch),
            (native, "commands", menu),
            (native, "timeline", history),
            (native, "validate", checked),
            (native, "prepare_actor", staged),
            (native, "pack", packed),
        ):
            replace(stack, obj, name, fn)
        if hasattr(native, "route_odds"):
            odds = native.route_odds

            def route(*args):
                result = odds(*args)
                if result is not None:
                    _, hits, misses = result
                    self.count("native.route.suffix", hits + misses, misses)
                    self.count("native.route.fully_reused", 1, int(misses != 0))
                return result

            replace(stack, native, "route_odds", route)

    def report(self):
        cycles = self.cycles() - self.tick
        cpu = thread_time_ns() - self.start
        ratio = cpu / max(1, cycles)
        times = {}
        for label, (calls, wall, ticks) in self.times.items():
            net_wall = max(0, wall - calls * self.bias[1])
            # The cycle clocks bracket both wall reads. Their calibration is
            # noisy at sub-microsecond scales. Keep the two raw totals too.
            net_cpu = max(0, ticks - calls * self.bias[2]) * ratio
            times[label] = dict(
                calls=calls,
                bytes=self.byte_counts[label],
                wall_ns=net_wall,
                cpu_ns=min(net_wall, net_cpu),
                raw_wall_ns=wall,
                raw_cpu_ns=ticks * ratio,
            )
        return dict(
            lookups={k: dict(hits=v[0], misses=v[1]) for k, v in self.lookups.items()},
            resets=dict(self.resets),
            times=times,
            clock_wall_ns=self.bias[1],
            clock_cpu_ns=self.bias[2] * ratio,
        )


def install(stack):
    probe = Probe()
    probe.install(stack)
    return probe


def aggregate(reports):
    lookups, times, resets = defaultdict(Counter), defaultdict(Counter), Counter()
    for report in reports:
        resets.update(report["resets"])
        for name, pair in report["lookups"].items():
            lookups[name].update(pair)
        for name, row in report["times"].items():
            times[name].update(row)
    for row in lookups.values():
        n = row["hits"] + row["misses"]
        row["hit_rate"] = row["hits"] / n if n else None
    return dict(lookups=dict(lookups), times=dict(times), resets=dict(resets))
