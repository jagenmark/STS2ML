"""Private, generation-synchronous replay bank. No simulator or policy RNG here."""
from collections import Counter, deque
import base64
import json
import random
import zlib

from schema14_selection import Selection

VERSION = "shared-boss-v1"
LANES = tuple(range(6))
# Non-boss, A1, A2, A3. Each worker can draw an opening at most once per collection.
CAPACITY = (384, 128, 192, 256)
MAX_USES = (3, 4, 12, 32)
SHARES = (48, 6, 12, 34)
BYTE_LIMIT = 48 << 20


def pack(entry, save):
    raw = json.dumps([entry, vars(save) if save else None], separators=(",", ":"), allow_nan=False)
    return base64.b64encode(zlib.compress(raw.encode(), 1)).decode("ascii")


def unpack(payload):
    from schema14_save import MapSave
    entry, data = json.loads(zlib.decompress(base64.b64decode(payload, validate=True)))
    if data:
        data["relics"] = tuple(tuple(item) for item in data["relics"])
    return entry, MapSave(**data) if data else None


def category(entry):
    return entry["group"][0] if entry["boss"] else 0


class Report(Selection):
    """One bounded outbox shared by the fresh lanes of a worker."""
    def __init__(self):
        super().__init__()
        self.reset_batch([])

    def reset_batch(self, plan):
        self.plan = deque(plan)
        self.used = []
        self.new = [deque(maxlen=n) for n in (48, 16, 16, 16)]
        self.results = []
        self.metrics.clear()

    def observe(self, *record):
        self.results.append(list(record))

    def export(self):
        return dict(used=self.used, new=[row for q in self.new for row in q], results=self.results)

    def offer(self, entry, save):
        kind = category(entry)
        # Keep the second boss even when no immediate map save exists.
        if save is None and kind != 3:
            return
        self.new[kind].append((entry["digest"], entry["seed"], entry["group"], pack(entry, save)))

    def take(self, cache):
        if not self.plan:
            self.metrics["bank_empty"] += 1
            return False
        key, kind, payload, mode, estimate, average, reused, missed = self.plan.popleft()
        entry, save = unpack(payload)
        if entry["digest"] != key or category(entry) != kind:
            raise ValueError("Bank opening identity changed")
        if save:
            cache.put(entry, save)
        self.used.append(key)
        self.metrics.update([mode, "draws", "act%d" % kind if kind else "other"])
        self.metrics["boss"] += int(bool(kind))
        self.metrics["reused"] += reused
        self.metrics["quota_miss"] += missed
        self.metrics["bank_saved"] += int(save is not None)
        if estimate is not None:
            self.metrics["known"] += 1
            self.metrics["predicted_wins"] += estimate
            self.metrics["pool_expected"] += average
        return entry


class Bank:
    def __init__(self, state, generation):
        self.selection = Selection()
        self.generation = generation
        self.items = {}
        if state is not None:
            if state["version"] != VERSION or state["generation"] != generation:
                raise ValueError("Incompatible combat bank")
            for row in state["history"]:
                self.selection.observe(*row)
            for key, record in state["entries"]:
                self.items[key] = record
            if len(self.items) != len(state["entries"]) or self.size() > BYTE_LIMIT:
                raise ValueError("Invalid combat bank size or duplicates")

    def size(self):
        return sum(len(e["payload"]) for e in self.items.values())

    def checkpoint(self):
        return dict(version=VERSION, generation=self.generation,
                    history=list(self.selection.history), entries=list(self.items.items()))

    def plan(self):
        # Preallocate without replacement per worker. Only consumed draws count.
        estimates = {k:self.selection.estimate(e) for k,e in self.items.items()}
        weights = {k:(p[0]*(1-p[0]))**3*(1+p[1]) if p else 0 for k,p in estimates.items()}
        known = [p[0] for p in estimates.values() if p]
        average = sum(known) / max(1, len(known))
        remaining = {k:MAX_USES[e["kind"]]-e["uses"] for k,e in self.items.items()}
        plans = {}
        order = [(i + self.generation) % len(LANES) for i in LANES]
        generators = {i: random.Random(f"{VERSION}/{self.generation}/{i}") for i in order}
        pools_by_lane = {i: [[] for _ in SHARES] for i in order}
        for lane in order:
            plans[lane] = []
            for k, e in self.items.items():
                pools_by_lane[lane][e["kind"]].append(k)
        # Interleave reservations so early workers cannot consume the whole bank.
        for _ in range(128):
            for lane in order:
                rng = generators[lane]
                pools = pools_by_lane[lane]
                draws = plans[lane]
                wanted = rng.choices(range(4), SHARES)[0]
                kind = wanted
                if not pools[kind]:
                    available = [i for i,q in enumerate(pools) if q]
                    if not available:
                        continue
                    kind = rng.choices(available, [SHARES[i] for i in available])[0]
                group = pools[kind]
                mode = "uniform"
                if rng.random() >= .25:
                    w = [weights[k] for k in group]
                    mode = "weighted" if sum(w) else "fallback"
                index = rng.choices(range(len(group)), w)[0] if mode == "weighted" else rng.randrange(len(group))
                k = group.pop(index)
                e = self.items[k]
                remaining[k] -= 1
                if not remaining[k]:
                    for other in order:
                        if k in pools_by_lane[other][kind]:
                            pools_by_lane[other][kind].remove(k)
                pred = estimates[k]
                draws.append((k, kind, e["payload"], mode, pred[0] if pred else None,
                              average, int(e["uses"] > 0), int(kind != wanted)))
        return plans

    def finish(self, reports, plans):
        for lane in sorted(reports):
            report = reports[lane]
            used = report["used"]
            if used != [item[0] for item in plans.get(lane, [])[:len(used)]]:
                raise ValueError("Combat bank dispatch mismatch")
            for key in used:
                entry = self.items[key]
                entry["uses"] += 1
                if entry["uses"] >= MAX_USES[entry["kind"]]:
                    del self.items[key]
            for row in report["results"]:
                self.selection.observe(*row)
        self.generation += 1
        for lane in sorted(reports):
            for key, seed, group, payload in reports[lane]["new"]:
                kind = group[0] if group[1] == "Boss" else 0
                self.items.setdefault(key, dict(seed=seed, group=group, kind=kind, uses=0,
                                                born=self.generation, payload=payload))
        counts = Counter()
        size = 0
        for key in reversed(list(self.items)):
            e = self.items[key]
            n = len(e["payload"])
            kind = e["kind"]
            if (self.generation-e["born"] >= 128 or counts[kind] >= CAPACITY[kind]
                    or size+n > BYTE_LIMIT):
                del self.items[key]
            else:
                counts[kind] += 1
                size += n


def bank_practice():
    from schema14_practice import Practice
    from schema14_save import SavedPractice

    class BankPractice(SavedPractice):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.reserved = self.c.lane in LANES

        def offer(self, frame):
            # Capture only fresh entries. The opening, prefix and sidecar always travel together.
            Practice.offer(self, frame)
            if self.queue:
                self.selection.offer(self.queue.pop(), self.pending)

        def take(self):
            return self.selection.take(self.cache) if self.reserved else False

        def checkpoint(self):
            data = super().checkpoint()
            data["bank"] = VERSION
            return data

        def restore(self, data, snapshot):
            if data.get("bank", VERSION) != VERSION:
                raise ValueError("Wrong bank version")
            restored = super().restore(data, snapshot)
            # Parent imported old unconsumed tickets and history before dispatch.
            self.queue.clear()
            return restored

    return BankPractice


def from_run(run):
    state = run.queues.get("combat_bank")
    streams = run.streams
    marked = [s.get("practice", {}).get("bank") for s in streams.values()]
    if state is not None:
        if len(marked) != 24 or any(v != VERSION for v in marked):
            raise ValueError("Incomplete bank streams")
        return Bank(state, run.version)
    if any(v is not None for v in marked):
        raise ValueError("Missing bank checkpoint")
    bank = Bank(None, run.version)
    for lane in sorted(streams):
        data = streams[lane].get("practice", {})
        for row in data.get("history", []):
            bank.selection.observe(*row)
        for t in data.get("queue", []):
            bank.items[t["digest"]] = dict(seed=t["seed"], group=t["group"], kind=category(t),
                                          uses=0, born=run.version, payload=pack(t, None))
    return bank
