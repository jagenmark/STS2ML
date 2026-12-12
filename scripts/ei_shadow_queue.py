"""EI-01 offline shadow schedules. Only public predictions and recorded teacher costs.

No workers or labels. Simulation time and source ages are distinct from the
original teacher and source identities, which are checked by the reader.
"""

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import math
from statistics import fmean

import numpy as np

from expert_bridge import Waiting, priority, select, student_gate
from expert_learning import REFRESH, eligible_version
from expert_stream import MAX_QUEUE_AGE


ARMS = ("fifo", "fresh", "random")
ORDERS = 32
TICKS = 64  # Recorded Windows process CPU seconds are quantized on this trace.
CAP = 224
RESERVE = 24


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


@dataclass(frozen=True)
class Event:
    at: float
    version: int
    slot: int | None = None  # None is a poll.
    produced: float | None = None


@dataclass(frozen=True)
class Call:
    seconds: float
    ticks: int
    trees: int
    winner: int | None


@dataclass(frozen=True)
class Pending:
    idx: int
    source: int
    teacher: int
    teacher_sha: str
    received: float


@dataclass
class Active:
    question: Pending
    call: Call
    finish: float
    checked: int | None = None
    checked_at: int | None = None


@dataclass
class Snapshots:
    raw: dict  # Version -> list of (logits, probabilities) by public root index.
    ema: dict  # Version -> list of probabilities.
    hashes: dict
    start: int
    answers: bool  # False for the routing-only replay with different teachers.

    def teacher(self, version):
        return self.start + (version - self.start) // REFRESH * REFRESH

    def status(self, q, version):
        data = dict(generation=q.source, teacher=q.teacher, teacher_sha=q.teacher_sha)
        return eligible_version(data, self.hashes, version)


def schedule(clock, timeline, start, length, frequent, first_release):
    """Use actual prefetch overlap. A slot cannot be admitted before its generation exists."""
    events = timeline(clock)
    blocks = []
    for offset in range(0, len(clock), length):
        rows = clock[offset:offset+length]
        first, last = rows[0]["version"], rows[-1]["version"]
        begin, end = rows[0]["dispatch"], rows[-1]["learner_start"]
        # Emptying the queue at a policy reset does not eliminate prefetch overlap.
        released = clock[offset-1]["learner_end"] if offset else first_release
        changes = [r["learner_end"] for r in rows[:-1]]
        require(begin < end and released <= rows[0]["learner_start"]
                and all(a < b for a, b in zip(changes, changes[1:])), "Bad release times")
        group = []
        polls = {r["learner_start"] for r in rows}
        if frequent:
            polls.update(begin + i for i in range(1, math.ceil(end - begin)))
        for at, kind, v, slot in events:
            if kind != "offer" or not first <= v <= last:
                continue
            j = v - first
            admitted = max(at, changes[j-1] if j else released)
            require(admitted <= end and bisect_right(changes, admitted) == j, "Overlapping source mismatch")
            group.append(Event(admitted, start + j, slot, at))
        group.extend(Event(at, start + bisect_right(changes, at)) for at in sorted(polls))
        # Stable ties preserve the original lottery order before the poll.
        blocks.append(sorted(group, key=lambda e: e.at))
    slots = [e.slot for block in blocks for e in block if e.slot is not None]
    require(sorted(slots) == list(range(8 * len(clock))), "Missing or duplicate slot")
    return blocks


def draw(seed, n):
    def permutation(prefix):
        return sorted(range(n), key=lambda i: sha256(f"{prefix}/{seed}/{i}".encode()).digest())
    return permutation("ei01"), set(permutation("ei01-lottery")[:90])


class Replay:
    """One budget per order. A block boundary never moves pending work to an unrelated snapshot."""

    def __init__(self, models, calls, arm, order, lottery, impaired, cap=CAP):
        require(arm in ARMS and type(cap) is int and cap >= 0, "Invalid arm or CPU allowance")
        require(sorted(order) == list(range(len(calls))), "Repeated or missing request")
        self.models, self.calls, self.arm = models, calls, arm
        self.order, self.lottery, self.impaired = order, lottery, impaired
        self.cap = cap
        self.c, self.samples = Counter(), defaultdict(list)
        self.seen, self.passed = set(), set()
        self.started = []
        self.by_teacher = Counter()

    def offer(self, e):
        self.c["offered"] += 1
        idx = self.order[e.slot]
        require(idx not in self.seen and e.produced <= e.at, "Duplicate or future offer")
        self.seen.add(idx)
        teacher = self.models.teacher(e.version)
        q = Pending(idx, e.version, teacher, self.models.hashes[str(teacher)], e.at)
        require(self.models.status(q, e.version) == "ready", "Bad simulated admission")
        student = self.models.raw[e.version - 1][idx][1]
        ema = self.models.ema[teacher][idx]
        route = None if self.arm == "random" else select(student, ema)
        self.samples["slot_delay"].append(e.at - e.produced)
        if route == "confident" or (self.arm == "random" and e.slot not in self.lottery):
            self.c["filtered"] += 1
            return
        if self.c["ticks"] + RESERVE > self.cap:
            self.c["budget"] += 1
            return
        rank = priority(q.source, student, ema, route) if self.arm == "fresh" else ()
        status = self.queue.put(rank, q, busy=self.active is not None)
        if status != "queued":
            self.c[status] += 1

    def dispatch(self, e):
        while self.active is None and self.queue:
            q = self.queue.pop()
            if e.version - q.source > MAX_QUEUE_AGE:
                self.c["expired"] += 1
                continue
            if q.teacher != self.models.teacher(e.version):
                self.c["retired"] += 1
                continue
            require(self.models.status(q, e.version) == "ready", "Ineligible dispatch")
            if self.c["ticks"] + RESERVE > self.cap:
                self.c["budget"] += 1
                continue
            # Reserve the same worst-case cost before observing any answer.
            self.c["ticks"] += RESERVE
            self.c["dispatched"] += 1
            self.started.append(q.idx)
            self.by_teacher[q.teacher] += 1
            self.samples["wait"].append(e.at - q.received)
            self.samples["dispatch_age"].append(e.version - q.source)
            call = self.calls[q.idx]
            require(q.teacher == self.models.start if self.models.answers else call.winner is None,
                    "Cannot transfer an answer to a different teacher")
            require(0 < call.seconds < math.inf and type(call.ticks) is int and 0 <= call.ticks <= RESERVE
                    and type(call.trees) is int and 0 <= call.trees <= 16, "Unbounded or invalid cost")
            self.active = Active(q, call, e.at + call.seconds)

    def settle(self, active):
        self.c["ticks"] -= RESERVE - active.call.ticks
        self.c["trees"] += active.call.trees
        self.c["no_search"] += int(active.call.trees == 0)
        self.samples["service"].append(active.call.seconds)

    def poll(self, e):
        self.c["polls"] += 1
        if self.impaired and self.c["polls"] % 4 == 0:
            self.c["missed"] += 1
            return
        a = self.active
        if a is None:
            return
        q = a.question
        if a.checked is None:
            if e.at < a.finish:
                self.c["unfinished"] += 1
                return
            self.settle(a)
            self.active = None
            if self.impaired and self.c["dispatched"] % 5 == 0:
                self.c["lost"] += 1
                return
            self.c["answered"] += 1
            self.samples["poll_delay"].append(e.at - a.finish)
            self.samples["answer_age"].append(e.version - q.source)
            self.samples["answer_teacher_age"].append(e.version - q.teacher)
            self.c["old_pin_at_poll"] += int(q.teacher != self.models.teacher(e.version))
            if not self.models.answers:
                return
            if a.call.winner is None:
                return
            self.c["confirmed"] += 1
        elif e.version <= a.checked_at:
            return
        else:
            self.active = None
        stage = "proposal" if a.checked is None else "recheck"
        status = self.models.status(q, e.version)
        if status != "ready":
            require(status == "stale", "Unexpected simulated identity mismatch")
            self.c[stage + "_stale"] += 1
            return
        raw = self.models.raw[e.version][q.idx]
        teacher = self.models.ema[q.teacher][q.idx]
        winner = a.call.winner
        require(type(winner) is int and 0 <= winner < len(teacher) and teacher[winner] > 0
                and winner != teacher.argmax(), "Unbound challenge")
        reason, top, tv = student_gate(*raw, teacher, winner, a.checked)
        self.c[stage + "_" + reason] += 1
        self.samples[stage + "_tv"].append(tv)
        if reason != "ready":
            return
        if a.checked is None:
            # No review trace is paired with these answers. Hold this slot until a
            # later version and count tree demand only, never invent a safety pass.
            third = top != teacher.argmax()
            self.c["third"] += int(third)
            self.c["review_demand"] += 24 if third else 16
            a.checked, a.checked_at = top, e.version
            self.active = a
        else:
            require(top == a.checked and q.idx not in self.passed, "Changed or duplicate locked move")
            self.passed.add(q.idx)
            # Audit whom the lottery reached only after the locked check.
            lagged = self.models.raw[q.source - 1][q.idx][1]
            self.c["locked_confident"] += int(select(lagged, teacher) == "confident")
            self.samples["locked_age"].append(e.version - q.source)
            self.samples["locked_teacher_age"].append(e.version - q.teacher)
            self.samples["locked_seconds"].append(e.at - q.received)

    def block(self, events):
        require(events and events[-1].slot is None, "Block must end at a poll")
        self.queue = Waiting(4, "fresh" if self.arm == "fresh" else "fifo")
        self.active = None
        prev = None
        for e in events:
            require(math.isfinite(e.at) and (prev is None or (prev.at <= e.at and prev.version <= e.version)),
                    "Clock reversed")
            prev = e
            if e.slot is not None:
                self.offer(e)
            else:
                self.poll(e)
            if e.at < events[-1].at:
                self.dispatch(e)
            require(len(self.queue) + int(self.active is not None) <= 4 and 0 <= self.c["ticks"] <= self.cap,
                    "Capacity or budget exceeded")
        self.c["waiting"] += len(self.queue)
        if self.active is not None:
            if self.active.checked is None:
                self.settle(self.active)
                self.c["unpolled"] += 1
            else:
                self.c["pending_review"] += 1

    def finish(self):
        c = self.c
        require(c["offered"] == len(self.calls) == sum(c[k] for k in (
            "filtered", "full", "replaced", "budget", "expired", "retired", "waiting", "dispatched")),
            "Missing queue exit")
        require(c["dispatched"] == c["answered"] + c["lost"] + c["unpolled"] == len(self.samples["service"])
                and c["ticks"] <= self.cap, "Missing charge")
        require(len(self.started) == len(set(self.started)) == c["dispatched"]
                and self.passed.issubset(self.started)
                and sum(self.calls[i].ticks for i in self.started) == c["ticks"]
                and sum(self.calls[i].trees for i in self.started) == c["trees"], "Dispatch ledger mismatch")
        require(c["confirmed"] == sum(n for k, n in c.items() if k.startswith("proposal_"))
                and c["proposal_ready"] == c["pending_review"] + sum(n for k, n in c.items() if k.startswith("recheck_"))
                and c["recheck_ready"] == len(self.passed), "Missing or duplicate check")
        require(self.arm == "random" or not c["locked_confident"], "Selective route mismatch")
        return self

    def credit_at(self, ticks):
        """Truncate the observed service path. No credit for partial work or a later cheap job."""
        require(self.models.answers and 0 <= ticks <= self.c["ticks"], "Invalid CPU prefix")
        credit = 0
        for i in self.started:
            ticks -= self.calls[i].ticks
            if ticks < 0:
                break
            credit += int(i in self.passed)
        return credit


def ratio(a, b):
    return a / b if b else None


def summary(runs):
    totals = Counter()
    teachers = Counter()
    pooled = defaultdict(list)
    for r in runs:
        totals.update(r.c)
        teachers.update(r.by_teacher)
        for k, v in r.samples.items():
            pooled[k].extend(v)
    means = {k: v / len(runs) for k, v in sorted(totals.items())}
    means["cpu_s"] = means.pop("ticks") / TICKS
    if runs[0].models.answers:
        for k in ("confirmed", "proposal_ready", "recheck_ready", "pending_review", "review_demand", "third"):
            means.setdefault(k, 0)
    wait = [fmean(r.samples["wait"]) for r in runs if r.samples["wait"]]
    require(len(wait) == len(runs), "An order never dispatched")
    return dict(mean=means, mean_wait_s=fmean(wait), p95_wait_s=float(np.percentile(pooled["wait"], 95)),
                distinct_locked_roots=len(set.union(*(r.passed for r in runs))) if runs[0].models.answers else None,
                cpu_range_s=[f(r.c["ticks"] for r in runs) / TICKS for f in (min, max)],
                mean_dispatches_by_teacher={v: n / len(runs) for v, n in sorted(teachers.items())},
                pooled={k: fmean(v) for k, v in sorted(pooled.items()) if v},
                locked_per_cpu_s=ratio(totals["recheck_ready"] * TICKS, totals["ticks"]) if runs[0].models.answers else None,
                verified_usable=None, lost_training_seconds=None)


def matched_prefix(runs):
    """Secondary sensitivity only. The common spend is never exposed to the scheduler."""
    budgets = [min(r.c["ticks"] for r in group) for group in zip(*(runs[a] for a in ARMS), strict=True)]
    locked = {a: fmean(r.credit_at(b) for r, b in zip(runs[a], budgets, strict=True)) for a in ARMS}
    return dict(mean_cpu_s=fmean(budgets) / TICKS, mean_locked=locked)


def passes_screen(result):
    """Wait, yield per window and efficiency must all hold against their controls."""
    return result["wait_reduction"] >= .25 and all(
        result["against_" + arm]["mean_delta"] >= 0
        and result["fresh"]["locked_per_cpu_s"] >= result[arm]["locked_per_cpu_s"]
        for arm in ("fifo", "random")
    )


def compare(blocks, models, calls, impaired=False):
    runs = {arm: [] for arm in ARMS}
    for seed in range(ORDERS):
        order, lottery = draw(seed, len(calls))
        for arm in ARMS:
            r = Replay(models, calls, arm, order, lottery, impaired)
            for block in blocks:
                r.block(block)
            runs[arm].append(r.finish())
    result = {arm: summary(panel) for arm, panel in runs.items()}
    reduction = 1 - result["fresh"]["mean_wait_s"] / result["fifo"]["mean_wait_s"]
    result["wait_reduction"] = reduction
    if models.answers:
        result["matched_prefix"] = matched_prefix(runs)
        for arm in ("fifo", "random"):
            changes = [len(a.passed) - len(b.passed) for a, b in zip(runs["fresh"], runs[arm], strict=True)]
            result["against_" + arm] = dict(more=sum(x > 0 for x in changes), fewer=sum(x < 0 for x in changes),
                                           tied=changes.count(0), mean_delta=fmean(changes))
        result["screen"] = passes_screen(result)
    return result
