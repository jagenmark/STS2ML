"""Bounded EI-02 sidecar. Off by default. No PPO imports this module."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import re
from time import perf_counter

import numpy as np

from expert_bridge_teacher import SEARCH_LIMIT, WORLDS, verify
from expert_learning import DRIFT_LIMIT, LOG_ODDS_STEP, eligible_version
from expert_service import Offers
from expert_stream import (
    FORMAT, MAX_LABELS, MAX_QUEUE_AGE, canonical, decode_target, owner_digest, row_digest,
)


def owners(train, excluded):
    """Only allow explicitly enrolled fresh training games, including on restore."""
    train, excluded = set(train), set(excluded)
    if (not train or train & excluded
            or any(not re.fullmatch(r"PPO1129_TRAIN_[0-9]{7,}", seed) for seed in train)):
        raise ValueError("Missing or overlapping training seed split")
    return {sha256(s.encode()).hexdigest() for s in train}


def policy(row, raw):
    logits = np.asarray(raw, dtype=np.float32)
    legal = row[2] > -1e6
    if (logits.shape != legal.shape or not np.isfinite(logits).all()
            or not np.array_equal(logits > -1e6, legal) or legal.sum() < 2):
        raise ValueError("Student menu or legal mask changed")
    exp = np.exp(logits - logits.max())
    return logits, exp / exp.sum()


def select(student, ema):
    """Use only the two public policies. The actor sampling RNG is untouched."""
    if student.argmax() != ema.argmax():
        return "disagreement"
    first, second = sorted(student, reverse=True)[:2]
    return "uncertain" if first - second < .25 else "confident"


def variation(student, ema):
    return float(.5 * np.abs(student - ema).sum())


def priority(source, student, ema, route):
    """Rank by source recency and public policies only. Drift can recover."""
    return source, variation(student, ema) < DRIFT_LIMIT, route == "disagreement"


class Waiting:
    """A stable bounded queue. The coordinator owns the non-preemptible slot."""

    def __init__(self, capacity, scheduling):
        if (type(capacity) is not int or not 1 <= capacity <= MAX_LABELS
                or scheduling not in ("fifo", "fresh")):
            raise ValueError("Invalid queue settings")
        self.capacity, self.scheduling = capacity, scheduling
        self.items = []

    def __len__(self):
        return len(self.items)

    def put(self, rank, item, *, busy):
        full = len(self) + int(busy) >= self.capacity
        if full and (not self.items or self.scheduling == "fifo" or rank <= self.items[-1][0]):
            return "full"
        if full:
            self.items.pop()
        self.items.append((rank, item))
        if self.scheduling == "fresh":
            self.items.sort(key=lambda pair: pair[0], reverse=True)
        return "replaced" if full else "queued"

    def pop(self):
        return self.items.pop(0)[1]

    def clear(self):
        self.items.clear()


def student_gate(logits, probabilities, ema, winner, checked=None):
    """Apply the same current-choice rules in the bridge and offline diagnostics."""
    tv = variation(probabilities, ema)
    top = int(logits.argmax())
    if tv >= DRIFT_LIMIT:
        reason = "drift"
    elif top == winner:
        reason = "already_top"
    elif checked is not None and top != checked:
        reason = "changed_top"
    elif min(ema[top], ema[winner]) <= 0:
        reason = "unsupported"
    elif logits[winner] - logits[top] >= np.log(ema[winner]) - np.log(ema[top]) + LOG_ODDS_STEP:
        reason = "satisfied"
    else:
        reason = "ready"
    return reason, top, tv


@dataclass
class _Question:
    job: dict
    row: tuple
    ema: np.ndarray
    route: str
    admitted: int
    received_at: float
    root: str = ""
    pair: tuple = ()
    screen: float = 0.
    margin: float = 0.
    checked: int | None = None


def _proposal(teacher, q):
    """Decode the existing wire once. No target-supplied feature reaches the student."""
    result, target = teacher.propose(q.job)
    trees = result.get("trees", 0)
    if type(trees) is not int or not 0 <= trees <= SEARCH_LIMIT:
        raise ValueError("Invalid teacher cost")
    if target is None:
        if result["reason"] not in ("ineligible", "screen", "reversed", "weak", "unsupported"):
            raise ValueError("Unknown teacher rejection")
        return result["reason"], trees, None
    if (set(target) != {"format", "generation", "teacher", "teacher_sha", "digest", "row_digest",
                        "board", "choices", "prior", "probabilities", "evidence"}
            or set(target["evidence"]) != {"reason", "winner", "baseline", "screen", "gain",
                                         "se", "margin", "worlds"}
            or any(target[k] != q.job[k] for k in ("generation", "digest", "row_digest"))
            or type(target["teacher"]) is not int or type(target["generation"]) is not int
            or target["teacher"] != teacher.version or target["teacher_sha"] != teacher.sha
            or result["reason"] != "confirmed" or result["digest"] != target["digest"]
            or any(result[k] != value for k, value in target["evidence"].items())
            or not re.fullmatch("[0-9a-f]{64}", result["search_digest"])
            or trees != 2 * min(4, len(q.ema)) + 8):
        raise ValueError("Unbound or unexpected teacher data")
    _, probs, pair, margin = decode_target(target)
    if not np.array_equal(q.ema, probs) or pair[1] != int(q.ema.argmax()):
        raise ValueError("Different EMA policy or action binding")
    return "proposed", trees, (result["search_digest"], pair, target["evidence"]["screen"], margin)


def _work(teacher, q, reserved):
    start = perf_counter()
    failed = True
    try:
        if q.checked is None:
            result = _proposal(teacher, q)
        else:
            reason, margin = verify(teacher, q.job, q.root, q.pair, q.checked, q.screen)
            result = reason, reserved, margin
        failed = False
    except Exception:
        # Never pass a private engine error to learner logs. Charge the upper bound.
        result = "failed", reserved, None
    finally:
        teacher.cleanup(failed)
    finish = perf_counter()
    return *result, finish - start, finish


class Bridge:
    """One coordinator, one serialized teacher. Polling never waits for a search.

    Pass immutable actor-side snapshots to offer(). The current callback in
    take() sees only a locally retained encoded public row. Take immediately
    before a step. Only a fixture probe can emit a single PairBatch item.
    """

    def __init__(self, teacher=None, *, mode="off", train=(), excluded=(), trees=256,
                 capacity=4, selector="selective", scheduling="fifo"):
        if (mode not in ("off", "shadow", "probe") or selector not in ("selective", "all")
                or (scheduling != "fifo" and mode != "shadow")
                or type(trees) is not int or trees < 0):
            raise ValueError("Invalid bridge settings")
        if mode == "probe" and not getattr(teacher, "synthetic", False):
            raise ValueError("Only a synthetic teacher can enable the isolated step")
        self.mode, self.capacity, self.selector = mode, capacity, selector
        self.pending = Waiting(capacity, scheduling)
        self.limit, self.spent = trees, 0
        self.teacher = teacher
        self.pool = None
        self.versions = {}
        if mode != "off":
            self.allowed = owners(train, excluded)
            if (type(teacher.version) is not int or teacher.version < 0
                    or not re.fullmatch("[0-9a-f]{64}", teacher.sha)):
                raise ValueError("Unpinned teacher")
            self.versions[str(teacher.version)] = teacher.sha
            self.pinned_version = teacher.version
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="expert_bridge")
        self.offers = Offers()
        self.active = self.future = None
        self.clock = -1
        self.roots, self.rows = set(), set()
        self.counts = Counter()
        self.seconds = self.max_tv = 0.
        self.max_age = 0
        self.peak = 0
        self.metrics = {}

    def _record(self, name, value):
        # Bounded aggregates only. Never log individual roots, saves or policies.
        n, total, high = self.metrics.get(name, (0, 0., 0.))
        self.metrics[name] = n + 1, total + value, max(high, value)

    def _age(self, stage, q):
        self._record(stage + "_source_age", self.clock - q.job["generation"])
        self._record(stage + "_teacher_age", self.clock - self.pinned_version)
        self._record(stage + "_seconds", perf_counter() - q.received_at)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.pool:
            self.pool.shutdown(wait=True)
            self.pool = None
            if self.active is not None:
                # The worker may finish after the final poll. Never deliver on shutdown.
                self._collect(polled=False)
                self.counts["unpolled"] += 1
            if self.pending:
                self.counts["abandoned"] += len(self.pending)
            self.pending.clear()
            self.offers.pending.clear()
            self.active = self.future = None

    def _advance(self, generation):
        if type(generation) is not int or generation < max(0, self.clock):
            raise ValueError("Require monotone learner generations")
        self.clock = generation

    def _status(self, job):
        return eligible_version(dict(generation=job["generation"], teacher=self.teacher.version,
                                     teacher_sha=self.teacher.sha), self.versions, self.clock)

    def _reject(self, reason):
        self.counts[reason] += 1
        return False

    def ingest(self, folder, generation, snapshot):
        """Read one existing Offer slot. Resolve the matching actor cache by digest."""
        if self.pool is None:
            return False
        self._advance(generation)
        try:
            job = self.offers.next(folder, generation)
            if job is None:
                return False
            return self.offer(job, *snapshot(job["row_digest"]), generation=generation)
        except (KeyError, TypeError, ValueError, OSError, IndexError):
            return self._reject("invalid_slot")

    def offer(self, job, row, ema, raw, *, generation):
        if self.pool is None:
            return False
        self._advance(generation)
        self.counts["offered"] += 1
        try:
            if type(job["generation"]) is int and generation - job["generation"] > MAX_QUEUE_AGE:
                return self._reject("expired")
            if (status := self._status(job)) != "ready":
                return self._reject(status)
            if owner_digest(job) not in self.allowed:
                return self._reject("split")
            board, choices, prior = row[:3]
            prior = np.array(prior, dtype=np.float32, copy=True)
            prior.flags.writeable = False
            row = (bytes(board), tuple(map(bytes, choices)), prior)
            key, root = job["row_digest"], job["digest"]
            if (job["format"] != FORMAT or not re.fullmatch("[0-9a-f]{64}", root)
                    or key != row_digest(row) or board[0] != 1 or not all(choices)
                    or prior.shape != (len(choices),) or not np.isfinite(prior).all()
                    or len(job["actions"]) != len(choices)
                    or len(set(map(canonical, job["actions"]))) != len(choices)):
                return self._reject("binding")
            if key in self.rows or root in self.roots:
                return self._reject("duplicate")
            ema = np.array(ema, dtype=np.float32, copy=True)
            if (ema.shape != prior.shape or not np.isfinite(ema).all() or np.any(ema < 0)
                    or not np.isclose(ema.sum(), 1.) or np.any(ema[prior <= -1e6] != 0)):
                return self._reject("ema")
            student = policy(row, raw)[1]
            route = select(student, ema)
            self.counts[route] += 1
            if self.selector == "selective" and route == "confident":
                return self._reject("filtered")
            if self.limit - self.spent < SEARCH_LIMIT:
                return self._reject("budget")
            rank = priority(job["generation"], student, ema, route)
            q = _Question(deepcopy(job), row, ema, route, generation, perf_counter())
            result = self.pending.put(rank, q, busy=self.active is not None)
            if result == "full":
                return self._reject("full")
            if result == "replaced":
                self.counts["replaced"] += 1
            self.peak = max(self.peak, len(self.pending) + int(self.active is not None))
            self.rows.add(key)
            self.roots.add(root)
        except Exception:
            return self._reject("invalid_offer")
        self._dispatch()
        return True

    def _dispatch(self):
        while self.pending and self.active is None:
            q = self.pending.pop()
            if (reason := self._status(q.job)) != "ready":
                self._reject(reason)
            elif self.clock - q.job["generation"] > MAX_QUEUE_AGE:
                self._reject("expired")
            elif self.spent + SEARCH_LIMIT > self.limit:
                self._reject("budget")
            else:
                self._start(q, SEARCH_LIMIT)

    def _start(self, q, reserve):
        if q.checked is None:
            self._record("wait_seconds", perf_counter() - q.received_at)
            self._record("wait_generations", self.clock - q.admitted)
            self.counts["dispatched"] += 1
        self.active = q
        self.reserved = reserve
        self.future = self.pool.submit(_work, self.teacher, q, reserve)

    def _student(self, q, current):
        try:
            logits, probabilities = policy(q.row, current(q.row))
            if row_digest(q.row) != q.job["row_digest"]:
                raise ValueError("Changed student row")
        except Exception:
            self._reject("invalid_student")
            return None
        reason, top, tv = student_gate(logits, probabilities, q.ema, q.pair[0], q.checked)
        self._record("proposal_tv" if q.checked is None else "review_tv", tv)
        self.max_tv = max(self.max_tv, tv)
        if reason != "ready":
            self._reject(reason)
            return None
        if q.checked is not None:
            self._record("usable_tv", tv)
        return top

    def _collect(self, *, polled=True):
        q, future = self.active, self.future
        self.active = self.future = None
        try:
            reason, trees, payload, elapsed, finish = future.result()
        except Exception:
            reason, trees, payload, elapsed = "failed", self.reserved, None, 0.
        else:
            if polled:
                stage = "proposal" if q.checked is None else "review"
                self._record(stage + "_finished_to_poll_seconds", perf_counter() - finish)
        self.spent += trees
        self.seconds += elapsed
        self.counts["review_trees" if q.checked is not None else "search_trees"] += trees
        return q, reason, payload

    def take(self, generation, current):
        if self.pool is None:
            return []
        self._advance(generation)
        if self.future is None or not self.future.done():
            return []
        q, reason, payload = self._collect()
        try:
            self.counts[reason] += 1
            self._age("proposal" if q.checked is None else "review", q)
            if reason not in ("proposed", "verified"):
                return []
            self.max_age = max(self.max_age, generation - min(q.job["generation"], self.pinned_version))
            if (status := self._status(q.job)) != "ready":
                self._reject(status)
                return []
            if q.checked is None:
                q.root, q.pair, q.screen, q.margin = payload
            top = self._student(q, current)
            if top is None:
                return []
            winner, original = q.pair
            if q.checked is None:
                cost = WORLDS * 2 * len({winner, original, top})
                if self.spent + cost > self.limit:
                    self._reject("review_budget")
                    return []
                self.counts["third" if top != original else "original"] += 1
                q.checked = top
                self._start(q, cost)
                return []
            self.counts["usable"] += 1
            self._age("usable", q)
            self.counts["usable_" + q.route] += 1
            if self.mode == "probe":
                self.counts["emitted"] += 1
                return [(q.row, q.ema, (winner, top), min(q.margin, payload))]
            return []
        finally:
            self._dispatch()

    def report(self):
        def fraction(key):
            return self.counts["usable"] / self.counts[key] if self.counts[key] else None

        return dict(mode=self.mode, selector=self.selector, counts=dict(self.counts),
                    scheduling=self.pending.scheduling, capacity=self.capacity, peak=self.peak,
                    metrics={k: dict(n=n, mean=total/n, maximum=high)
                             for k, (n, total, high) in self.metrics.items()},
                    usable_per_offer=fraction("offered"), usable_per_proposal=fraction("proposed"),
                    offers=dict(self.offers.counts), pending=len(self.pending) + int(self.active is not None),
                    max_age=self.max_age, max_tv=self.max_tv, budget=self.limit, charged_trees=self.spent,
                    worker_seconds=self.seconds,
                    usable_per_100_trees=100 * self.counts["usable"] / self.spent if self.spent else None)
