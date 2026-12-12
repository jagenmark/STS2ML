"""Bounded EI-02 sidecar. Off by default. No PPO imports this module."""

from collections import Counter, deque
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


@dataclass
class _Question:
    job: dict
    row: tuple
    ema: np.ndarray
    route: str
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
        return (*result, perf_counter() - start)
    except Exception:
        # Never pass a private engine error to learner logs. Charge the upper bound.
        return "failed", reserved, None, perf_counter() - start
    finally:
        teacher.cleanup(failed)


class Bridge:
    """One coordinator, one serialized teacher. Polling never waits for a search.

    Pass immutable actor-side snapshots to offer(). The current callback in
    take() sees only a locally retained encoded public row. Take immediately
    before a step. Only a fixture probe can emit a single PairBatch item.
    """

    def __init__(self, teacher=None, *, mode="off", train=(), excluded=(), trees=256,
                 capacity=4, selector="selective"):
        if (mode not in ("off", "shadow", "probe") or selector not in ("selective", "all")
                or type(capacity) is not int or not 1 <= capacity <= MAX_LABELS
                or type(trees) is not int or trees < 0):
            raise ValueError("Invalid bridge settings")
        if mode == "probe" and not getattr(teacher, "synthetic", False):
            raise ValueError("Only a synthetic teacher can enable the isolated step")
        self.mode, self.capacity, self.selector = mode, capacity, selector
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
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="expert_bridge")
        self.offers = Offers()
        self.pending = deque()
        self.active = self.future = None
        self.clock = -1
        self.roots, self.rows = set(), set()
        self.counts = Counter()
        self.seconds = self.max_tv = 0.
        self.max_age = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.pool:
            self.pool.shutdown(wait=True)
            self.pool = None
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
            route = select(policy(row, raw)[1], ema)
            self.counts[route] += 1
            if self.selector == "selective" and route == "confident":
                return self._reject("filtered")
            if len(self.pending) + int(self.active is not None) >= self.capacity:
                return self._reject("full")
            if self.limit - self.spent < SEARCH_LIMIT:
                return self._reject("budget")
            self.pending.append(_Question(deepcopy(job), row, ema, route))
            self.rows.add(key)
            self.roots.add(root)
        except Exception:
            return self._reject("invalid_offer")
        self._dispatch()
        return True

    def _dispatch(self):
        while self.pending and self.active is None:
            q = self.pending.popleft()
            if (reason := self._status(q.job)) != "ready":
                self._reject(reason)
            elif self.clock - q.job["generation"] > MAX_QUEUE_AGE:
                self._reject("expired")
            elif self.spent + SEARCH_LIMIT > self.limit:
                self._reject("budget")
            else:
                self._start(q, SEARCH_LIMIT)

    def _start(self, q, reserve):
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
        tv = float(.5 * np.abs(probabilities - q.ema).sum())
        self.max_tv = max(self.max_tv, tv)
        winner = q.pair[0]
        top = int(logits.argmax())
        if tv >= DRIFT_LIMIT:
            self._reject("drift")
        elif top == winner:
            self._reject("already_top")
        elif q.checked is not None and top != q.checked:
            self._reject("changed_top")
        elif q.ema[top] <= 0:
            self._reject("unsupported")
        elif logits[winner] - logits[top] >= np.log(q.ema[winner]) - np.log(q.ema[top]) + LOG_ODDS_STEP:
            self._reject("satisfied")
        else:
            return top
        return None

    def take(self, generation, current):
        if self.pool is None:
            return []
        self._advance(generation)
        if self.future is None or not self.future.done():
            return []
        q, future = self.active, self.future
        self.active = self.future = None
        try:
            try:
                reason, trees, payload, elapsed = future.result()
            except Exception:
                reason, trees, payload, elapsed = "failed", self.reserved, None, 0.
            self.spent += trees
            self.seconds += elapsed
            self.counts["review_trees" if q.checked is not None else "search_trees"] += trees
            self.counts[reason] += 1
            if reason not in ("proposed", "verified"):
                return []
            self.max_age = max(self.max_age, generation - min(q.job["generation"], self.teacher.version))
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
            self.counts["usable_" + q.route] += 1
            if self.mode == "probe":
                self.counts["emitted"] += 1
                return [(q.row, q.ema, (winner, top), min(q.margin, payload))]
            return []
        finally:
            self._dispatch()

    def report(self):
        return dict(mode=self.mode, selector=self.selector, counts=dict(self.counts),
                    offers=dict(self.offers.counts), pending=len(self.pending) + int(self.active is not None),
                    max_age=self.max_age, max_tv=self.max_tv, budget=self.limit, charged_trees=self.spent,
                    worker_seconds=self.seconds,
                    usable_per_100_trees=100 * self.counts["usable"] / self.spent if self.spent else None)
