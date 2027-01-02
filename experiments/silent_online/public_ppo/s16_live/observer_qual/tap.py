"""Learner-side detached observer (Collection15 tap15). No sampler, host, optimizer, framework or device calls."""

from __future__ import annotations

import math
from time import perf_counter_ns

from .wire import (
    CP,
    FP,
    HOLD,
    HP,
    LANES,
    LIMIT,
    PRED,
    ROWS,
    ZERO,
    cursor,
    directory,
    exposure,
    integer,
    name,
    need,
    plan_ok,
    put,
    read,
    version_ok,
)


def vector(x, width: int, dtype: str) -> None:
    need(x.shape == (width,) and str(x.dtype) == dtype, "unaligned vector")


def terms(start: int, stop: int, lane: int, values, row: dict) -> list:
    """Keep enough for a local policy score, trajectory check and drift monitor."""
    shift = lane * ROWS
    before = row["logp"][start:stop].tolist()
    after = values[shift + start : shift + stop].tolist()
    macro = row["macro"][start:stop].tolist()
    need(len(before) == len(after) == len(macro) == stop - start, "short score slice")
    domains = ([], [])
    logs = []
    for b, a, m in zip(before, after, macro, strict=True):
        diff = a - b
        need(
            b <= 0 and a <= 1e-5 and abs(diff) <= 64 and type(m) is bool,
            "invalid or extreme selected log probability",
        )
        domains[int(m)].append(math.expm1(diff))
        logs.append(diff)
    return [
        len(domains[1]),
        math.fsum(domains[1]),
        math.fsum(domains[0]),
        math.fsum(logs),
        math.fsum(d * d for d in logs),
        max(map(abs, logs)),
    ]


def lane_summary(lane: int, row: dict, behavior: int, expected: list[int], values) -> list:
    """Only ordinary lanes. Preserve all early starts, including caps and forced games."""
    need(row["practice"] == row["replay"] == 0 and lane >= 6, "nonfresh lane")
    base = row["stream"]["base"]
    end = [base["trajectory"], base["step"]]
    need(
        base["lane"] == lane
        and base["seed"] == 141 + lane
        and base["last_version"] == behavior
        and cursor(end),
        "collector cursor",
    )
    vector(row["terminal"], ROWS, "bool")
    if values is not None:
        vector(row["logp"], ROWS, "float32")
        vector(row["macro"], ROWS, "bool")
    offsets = row["terminal"].nonzero()[0].tolist()
    episodes = row["episodes"]
    need(len(episodes) == len(offsets) > 0, "missing ordinary terminal")
    tr, carried = expected
    pos = skip = 0
    early = []
    for j, (off, e) in enumerate(zip(offsets, episodes, strict=True)):
        prior = carried if not j else 0
        n = off + 1 - pos + prior
        cap = e["step_limit"]
        win = e["win"]
        need(
            e["lane"] == lane
            and e["offset"] == off
            and e["trajectory"] == tr + j
            and integer(e["steps"], 1, LIMIT)
            and n == e["steps"]
            and not e.get("practice")
            and not e.get("seed_replay")
            and type(win) is bool
            and type(cap) is bool
            and e["status"] == ("step_limit" if cap else "terminal")
            and (not cap or (not win and n == LIMIT)),
            "episode lineage or status",
        )
        if prior:
            skip = off + 1
        elif pos <= ROWS - LIMIT:
            item = [n, int(win), int(cap)]
            if values is not None:
                item += terms(pos, off + 1, lane, values, row)
            early.append(item)
        pos = off + 1
    need(end == [tr + len(episodes), ROWS - pos] and pos > ROWS - LIMIT, "carry or missing game")
    return [lane, expected, end, skip, early]


class Session:
    def __init__(self, root, plan_pin: str):
        self.root = directory(root)
        self.plan = plan_ok(read(self.root / "plan.json", plan_pin))
        self.pin = plan_pin
        self.g = self.plan["version"]
        self.prev = {"p": ZERO, "h": ZERO}
        self.cursors = dict(enumerate(self.plan["origin"], 6))
        self.stopped = False

    def alive(self) -> None:
        for marker in (self.root / "STOP", self.root.parent / "HALT"):
            try:
                marker.lstat()
            except FileNotFoundError:
                continue
            raise ValueError("observer halted")

    def capture(self, g: int, batch, values) -> None:
        need(not self.stopped, "closed observer")
        self.stopped = True  # any exception invalidates this entire segment
        start = perf_counter_ns()
        self.alive()
        actor, publication_ns, actor_bytes, collection_start = batch._capture12
        plan = self.plan
        need(
            g == batch.generation == self.g
            and batch.count == ROWS
            and set(batch.lanes) == set(range(LANES)),
            "wrong rollout geometry",
        )
        version_ok(plan, g, batch.version, actor)
        vector(values, ROWS * LANES, "float32")
        practice = replay = 0
        for i in range(6):
            row = batch.lanes[i]
            p, r = row["practice"], row["replay"]
            need(integer(p) and integer(r) and p + r <= ROWS, "practice rows")
            practice += p
            replay += r
        need(replay == batch.metrics["gap_seed_rows"], "replay receipt")
        meta = dict(plan=self.pin, g=g, behavior=batch.version, actor=actor)
        source = exposure([LANES * ROWS - practice - replay, practice, replay])
        # Do not consume any endpoint labels in the prediction branch.
        pred = [
            lane_summary(i, batch.lanes[i], batch.version, self.cursors[i], values)
            for i in PRED
        ]
        first = [u[4][0] for u in pred if u[4] and not u[4][0][2]]
        x = (
            math.fsum((r[1] - 0.5) * r[4] + (r[1] - 0.5) * r[5] for r in first) / len(first)
            if first
            else None
        )
        record = dict(meta, prev=self.prev["p"], lanes=pred, source=source, forecast=x)
        self.prev["p"] = put(self.root / name(g, "p"), record, FP)
        sealed = perf_counter_ns()
        hold = [
            lane_summary(i, batch.lanes[i], batch.version, self.cursors[i], None)
            for i in HOLD
        ]
        record = dict(meta, prev=self.prev["h"], lanes=hold, prediction=self.prev["p"])
        self.prev["h"] = put(self.root / name(g, "h"), record, HP)
        self.alive()
        put(
            self.root / name(g, "c"),
            dict(
                meta,
                p=self.prev["p"],
                h=self.prev["h"],
                publication_ns=publication_ns,
                actor_bytes=actor_bytes,
                observer_ns=perf_counter_ns() - start,
                collect_start=collection_start,
                forecast_closed=sealed,
            ),
            CP,
        )
        for i, _, end, _, _ in pred + hold:
            self.cursors[i] = end
        self.g += 1
        self.stopped = False
