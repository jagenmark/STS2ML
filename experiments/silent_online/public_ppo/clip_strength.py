"""Precommitted REG-02 clock, risk limits and paired EMA comparison.

This module reads receipts only. It never trains, edits a model or launches a host.
"""
import math
import re

from clip_reference_cost import DECISIONS, START, verify_row
from policy_pilot import paired_win_summary, validate

SECONDS = 3600
FIRST = 8_347_000
SEEDS = 4096
GROUP = 128
BLOCK = 16


def finite(record):
    if isinstance(record, float) and not math.isfinite(record):
        raise ValueError("Non-finite measurement")
    if isinstance(record, dict):
        for value in record.values():
            finite(value)
    if isinstance(record, (tuple, list)):
        for value in record:
            finite(value)


def ess_streak(ess, previous):
    if not .60 <= ess <= 1.00001:
        raise ValueError("Invalid or unsafe relative ESS")
    streak = previous + 1 if ess < .80 else 0
    if streak >= 3:
        raise ValueError("Three consecutive relative ESS values below 0.80")
    return streak


class Window:
    """Track every update, including any drain after the fixed wall clock."""

    def __init__(self, arm, sources):
        if arm not in ("A", "B"):
            raise ValueError("Unknown arm")
        self.arm = arm
        self.chain = {i: sources[f"v{i}.npz"] for i in (START-1, START)}
        self.origin = self.end = self.selected = None
        self.streak = 0

    def append(self, row):
        finite(row)
        v = START + len(self.chain) - 2
        if not 0 <= row["shared_shards"] <= 8:
            raise ValueError("Invalid shard count")
        # A validated file-backed shard is allowed in the longer experiment.
        # The cost trial required eight shared shards to isolate the timing.
        verify_row(dict(row, shared_shards=8), v-START, self.arm == "B", self.chain[v-1])
        if (row["rollout_id"] != v or row["ema_steps"] != (v+1)*48
                or not re.fullmatch("[0-9a-f]{64}", row["sha"])
                or not re.fullmatch("[0-9a-f]{64}", row["minibatch_order_sha256"])):
            raise ValueError("Unexpected update or optimizer receipt")
        if self.arm == "B":
            self.streak = ess_streak(row["clip_reference"]["relative_ess"], self.streak)
        if self.origin is None:
            self.origin = row["dispatch"]
        if not (self.origin <= row["dispatch"] <= row["barrier"] <= row["learner_start"]
                < row["learner_end"]) or (self.end is not None and row["learner_start"] < self.end):
            raise ValueError("Inconsistent training clocks")
        self.end = row["learner_end"]
        self.chain[v+1] = row["sha"]
        elapsed = self.end - self.origin
        if elapsed <= SECONDS:
            self.selected = v+1
        return elapsed

    def result(self):
        if self.selected is None or self.end - self.origin <= SECONDS:
            raise ValueError("Incomplete fixed-time window")
        return dict(version=self.selected, updates=self.selected-START,
                    decisions=(self.selected-START)*DECISIONS,
                    previous=self.chain[self.selected-1], current=self.chain[self.selected],
                    drained=max(self.chain)-self.selected)


def compare(control, candidate):
    """Fixed denominator, paired seed resampling and a strict positive lower bound."""
    for rows in (control, candidate):
        validate(rows, dict(first=FIRST, seeds=SEEDS))
    report = paired_win_summary(control, candidate)
    wins = [sum(r["win"] for r in rows) for rows in (control, candidate)]
    if wins[1]-wins[0] != report["gained"]-report["lost"]:
        raise ValueError("Unreconciled wins")
    lo, hi = report["bootstrap95"]
    decision = "propose_replication" if lo > 0 else "reject" if hi < 0 else "inconclusive"
    return dict(first=FIRST, seeds=SEEDS, wins=wins, both=wins[0]-report["lost"],
                neither=SEEDS-wins[0]-report["gained"], decision=decision, **report)
