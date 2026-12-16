"""Private routing and per-search receipts for paired PIMC games.

The caller selects the core source directory before importing this module.
Use one routing context per seed in a process with a single search worker.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import wraps

import pimc_v2 as v


ACT2_SCHEDULE = ((8, 1), (4, 1), (2, 2))
EARLY_GAIN = .001


@dataclass(frozen=True, kw_only=True)
class Act2Budget(v.Budget):
    """Keep the original eligibility and root limits until an actual search."""

    act2_schedule: tuple = ACT2_SCHEDULE
    act2_close_gap: float = 0.

    def at_room(self, act, room):
        options = asdict(self)
        schedule = options.pop("act2_schedule")
        gap = options.pop("act2_close_gap")
        if act == 2 and room in ("Elite", "Boss"):
            options.update(halving_schedule=schedule, close_gap=gap)
        return v.Budget(**options)


def variants(base):
    """Return the unchanged control and two independent changes to its budget."""
    if (type(base) is not v.Budget or base.beam_depth or base.greedy
            or base.halving_schedule != ((4, 2), (2, 4)) or base.close_gap != .02):
        raise ValueError("Expected the ordinary sampled PIMC budget without a beam")
    return {
        "default": base,
        "early": v.EarlyStopBudget(**asdict(base), nonfinal_stop_gain=EARLY_GAIN),
        "act2": Act2Budget(**asdict(base)),
    }


def _selected(budget, act, room, stage):
    if isinstance(budget, Act2Budget):
        return "act2", budget.at_room(act, room)
    if isinstance(budget, v.EarlyStopBudget):
        return "early", budget.at_stage(stage)
    if type(budget) is v.Budget:
        return "default", budget
    raise ValueError("Unexpected search budget")


@contextmanager
def routing(clock=None):
    """Collect completed searches in call order. Discard the trace on a seed retry.

    The process-local wrapper acts after eligibility and root charging. Leave
    the worker budget, random streams, scoring and original result untouched.
    If supplied, clock returns cumulative CPU seconds across Python and both
    engines. Rank is one-based, breaking probability ties by legal move order.
    """
    original = v.search
    records = []

    @wraps(original)
    def routed(root, probabilities, root_value, budget, lanes, inference, executor, profile,
               traces=None, *, baseline, beam_report=None):
        context = root.observation["context"]
        act, room, stage = context["act"], context["room_type"], root.stage
        variant, selected = _selected(budget, act, room, stage)
        player = root.observation.get("player") or {}
        before = len(profile.samples.get("engine_ms", ()))
        start = clock() if clock is not None else None
        result = original(root, probabilities, root_value, selected, lanes, inference, executor,
                          profile, traces, baseline=baseline, beam_report=beam_report)
        elapsed = float(clock() - start) if clock is not None else None
        choice, _, rounds, gate = result
        p = float(probabilities[baseline])
        rank = 1 + sum(float(x) > p or (float(x) == p and i < baseline) for i, x in enumerate(probabilities))
        records.append(dict(
            variant=variant, act=act, room=room, stage=stage, digest=root.digest,
            schedule=[list(pair) for pair in selected.halving_schedule], close_gap=selected.close_gap,
            stop_gain=getattr(selected, "nonfinal_stop_gain", None),
            stopped=gate["reason"] == "early_baseline", reason=gate["reason"],
            worlds=len({i for r in rounds for i in r["world_indices"]}),
            trees=sum(len(r["world_indices"]) * len(r["candidates"]) for r in rounds),
            steps=len(profile.samples.get("engine_ms", ())) - before,
            choice=int(choice), baseline=int(baseline),
            cpu_seconds=elapsed, baseline_probability=p, baseline_rank=int(rank),
            top_probability=float(max(probabilities)), hp=player.get("hp"),
            potions=len(player["potions"] or ()) if "potions" in player else None,
        ))
        return result

    v.search = routed
    try:
        yield records
    finally:
        v.search = original
