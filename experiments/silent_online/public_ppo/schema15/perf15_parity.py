"""Exercise the audit on pinned teacher decisions. No simulator, GPU or model updates."""

from contextlib import ExitStack
import json
from unittest.mock import patch

from . import route_replay as replay
from .perf15_audit import inputs
from .perf15_cache import install
from .perf15_reuse import Reuse


def check():
    baseline = replay.replay(False)
    observer = Reuse()
    project, stage = replay.project_student, replay.Staged.accelerated
    current = {}

    def record(state, *args, **kwargs):
        if isinstance(kwargs["cache"], replay.Checked):
            current.update(phase=state["decision"], turn=state.get("round"))
        return project(state, *args, **kwargs)

    def staged(decision, cache):
        value = stage(decision, cache)
        if isinstance(cache, replay.Checked):
            lane, step = cache.location
            before = tuple(a.tobytes() for a in value.arrays)
            active = value if len(decision.menu) > 1 else None
            observer.observe(lane, decision, active, step=step, position=step, **current)
            if before != tuple(a.tobytes() for a in value.arrays):
                raise ValueError("Observer modified packed data")
            if inputs(value)[-1] != sum(
                r.role in ("history", "past_enemy") for r in decision.board
            ):
                raise ValueError("History counts disagree")
        return value

    with ExitStack() as stack:
        stack.enter_context(patch.object(replay, "project_student", record))
        stack.enter_context(patch.object(replay.Staged, "accelerated", staged))
        cache = install(stack)
        measured = replay.replay(False)
        counts = observer.report()["counts"]
        if (
            baseline != measured
            or counts["decisions"] != 405
            or counts["pairs"] != 401
            or not cache.report()["lookups"]
        ):
            raise ValueError("Instrumented replay mismatch")
    return dict(replay=measured, observations=counts)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
