"""Private S15 deck-pool differential replay and interleaved learner crossover."""

import argparse
from contextlib import ExitStack
import json
import os
from time import perf_counter_ns, thread_time_ns
from types import SimpleNamespace
from unittest.mock import patch
from weakref import WeakKeyDictionary

from . import overlap_collect as oc, overlap_runner as runner
from .accelerated import kernels
from .collection_audit import destination, exclusive, LIVE, STUDENT
from .collection_probe import cycle_reader, Overlay, replace
from .manifest import HERE, execution_fingerprint
from .perf14_benchmark import coordinator
from .route_odds import RouteRows

# A = native routes, B = same plus deck staging. Compare adjacent pairs
# in both orders. The shadow, warmups and first overlap are never timed.
SCHEDULE = "SAAB" + "ABBABAAB" * 2 + "ABBA"
TRANSCRIPT = "c6bd457b2c5b0a6fc08713a12a886a7a73817b140f2192394d96695220e98c10"


def private():
    if HERE.resolve().parent.parent != runner.ROOT.resolve() or not hasattr(
        kernels(), "deck_cache_enabled"
    ):
        raise ValueError("Requires a private PERF-16 build")


def replay():
    from . import route_replay

    private()
    native = kernels()
    stage = oc.Staged.accelerated

    def checked(d, cache):
        # The independent reference also runs the prior route implementation.
        native.deck_cache_enabled(isinstance(cache, route_replay.Checked))
        return stage(d, cache)

    try:
        with patch.object(oc.Staged, "accelerated", checked):
            result = route_replay.replay()
    finally:
        native.deck_cache_enabled(True)
    if result["transcript_sha256"] != TRANSCRIPT:
        raise ValueError("Pinned public replay changed")
    result["deck_counts"] = native.deck_cache_stats(None)
    print(json.dumps(result, indent=2))


class Shadow:
    """Compare every scored decision before inference, without another RNG draw."""

    def __init__(self):
        self.twins = WeakKeyDictionary()
        self.stage = oc.Staged.accelerated
        self.cycles = cycle_reader()
        self.calls = 0
        self.times = [[0, 0], [0, 0]]

    def __call__(self, d, cache):
        native = cache.native
        if cache not in self.twins:
            # Projection warmed the student's own validation cache. Give both
            # shadow packers the same independent, staging-only history.
            self.twins[cache] = tuple(
                SimpleNamespace(native=native, payloads=native.new_cache()) for _ in range(2)
            )
        packers = self.twins[cache]
        results = [None, None]
        for arm in (0, 1) if self.calls % 2 else (1, 0):
            native.deck_cache_enabled(bool(arm))
            t = perf_counter_ns()
            start = self.cycles()
            results[arm] = self.stage(d, packers[arm])
            self.times[arm][0] += self.cycles() - start
            self.times[arm][1] += perf_counter_ns() - t
        self.calls += 1
        a, b = results
        if a.input.board != b.input.board or any(
            x.tobytes() != y.tobytes() for x, y in zip(a.arrays, b.arrays, strict=True)
        ):
            raise ValueError(f"Staging mismatch on scored decision {self.calls}")
        return b


def worker(conn, cancel, folder, group, shape, streams):
    native = kernels()
    records = []
    with ExitStack() as stack:
        replace(stack, oc, "FastRows", RouteRows)
        hooks = stack.enter_context(ExitStack())
        shadow = None
        before = None
        cpu_start = 0

        def receive():
            nonlocal shadow, before, cpu_start
            job = conn.recv()
            if isinstance(job, tuple) and len(job) == 6:
                hooks.close()
                generation = job[1]
                if generation != len(records):
                    raise ValueError("Unpaired collector generation")
                arm = SCHEDULE[generation]
                before = native.deck_cache_stats(None)
                native.deck_cache_enabled(arm != "A")
                if arm == "S":
                    shadow = Shadow()
                    replace(hooks, oc.Staged, "accelerated", shadow)
                cpu_start = thread_time_ns()
            return job

        def send(value):
            nonlocal shadow
            if isinstance(value, tuple):
                cpu_s = (thread_time_ns() - cpu_start) * 1e-9
                after = native.deck_cache_stats(None)
                counts = [x - y for x, y in zip(after, before, strict=True)]
                arm = SCHEDULE[len(records)]
                record = dict(arm=arm, counts=counts, main_cpu_s=cpu_s)
                if shadow:
                    record.update(scores=shadow.calls, times=shadow.times)
                    shadow = None
                records.append(record)
            conn.send(value)

        oc.worker(Overlay(conn, recv=receive, send=send), cancel, folder, group, shape, streams)
    (folder / f"deck-{group}.json").write_text(json.dumps(records), encoding="utf8")


def launch(name):
    private()
    proof = json.loads((HERE.parent / "replay.json").read_bytes())
    if (
        proof["transcript_sha256"] != TRANSCRIPT
        or proof["execution_fingerprint"] != execution_fingerprint()
    ):
        raise ValueError("Run the private replay first")
    with exclusive(), ExitStack() as stack:
        folder = destination(runner.ROOT, name)
        if (LIVE / "supervisor.pid").exists() or (LIVE / "STOP").exists():
            raise RuntimeError("Live learner active or intentionally paused")
        preflight = runner.restart_gate()
        replace(stack, runner, "LIVE", folder)
        replace(stack, runner, "worker", worker)
        coordinator(stack, folder, SCHEDULE)
        with patch.dict(
            os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", S15_PROFILE_GROUPS="0"
        ):
            runner.run(
                folder,
                runner.SHAPES[1],
                512,
                len(SCHEDULE),
                preflight=preflight,
                optimizer="normuon",
                normuon_lr=5e-5,
                init_from_student=STUDENT,
                live=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    if args.name:
        launch(args.name)
    else:
        replay()
