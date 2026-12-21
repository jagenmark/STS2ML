"""Launch one isolated PERF-13 measurement with the production Phase 4 runner."""

import argparse
from contextlib import ExitStack
import json
import os
from time import perf_counter_ns as now
from unittest.mock import patch

from . import overlap_runner as runner
from .collection_probe import Exclusive, MODES, Overlay, replace
from .kickstart import LIVE, STUDENT
from .s15_main import exclusive


def parent_probes(stack, folder):
    """The learner and group coordinator have different threads and clocks."""
    original_collect = runner.Groups.collect
    original_receive = runner.Groups.receive
    original_update = runner.update
    original_pop = runner.Rollout.pop
    original_accept = runner.Rollout.accept
    arrivals = {}
    learner = None

    def append(row):
        with (folder / "coordinator.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(row), file=f)

    def collect(groups, *args, **kwargs):
        g = groups.bank.generation
        arrivals.clear()
        start = now()
        batch = original_collect(groups, *args, **kwargs)
        append(
            dict(
                kind="collect",
                generation=g,
                start_ns=start,
                end_ns=now(),
                receipts=arrivals,
                bytes=batch.bytes,
            )
        )
        return batch

    def receive(groups):
        for conn, msg in original_receive(groups):
            group = groups.procs[conn][0]
            if isinstance(msg, tuple):
                arrivals[group] = dict(received_ns=now())
            elif isinstance(msg, dict):
                arrivals[group]["panel_ns"] = now()
            yield conn, msg

    def accept(batch, descriptors):
        start = now()
        original_accept(batch, descriptors)
        group = next(iter(descriptors))[0] % 8
        arrivals[group]["open_ns"] = now() - start

    def update(batch, model, *args, **kwargs):
        nonlocal learner
        generation = model.version + 1
        if generation >= len(MODES) or MODES[generation] != "time":
            return original_update(batch, model, *args, **kwargs)
        learner = Exclusive("other")
        try:
            row = original_update(batch, model, *args, **kwargs)
            append(
                dict(kind="learner", generation=generation, bytes=batch.bytes, **learner.finish())
            )
            return row
        finally:
            learner = None

    def pop(batch, key):
        if learner is None:
            return original_pop(batch, key)
        return learner.wrap(original_pop, "pop_rest")(batch, key)

    def timed(fn, name):
        def measured(*args, **kwargs):
            # The collecting thread concurrently computes the actor's CRC.
            if learner is None or name == "crc" and not isinstance(args[0], memoryview):
                return fn(*args, **kwargs)
            return learner.wrap(fn, name)(*args, **kwargs)

        return measured

    replace(stack, runner.Groups, "collect", collect)
    replace(stack, runner.Groups, "receive", receive)
    replace(stack, runner.Rollout, "accept", accept)
    replace(stack, runner.Rollout, "pop", pop)
    replace(stack, runner, "update", update)
    replace(
        stack, runner, "pickle", Overlay(runner.pickle, loads=timed(runner.pickle.loads, "loads"))
    )
    replace(stack, runner, "zlib", Overlay(runner.zlib, crc32=timed(runner.zlib.crc32, "crc")))
    stack.enter_context(patch.object(runner, "bytes", timed(bytes, "copy"), create=True))


def destination(root, name):
    if not name.isidentifier():
        raise ValueError("Expected a new audit name")
    path = root / name
    if path.exists() or path.resolve().parent != root.resolve() or path.resolve() == LIVE.resolve():
        raise ValueError("Expected an unused qualification directory")
    return path


def launch(name):
    with exclusive(), ExitStack() as stack:
        folder = destination(runner.ROOT, name)
        if (LIVE / "supervisor.pid").exists() or (LIVE / "STOP").exists():
            raise RuntimeError("Live learner active or intentionally paused")
        preflight = runner.restart_gate()
        # This process owns a new journal, fresh student initialization, seed
        # streams and private checkpoints. Never open production for writing.
        replace(stack, runner, "LIVE", folder)
        parent_probes(stack, folder)
        with patch.dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            S15_PROFILE_GROUPS="1",
            S15_PROFILE_STRIDE="32",
            S15_PROFILE_AUDIT="1",
        ):
            runner.run(
                folder,
                runner.SHAPES[1],
                512,
                len(MODES),
                preflight=preflight,
                optimizer="normuon",
                normuon_lr=5e-5,
                init_from_student=STUDENT,
                live=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    launch(parser.parse_args().name)
