"""PERF-14 private 24-lane crossover with the real GPU learner. Never resumes a run."""

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import partial
import json
import os
from time import perf_counter_ns as now
from unittest.mock import patch
from weakref import WeakKeyDictionary

from . import combat_projection, overlap_collect as oc, overlap_runner as runner, projection
from .accelerated import FastRows, kernels
from .collection_audit import destination
from .collection_probe import Exclusive, Overlay, replace, resumed
from .kickstart import LIVE, STUDENT
from .manifest import HERE
from .route_odds import RouteRows
from .s15_main import exclusive

# Zero-based collector generation g overlaps the update publishing version g.
# Williams square twice, then separate lane and learner probes with ABBA order.
ARMS = "ABDCBCADCDBADACB"
SCHEDULE = "SAAA" + ARMS * 2 + "ADDA"
# Flip the combat factor at every timed position. Also check the first
# generation after both warmups, when the practice bank has filled.
CONFIRM = "SASA" + ARMS.translate(str.maketrans("ABCD", "CDAB")) + "DAAD"


def append(path, record):
    with path.open("a", encoding="utf8") as f:
        print(json.dumps(record), file=f)


class SwitchRows(RouteRows):
    """Only these private worker processes switch kernels. Keep episode caches intact."""


class Shadow:
    """Compare both projections without a second simulator step or RNG draw."""

    def __init__(self, stack):
        counts = self.counts = Counter()
        self.templates = {}
        self.caches = WeakKeyDictionary()
        original = kernels().combat_project

        def combat(*args):
            counts["fused"] += 1
            return original(*args)

        replace(stack, kernels(), "combat_project", combat)
        original_odds = kernels().route_odds

        def odds(*args):
            result = original_odds(*args)
            counts["native_odds"] += int(result is not None)
            return result

        replace(stack, kernels(), "route_odds", odds)

        class AuditRows(RouteRows):
            def summaries(self, roots, memory):
                previous = self.topology
                counts["maps"] += 1
                counts[
                    f"odds={memory.odds is not None},fire={memory.fire is not None},event={memory.event_only}"
                ] += 1
                ran = counts["native_odds"]
                result = super().summaries(roots, memory)
                if counts["native_odds"] > ran:
                    counts["topology_reused"] += int(previous is self.topology)
                    counts["fully_reused"] += int(self.route_misses == 0)
                    counts["hits"] += self.route_hits
                    counts["misses"] += self.route_misses
                return result

        self.factory = AuditRows

    def project(self, state, actions, **options):
        expected = projection.project(state, actions, **options)
        source = options["cache"]
        if source not in self.caches:
            self.caches[source] = self.factory(
                source.encode, source.encode_actions, templates=self.templates
            )
        options.update(cache=self.caches[source], on_projected=None)
        actual = combat_projection.project(state, actions, **options)
        if expected != actual or any(
            x is not y for x, y in zip(expected.bindings, actual.bindings, strict=True)
        ):
            raise ValueError(f"Shadow projection mismatch on {state['decision']}")
        left = oc.Staged.accelerated(expected, source)
        right = oc.Staged.accelerated(actual, self.caches[source])
        if any(a.tobytes() != b.tobytes() for a, b in zip(left.arrays, right.arrays, strict=True)):
            raise ValueError(f"Shadow packing mismatch on {state['decision']}")
        self.counts[state["decision"]] += 1
        self.counts["projections"] += 1
        return expected


def lane_probes(stack):
    clock = Exclusive("group")
    original = oc.Student.pending_collection

    def pending(student, *args, **kwargs):
        return resumed(original, clock, str(student.lane))(student, *args, **kwargs)

    replace(stack, oc.Student, "pending_collection", pending)
    summaries = SwitchRows.summaries

    def measure(cache, *args):
        return clock.wrap(summaries, f"routes_{clock.current}")(cache, *args)

    replace(stack, SwitchRows, "summaries", measure)
    original_project = oc.project

    def project(state, actions, **kwargs):
        if state["decision"] != "combat_play":
            return original_project(state, actions, **kwargs)
        lane = clock.current
        name = f"combat_{lane}"
        clock.calls[name] += 1
        callback = kwargs["on_projected"]

        def projected():
            clock.switch(lane)
            if callback:
                callback()

        kwargs["on_projected"] = projected
        clock.switch(name)
        return original_project(state, actions, **kwargs)

    replace(stack, oc, "project", project)
    return clock


def worker(conn, cancel, folder, group, shape, streams, *, schedule):
    with ExitStack() as stack:
        replace(stack, oc, "FastRows", SwitchRows)
        hooks = stack.enter_context(ExitStack())
        shadow = clock = None
        generation = -1

        def receive():
            nonlocal generation, shadow, clock
            job = conn.recv()
            if isinstance(job, tuple) and len(job) == 6:
                hooks.close()
                generation = job[1]
                arm = schedule[generation]
                SwitchRows.summaries = RouteRows.summaries if arm in "BD" else FastRows.summaries
                oc.project = combat_projection.project if arm in "CD" else projection.project
                if arm == "S":
                    shadow = Shadow(hooks)
                    oc.project = shadow.project
                if generation >= len(schedule) - 4:
                    clock = lane_probes(hooks)
            return job

        def send(value):
            nonlocal clock, shadow
            if isinstance(value, tuple):
                record = None
                if clock:
                    record = clock.finish()
                    clock = None
                elif shadow:
                    record = dict(shadow=shadow.counts)
                    shadow = None
                if record:
                    append(folder / f"worker-{group}.jsonl", dict(generation=generation, **record))
            conn.send(value)

        oc.worker(Overlay(conn, recv=receive, send=send), cancel, folder, group, shape, streams)


def coordinator(stack, folder, schedule):
    original_collect = runner.Groups.collect
    original_receive = runner.Groups.receive
    arrivals = {}

    def receive(groups):
        for conn, msg in original_receive(groups):
            group = groups.procs[conn][0]
            if isinstance(msg, tuple):
                arrivals[group] = dict(
                    received_ns=now(),
                    lanes={
                        i: dict(
                            macro=int(r["macro"].sum()), practice=r["practice"], replay=r["replay"]
                        )
                        for i, r in msg[0].items()
                    },
                )
            elif isinstance(msg, dict):
                arrivals[group]["panel_ns"] = now()
            yield conn, msg

    def collect(groups, *args, **kwargs):
        generation = groups.bank.generation
        arrivals.clear()
        start = now()
        batch = original_collect(groups, *args, **kwargs)
        append(
            folder / "coordinator.jsonl",
            dict(
                generation=generation,
                arm=schedule[generation],
                start_ns=start,
                end_ns=now(),
                receipts=arrivals,
                bytes=batch.bytes,
            ),
        )
        return batch

    replace(stack, runner.Groups, "collect", collect)
    replace(stack, runner.Groups, "receive", receive)


def learner_probes(stack, folder, probe):
    import numpy as np
    from . import packed_batch, packed_learner

    transfer = packed_batch.PackedBatch.to
    counts = Counter()

    def checked_transfer(batch, device):
        public = batch.public
        tables = (
            (public.sparse.offsets, public.sparse.values.numel()),
            (public.memory.offsets, public.memory.total),
        )
        for tensor, expected in tables:
            offsets = tensor.numpy()
            if offsets[0] != 0 or offsets[-1] != expected or np.any(offsets[1:] < offsets[:-1]):
                raise ValueError("Invalid host offsets before learner transfer")
        counts["checked"] += 1
        result = transfer(batch, device)
        if counts["audit_device"]:
            for (cpu, _), gpu in zip(
                tables, (result.public.sparse.offsets, result.public.memory.offsets), strict=True
            ):
                if not np.array_equal(cpu.numpy(), gpu.cpu().numpy()):
                    raise ValueError("Device offset mismatch")
            counts["device"] += 1
        return result

    replace(stack, packed_batch.PackedBatch, "to", checked_transfer)

    original = runner.update

    def update(batch, learner, *args, **kwargs):
        version = learner.version + 1
        if version < probe:
            return original(batch, learner, *args, **kwargs)
        # Host clocks only. Check device copies separately on the final drain.
        counts["audit_device"] = int(version == probe + 4)
        samples = []

        def mark(section):
            samples.append((section, now()))

        with ExitStack() as hooks:

            def bracket(owner, method, before, after):
                fn = getattr(owner, method)

                def measured(*a, **kw):
                    mark(before)
                    value = fn(*a, **kw)
                    mark(after)
                    return value

                replace(hooks, owner, method, measured)

            bracket(runner.Rollout, "pop", "pop", "pack")
            bracket(packed_learner, "target_pass", "target_pass", "pack")
            bracket(packed_learner, "targets", "targets", "stats")
            bracket(packed_learner, "importance_stats", "stats", "train")
            bracket(type(learner), "begin_update", "begin", "pack")
            mark("panel")
            row = original(batch, learner, *args, **kwargs)
        host = Counter()
        for (section, ts), (_, ts2) in zip(samples, samples[1:]):
            host[section] += (ts2 - ts) * 1e-9
        append(folder / "learner.jsonl", dict(version=version, host_s=host, transfers=counts))
        return row

    replace(stack, runner, "update", update)


def launch(name, confirm=False):
    schedule = CONFIRM if confirm else SCHEDULE
    if HERE.resolve().parent.parent != runner.ROOT.resolve() or not hasattr(
        kernels(), "combat_project"
    ):
        raise ValueError("Requires a staged PERF-14 qualification build")
    with exclusive(), ExitStack() as stack:
        folder = destination(runner.ROOT, name)
        if (LIVE / "supervisor.pid").exists() or (LIVE / "STOP").exists():
            raise RuntimeError("Live learner active or intentionally paused")
        preflight = runner.restart_gate()
        replace(stack, runner, "LIVE", folder)
        replace(stack, runner, "worker", partial(worker, schedule=schedule))
        coordinator(stack, folder, schedule)
        learner_probes(stack, folder, len(schedule) - 4)
        with patch.dict(
            os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", S15_PROFILE_GROUPS="0"
        ):
            runner.run(
                folder,
                runner.SHAPES[1],
                512,
                len(schedule),
                preflight=preflight,
                optimizer="normuon",
                normuon_lr=5e-5,
                init_from_student=STUDENT,
                live=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    launch(args.name, args.confirm)
