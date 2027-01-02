"""Opt-in CPU test of the active scratch boundary with real v6144 streams and rosters.

Three isolated hosts run one group at a time. Only the test geometry and
the local synchronous pipe endpoints differ from the collection protocol.
The optimizer fixture uses four synthetic records. No real trajectory is
used for learning and no resulting model, bank or private copy is retained.
"""

from contextlib import ExitStack, closing
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import pickle
import tempfile
from threading import Event
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from . import reward_capture, streams
from .test_checkpoint import _step
from .test_historical import fixture  # noqa: F401  (verified v6144 module fixture)

pytestmark = pytest.mark.skipif(
    os.environ.get("S16_ACTIVE_BOUNDARY") != "1",
    reason="Requires a separate CPU window, v6144 inputs and the six pinned offline rosters",
)


def _hosts(f, parent, stack):
    import psutil

    proc = psutil.Process()
    assert proc.nice() == psutil.IDLE_PRIORITY_CLASS
    allowed = proc.cpu_affinity()
    stack.callback(proc.cpu_affinity, allowed)
    proc.cpu_affinity([allowed[-1]])
    oc = f.collector.oc
    binary = f.host / "host" / f.cp.runner.bundle.seq.bundle.BINARY
    hosts = []
    for _ in range(3):
        f.guard()
        delta, reader = stack.enter_context(reward_capture.isolated_trace())
        original = oc._launch

        def launch(*args, **kwargs):
            argv, env = original(*args, **kwargs)
            return argv, dict(env, **delta)

        with patch.object(oc, "_launch", launch):
            host = stack.enter_context(closing(oc.host(parent, binary)))
        child = psutil.Process(host._proc.pid)
        assert child.ppid() == os.getpid()
        child.nice(psutil.IDLE_PRIORITY_CLASS)
        child.cpu_affinity([allowed[-1]])
        hosts.append((host, reader))
    return hosts


def _students(f, group, cursors, stack):
    oc = f.collector.oc
    if group in oc.LANES:
        # Use the standard reset roster and substitutions. No private records
        # are logged, and fixture construction cannot write to the source.
        report = oc.replacement_report(oc.live_pool(f.pool, group, reset=True))
    else:
        report = oc.Report()
    cache, templates, lanes = oc.SaveCache(), {}, {}

    def watch(c):
        observe = c.env.student.observe

        def guarded(*a, **k):
            f.frames += 1
            if f.frames % 16 == 0:
                f.guard()
            return observe(*a, **k)

        c.env.student.observe = guarded
        stack.callback(lambda: c.env.sidecar.close() if c.env.sidecar else None)

    for i, (host, reader) in zip(range(group, 24, 8), f.hosts, strict=True):
        f.guard()
        assert not reader.drain()
        c = lanes[i] = f.collector.make_student(
            host, reader, i, report, cache, templates=templates
        )
        watch(c)
        c.resume(cursors[i])
        if not cursors[i].migrated:
            assert c.checkpoint() == cursors[i].data
    return lanes, report


def _run(f, owners, actor, tickets, storage):
    oc = f.collector.oc
    lanes, report = owners
    rng = {k: deepcopy(c._rng) for k, c in lanes.items()}
    generation = next(iter(lanes.values())).generation + 1
    behavior = f.collector.behavior_for(actor, generation, lanes, f.cp.m.SHAPE, f.library)
    shards = oc.Shards(storage)
    output, panel = f.collector.collect(
        lanes, report, shards, behavior, None, generation=generation, tickets=tickets,
        count=f.count, block_size=f.width, temperature=1.0,
    )
    for i, c in lanes.items():
        rng[i].random(f.count)
        assert c._rng.bit_generator.state == rng[i].bit_generator.state
        assert c.checkpoint() == output[i]["stream"]
        c.panel = None
    return output, shards.descriptors, report.export(), dict(report.metrics), panel


class _Peer:
    """The learner's real barrier drives eight calls, with serialized replies."""

    def __init__(self, group, state):
        self.group = group
        self.f = state

    def send(self, job):
        f = self.f
        if isinstance(job, set):
            self.reply = {
                k: (d, logp) for bucket in self.panel.samples
                for _, k, d, logp in bucket if k in job
            }
            del self.panel
            return
        version, generation, publication, tickets, count, target, temperature = job
        assert generation == version == 6144 and temperature == 1
        assert count == f.count and target == f.width
        assert self.group in range(8)
        f.guard()
        with f.collector.oc.SharedMemoryOwner(publication) as blob:
            assert blob == f.actor
        with ExitStack() as sidecars:
            owners = _students(f, self.group, f.cursors, sidecars)
            result = _run(f, owners, blob, tickets, f.storage)
            if self.group == f.last:
                f.open = owners
                f.storage.enter_context(sidecars.pop_all())
        output, shards, report, metrics, self.panel = result
        priorities = [[(p, k) for p, k, _, _ in bucket] for bucket in self.panel.samples]
        self.reply = output, shards, report, metrics, self.panel.counts, priorities
        gc.collect()
        print("checked group", self.group, "frames", f.frames,
              "tickets", len(report["used"]), "free", f.cp.runner.free(), flush=True)

    def recv(self):
        value, self.reply = self.reply, None
        return pickle.loads(pickle.dumps(value, protocol=5))


def _collect_and_stage(f, bank, monkeypatch):
    learning = f.learning
    runner = f.cp.runner
    monitor = SimpleNamespace(check=f.guard, cancel=Event())
    order = [i for i in range(8) if i != f.last] + [f.last]
    peers = {_Peer(i, f): (i, None) for i in order}
    groups = learning.Groups(peers, monitor, bank)
    with monkeypatch.context() as test:
        test.setattr(runner, "PER_LANE", f.count)
        test.setattr(learning.mix, "MICRO", f.width // 2)
        test.setattr(learning.mix, "CHUNK", 2)
        test.setattr(runner, "wait", lambda pending, timeout: sorted(pending, key=lambda x: -x.group))
        with closing(groups.collect(6144, f.actor, f.count, f.width)) as batch:
            assert batch.generation == batch.version == 6144 and bank.generation == 6145
            assert len(batch.blocks) == 24 * f.count // f.width
            assert min(batch.counts) > 0 and not monitor.cancel.is_set()
            practice = sum(x["practice"] for x in batch.lanes.values())
            replay = sum(x["replay"] for x in batch.lanes.values())
            fresh = 24 * f.count - practice - replay
            assert replay == batch.metrics["gap_seed_rows"] and min(practice, replay, fresh) > 0
            f.guard()
            learner = f.restored.learner
            panel = learning.freeze(batch, learner, "cpu")
            panel.score(learner.model, at_start=True)
            del panel
            train, order, predicted, domain = learning.stage(batch, learner, monitor, "cpu")
            n = 24 * f.count
            extra = sum(r["cut"] is not None for r in batch.lanes.values())
            assert torch.equal(torch.sort(order).values, torch.arange(n))
            assert len(train) * learning.mix.MICRO == n
            assert torch.isfinite(predicted).all() and len(predicted) == len(domain) == n + extra
            assert np.array_equal(domain[:n].numpy(), batch.join("macro"))
            assert not batch.blocks and not monitor.cancel.is_set()
            gap = {k: v for k, v in batch.metrics.items() if k.startswith("gap_") and k.endswith("_rows")}
            print("staged", n, "cuts", extra, "fresh", fresh, "practice", practice,
                  "replay", replay, "panel", batch.counts, "gap", gap, flush=True)
    return SimpleNamespace(bank=bank, streams=groups.streams)


def _continued(f, owners, actor, tickets):
    with ExitStack() as storage:
        output, shards, report, metrics, panel = _run(f, owners, actor, tickets, storage)
        rollout = f.cp.runner.Rollout(6145, f.count)
        storage.callback(rollout.close)
        rollout.accept(shards)
        blocks = {}
        for lane, r in output.items():
            f.learning._validate_lane(r, lane, 6145, f.count, False)
            for i in range(0, f.count, f.width):
                block = rollout.pop((lane, i))
                blocks[lane, i] = block.validate((6145, lane, i)).sha256
        samples = {k: (d, lp) for bucket in panel.samples for _, k, d, lp in bucket}
        f.learning._validate_panel(samples, output)
        return output, blocks, report, metrics, {k: v[1] for k, v in samples.items()}


def _wire_stream(stream):
    """Only the human save's tuple of relic pairs changes container type in JSON."""
    data = deepcopy(stream)
    ticket = data["base"]["practice"]["active"]
    if ticket is not None and "synthetic_save" in ticket:
        save = ticket["synthetic_save"]
        if isinstance(save["map_relics"], tuple):
            assert all(type(pair) is tuple and len(pair) == 2 for pair in save["map_relics"])
            save["map_relics"] = [list(pair) for pair in save["map_relics"]]
    assert data == json.loads(json.dumps(stream, allow_nan=False))
    assert streams.digest(data) == streams.digest(stream)
    return data


def _round_trip(f, groups):
    cp = f.cp
    f.guard()
    state = cp.materialize(f.restored, device="cpu")
    cp.install_rng(state)
    components = _step(cp, f.learning, state, steps=24, guard=f.guard)
    expected = f.learning.snapshot(state.learner)
    assert expected != f.actor and all(p.count_nonzero() for p in state.learner.model.actor.s16.parameters())
    folder = f.parent / "disposable"
    folder.mkdir()
    _, pin = cp.publish(folder, state, groups, f.runtime)
    before = torch.get_rng_state()
    del state
    gc.collect()
    f.guard()
    restored = cp.restore(folder, f.runtime, expected_receipt=pin)
    assert restored.contract["clock"]["adapter_steps"] == 24
    assert restored.contract["clock"]["optimizer_steps"] == 258072
    assert f.learning.snapshot(restored.learner) == expected
    assert all(restored.contract["hashes"][k] == v for k, v in components.items())
    assert torch.equal(restored.rng, before) and torch.equal(torch.get_rng_state(), before)
    assert restored.protocols == f.restored.protocols
    bank, cursors = cp.cursors(restored)
    assert streams.digest(bank.checkpoint()) == streams.digest(groups.bank.checkpoint())
    assert restored.streams == json.dumps(groups.streams, allow_nan=False, separators=(",", ":"))
    assert {i: c.unpack(i) for i, c in cursors.items()} == {
        i: _wire_stream(s) for i, s in groups.streams.items()
    }
    ticket = groups.streams[f.last]["base"]["practice"]["active"]
    assert ticket["human_source"] and type(ticket["synthetic_save"]["map_relics"]) is tuple
    assert all(not c.migrated and c.generation == 6145 for c in cursors.values())
    plan = groups.bank.plan()[f.last]
    again_plan = bank.plan()[f.last]
    assert plan == again_plan
    a = _continued(f, f.open, expected, plan)
    del f.open
    with ExitStack() as sidecars:
        reopened = _students(f, f.last, cursors, sidecars)
        cp.install_rng(restored)
        b = _continued(f, reopened, f.learning.snapshot(restored.learner), again_plan)
    assert a[1:4] == b[1:4]
    assert a[4].keys() == b[4].keys()
    for key in a[4]:
        np.testing.assert_array_equal(a[4][key], b[4][key])
    for i, row in a[0].items():
        other = b[0][i]
        assert _wire_stream(row["stream"]) == _wire_stream(other["stream"])
        for key in ("macro", "choice", "logp", "reward", "terminal", "aux", "private"):
            np.testing.assert_array_equal(row[key], other[key])
    print("verified active boundary", "lanes", len(cursors), "bank", len(bank.items),
          "continued", sorted(a[0]), "rows", len(a[0]) * f.count,
          "samples", len(a[4]), "frames", f.frames, flush=True)


def test_all_groups_and_trained_active_recovery(fixture, monkeypatch):
    from . import learner
    from schema14_human_pool import RESET_ROSTERS, roster

    start = time.monotonic()
    f = SimpleNamespace(**vars(fixture))
    f.runtime = f.cp.Runtime(f.library, f.host)
    f.runtime.identity()
    f.learning = learner
    f.count, f.width, f.last = 16, 8, 2
    f.frames = 0

    def guard():
        assert time.monotonic() - start < 720
        fixture.guard()

    f.guard = guard
    f.guard()
    monkeypatch.setenv("S15_EARLY_SEND", "1")
    source = Path(os.environ["S16_HUMAN_ROSTERS"]).resolve(strict=True)
    with (
        tempfile.TemporaryDirectory(prefix="s16-active-only-") as directory,
        ExitStack() as stack,
        torch.random.fork_rng(devices=[]),
    ):
        f.parent = f.cp.m._offline(directory)
        f.pool = f.parent / "rosters"
        f.pool.mkdir()
        for i, pin in enumerate(RESET_ROSTERS):
            raw = roster(source, i, reset=True)
            with (f.pool / f"roster-{pin}.jsonl").open("xb") as file:
                file.write(raw)
        del raw
        f.storage = stack
        f.hosts = _hosts(f, f.parent, stack)
        f.actor = learner.snapshot(f.restored.learner)
        bank, _ = f.cp.cursors(f.restored)
        groups = _collect_and_stage(f, bank, monkeypatch)
        gc.collect()
        _round_trip(f, groups)
        guard()
    assert not Path(directory).exists()
