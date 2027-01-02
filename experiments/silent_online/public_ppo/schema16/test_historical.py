"""Opt-in CPU qualification with the real frozen v6144 copy and staged reward host.

Requires S16_HISTORICAL_ARCHIVE, S16_HISTORICAL_RECEIPT, S16_HOST,
S16_ABI2 and S16_ABI2_SHA256. No download, compilation or live path lookup.
The selected bank entries and streams belong to this exact source receipt.
"""

from contextlib import ExitStack, closing
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import pickle
from threading import Event
import time
from types import SimpleNamespace
from unittest.mock import patch
import zlib

import numpy as np
import pytest
import torch

from . import forest, inference, native, offline, reward_capture, streams
from .history import combat

pytestmark = pytest.mark.skipif(
    "S16_HISTORICAL_ARCHIVE" not in os.environ,
    reason="Requires explicit offline v6144 CPU qualification inputs",
)

SOURCE = "ee6629cb97f2ef4bc1c411bcc5afc64c6dc62519e9fa7e8c66b8e20193b0dab6"


@pytest.fixture(scope="module")
def fixture():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
        from . import checkpoint as cp, collector
        from schema14_bank import unpack

        def guard():
            free = cp.runner.free()
            if any(a < b for a, b in zip(free, (5.5, 10.0, 18.0), strict=True)):
                pytest.fail(f"Insufficient S16 qualification headroom {free}")

        assert not torch.version.cuda and not torch.version.hip and torch.get_num_threads() == 1
        guard()
        lib = native.Library(Path(os.environ["S16_ABI2"]), os.environ["S16_ABI2_SHA256"])
        host = Path(os.environ["S16_HOST"])
        cp.Runtime(lib, host).identity()
        forest.require_extension()
        restored = cp.m.restore(
            os.environ["S16_HISTORICAL_ARCHIVE"],
            expected_receipt=os.environ["S16_HISTORICAL_RECEIPT"],
        )
        assert restored.contract["source"] == SOURCE
        assert restored.contract["clock"]["optimizer_steps"] == 258048
        bank, cursors = cp.cursors(restored)
        assert bank.generation == 6144 and set(cursors) == set(range(24))
        state = json.loads(restored.bank)
        assert len(state["entries"]) == 960 and state["gap"] == "gap-v9"
        policy = restored.actor("raw")
        with torch.no_grad():
            gen = torch.Generator().manual_seed(1606144)
            for p in policy.s16.parameters():
                p.normal_(0, 0.02, generator=gen)
        with cp.m._scratch(6):
            yield SimpleNamespace(
                cp=cp, collector=collector, guard=guard, library=lib, host=host, restored=restored,
                cursors=cursors, blob=inference.export_actor(policy),
                entry=lambda i: unpack(state["entries"][i][1]["payload"]),
            )


@pytest.fixture
def isolated(fixture, tmp_path):
    import psutil

    f = fixture
    f.guard()
    parent = f.cp.m._offline(tmp_path)
    oc = f.collector.oc
    binary = f.host / "host" / f.cp.runner.bundle.seq.bundle.BINARY
    f.cp.Runtime(f.library, f.host).identity()
    original = oc._launch
    sizes = []

    with reward_capture.isolated_trace() as (delta, reader):
        def launch(*args, **kwargs):
            argv, env = original(*args, **kwargs)
            return argv, dict(env, **delta)

        drain = reader.drain

        def count():
            records = drain()
            sizes.append(len(records))
            return records

        reader.drain = count
        with (
            patch.object(oc, "_launch", launch),
            closing(oc.host(parent, binary)) as host,
            ExitStack() as storage,
        ):
            child = psutil.Process(host._proc.pid)
            assert child.ppid() == os.getpid()
            child.nice(psutil.IDLE_PRIORITY_CLASS)

            def student(lane):
                f.guard()
                c = f.collector.make_student(host, reader, lane, oc.Report(), oc.SaveCache())
                storage.callback(lambda: c.env.sidecar.close() if c.env.sidecar else None)
                return c

            yield student, sizes


def test_real_step_zero_handoff_preserves_all_clocks_and_is_independent(fixture):
    f = fixture
    f.guard()
    before = torch.get_rng_state().clone()
    placed = f.cp.materialize(f.restored, device="cpu")
    assert torch.equal(before, torch.get_rng_state())
    assert placed.rng.data_ptr() != f.restored.rng.data_ptr()
    inherited = dict(f.restored.learner.model.named_parameters())
    for k, p in placed.learner.model.named_parameters():
        slot = placed.learner.optimizer.state[p]
        original = f.restored.learner.optimizer.state[inherited[k]]
        assert p.data_ptr() != inherited[k].data_ptr()
        assert int(slot["step"]) == (0 if k in f.cp.model.MODEL_NEW else 258048)
        for name, value in slot.items():
            if isinstance(value, torch.Tensor):
                assert value.data_ptr() != original[name].data_ptr()
                assert torch.equal(value, original[name])
    for k in f.cp.model.MODEL_NEW:
        assert placed.ema[k].data_ptr() != f.restored.ema[k].data_ptr()
        assert placed.learner.ema5m[k].data_ptr() != f.restored.learner.ema5m[k].data_ptr()
    assert placed.learner.rows_for_update(6145) == 8192
    assert placed.learner.rate_for_update(6145) == 0.00015
    placed.learner.optimizer.state[placed.learner.model.actor.s16.action]["step"].add_(1)
    with pytest.raises(ValueError, match="unchanged"):
        f.cp.materialize(placed, device="cpu")


def test_resealed_bank_tickets_and_seeds_fail_closed(fixture):
    from schema14_bank import pack

    f = fixture
    f.guard()
    oc = f.collector.oc
    private = tuple(oc.build_private_vocab(oc._COMBAT_RUNTIME, combat_v2=True))
    entry, save = f.entry(275)
    pristine = json.loads(f.restored.bank)
    key, row = pristine["entries"][275]
    subset = dict(pristine, entries=[[key, row]], shells=[])
    f.cp._validate_bank(subset, private)
    for replacement in [
        dict(row, uses=-1), dict(row, born=6145), dict(row, seed="S15ALPHA"),
        dict(row, payload=pack(entry, replace(save, position=save.position - 1))),
        dict(row, payload=pack(entry, replace(save, seed="S15ALPHA"))),
    ]:
        with pytest.raises(ValueError):
            f.cp._validate_bank(dict(subset, entries=[[key, replacement]]), private)
    for bad in [["S15ALPHA"], [entry["seed"]] * 2]:
        with pytest.raises(ValueError, match="replay history"):
            f.cp._validate_bank(dict(subset, replayed=bad), private)


def _collect(f, c, n, *, inspect_panel=None):
    """Use the real queue, PCG64, private labels, public DAG, CRC and collector cut."""
    group = {c.lane: c}
    behavior = f.collector.behavior_for(f.blob, 6144, group, f.cp.m.SHAPE, f.library)
    rng = deepcopy(c._rng)
    with ExitStack() as storage:
        shards = f.collector.oc.Shards(storage)
        out, panel = f.collector.collect(
            group, c.practice.selection, shards, behavior, None, generation=6144,
            tickets=[], count=n, block_size=n, temperature=1.0, ready=lambda _: True,
        )
        from .learner import _validate_lane, _validate_panel
        result = pickle.loads(pickle.dumps(out[c.lane], protocol=5))
        _validate_lane(result, c.lane, 6144, n, False)
        rollout = f.cp.runner.Rollout(6144, n)
        storage.callback(rollout.close)
        rollout.accept(shards.descriptors)
        block = rollout.pop((c.lane, 0))
        key = (6144, c.lane, 0)
        public = forest.merge([block], [key], np.arange(n)).public(0, n)
        assert public.macro.tolist() == result["macro"].tolist()
        assert sum(panel.counts) == int((block.base.menus > 1).sum())
        sampled = pickle.loads(pickle.dumps(panel.samples, protocol=5))
        _validate_panel(
            {key: (d, logp) for bucket in sampled for _, key, d, logp in bucket},
            {c.lane: result},
        )
        for bucket in sampled:
            for _, (owner, position), d, logp in bucket:
                assert owner == c.lane and len(d.base.bindings) == len(logp)
                assert d.macro == result["macro"][position]
                assert result["logp"][position] == logp[result["choice"][position]]
        if inspect_panel is not None:
            inspect_panel(result, sampled)
        assert c.position == n and len(result["choice"]) == n
        assert np.isfinite(result["logp"]).all()
        rng.random(n)
        assert c._rng.bit_generator.state == rng.bit_generator.state
        return result


@pytest.mark.skipif("S16_ORIGINAL" not in os.environ, reason="Needs the original v6144 offline copy")
def test_real_private_critic_and_legal_scores_at_step_zero(fixture, isolated):
    from . import qualification

    f = fixture
    student, _ = isolated
    c = student(1)
    c.resume(f.cursors[1])

    def compare(result, panel):
        f.guard()
        data = sorted((pos, d) for bucket in panel for _, (_, pos), d, _ in bucket)
        positions = [pos for pos, _ in data]
        sample = tuple(d for _, d in data)
        private = tuple(torch.from_numpy(a[positions]).long() for a in result["private"])
        audit = qualification.step_zero(
            f.restored, os.environ["S16_ORIGINAL"], sample, native=True, private=private,
            auxiliary=torch.from_numpy(result["aux"][positions]),
        )
        assert audit["clock"] == 6144 and audit["source"] == SOURCE
        assert audit["private_critic"] and audit["probes"] and audit["legal"]
        assert audit["tracks"] == ["raw", "ema", "ema5m"]
        for track in audit["tracks"]:
            f.guard()
            actor = f.restored.actor(track)
            a = inference.Frozen(actor, native=True).predict(sample)
            b = inference.Frozen(actor, native=True, library=f.library).predict(sample)
            for name in ("logits", "probabilities", "legal"):
                assert np.array_equal(getattr(a, name), getattr(b, name))

    # The validated panel and private labels have their own serialized copies.
    # Release the simulator and collection buffers before loading both models.
    captured = []
    _collect(f, c, 8, inspect_panel=lambda result, panel: captured.append((result, panel)))
    c.env._host.close()
    (inputs,) = captured
    compare(*inputs)


@pytest.mark.parametrize("lane,count,practice,replay", [(1, 8, 0, 8), (3, 4, 4, 0), (15, 4, 0, 0)])
def test_resume_and_nonzero_collection(fixture, isolated, lane, count, practice, replay):
    student, sizes = isolated
    c = student(lane)
    cursor = fixture.cursors[lane]
    c.resume(cursor)
    base = streams.unwrap(c.checkpoint(), lane)
    for k in ("active", "rng", "practice", "private_hash"):
        assert base[k] == cursor.data[k]
    if lane == 3:
        assert sizes[0] == 11 and not c.env.student.lane.history.drops.seen
    result = _collect(fixture, c, count)
    assert (result["practice"], result["replay"]) == (practice, replay)
    if lane == 1:
        assert result["macro"].any()
    state = result["stream"]
    again = student(lane)
    again.restore(state)
    assert again.checkpoint() == state
    changed = deepcopy(state["public"])
    changed["steps"][0] = "0" * 64
    damaged = student(lane)
    with pytest.raises(ValueError, match="diverged at step 0"):
        damaged.restore(streams.wrap(state["base"], changed))
    assert damaged._partial and damaged.env.frame is None


@pytest.mark.skipif(
    os.environ.get("S16_ALL_LANES") != "1",
    reason="Requires a separate CPU window for replaying every real lane twice",
)
def test_all_migrated_cursors_and_republished_s16_trails(fixture, isolated):
    """Rebuild the real active prefix and then verify the entire S16 proof again."""
    student, sizes = isolated
    start = time.monotonic()
    frames = 0
    commanded = 0
    modes = dict(fresh=0, practice=0, replay=0, inactive=0)

    def checked(lane):
        c = student(lane)
        observe = c.env.student.observe

        def watch(*args, **kwargs):
            nonlocal frames
            frames += 1
            if frames % 16 == 0:
                fixture.guard()
                if time.monotonic() - start > 540:
                    pytest.fail("Exceeded the isolated all-lane replay window")
            return observe(*args, **kwargs)

        c.env.student.observe = watch
        return c

    for i, cursor in sorted(fixture.cursors.items()):
        original = deepcopy(cursor.data)
        c = checked(i)
        c.resume(cursor)
        state = c.checkpoint()
        assert streams.unwrap(state, i) == original == cursor.data
        mode = original["practice"]
        if original["active"] is None:
            assert state["public"] is None
            modes["inactive"] += 1
        else:
            if mode["active"] is not None:
                modes["practice"] += 1
            elif mode.get("gap", {}).get("seed") is not None:
                modes["replay"] += 1
            else:
                modes["fresh"] += 1
            commanded += original["step"]
            assert state["public"] == c.env.public_proof()
            assert len(state["public"]["steps"]) >= original["step"] + 1
            assert c.env.student.index is None
        again = checked(i)
        again.restore(state)
        assert again.checkpoint() == state
        assert again._rng.bit_generator.state == c._rng.bit_generator.state
        if (i + 1) % 4 == 0:
            print("verified lanes", i + 1, "frames", frames, "modes", modes, flush=True)
    assert commanded > 0 and min(modes[k] for k in ("practice", "fresh", "replay")) > 0
    assert sum(modes.values()) == 24 and frames >= 2 * commanded
    print("commands per replay", commanded, "frames", frames, "receipts", sum(sizes), flush=True)


@pytest.mark.skipif(
    os.environ.get("S16_REAL_GROUP") != "1",
    reason="Requires a separate CPU window for three pinned private hosts",
)
def test_interleaved_real_worker_group_and_multiblock_transport(fixture, tmp_path, monkeypatch):
    """Three fresh lanes use the real ready-first pipeline on one logical CPU."""
    import psutil
    from . import learner

    f = fixture
    oc = f.collector.oc
    binary = f.host / "host" / f.cp.runner.bundle.seq.bundle.BINARY
    parent = f.cp.m._offline(tmp_path)
    proc = psutil.Process()
    assert proc.nice() == psutil.IDLE_PRIORITY_CLASS
    f.cp.Runtime(f.library, f.host).identity()
    started = time.monotonic()
    frames = 0

    def watch(student):
        observe = student.env.student.observe

        def guarded(*a, **k):
            nonlocal frames
            frames += 1
            if frames % 16 == 0:
                f.guard()
                if time.monotonic() - started > 240:
                    pytest.fail("Exceeded the isolated group replay window")
            return observe(*a, **k)

        student.env.student.observe = guarded
        storage.callback(lambda: student.env.sidecar.close() if student.env.sidecar else None)

    # The non-reserved group has no live human-pool dependency.
    lanes, hosts, rng = {}, {}, {}
    report, cache, shared_templates = oc.Report(), oc.SaveCache(), {}
    count, width, generation = 12, 4, 6144
    monkeypatch.setenv("S15_EARLY_SEND", "1")
    with ExitStack() as storage:
        allowed = proc.cpu_affinity()
        storage.callback(proc.cpu_affinity, allowed)
        proc.cpu_affinity([allowed[-1]])
        for i in (6, 14, 22):
            f.guard()
            delta, reader = storage.enter_context(reward_capture.isolated_trace())
            original = oc._launch

            def launch(*args, **kwargs):
                argv, env = original(*args, **kwargs)
                return argv, dict(env, **delta)

            with patch.object(oc, "_launch", launch):
                host = storage.enter_context(closing(oc.host(parent, binary)))
            child = psutil.Process(host._proc.pid)
            assert child.ppid() == os.getpid()
            child.nice(psutil.IDLE_PRIORITY_CLASS)
            child.cpu_affinity([allowed[-1]])
            hosts[i] = host, reader
            c = lanes[i] = f.collector.make_student(
                host, reader, i, report, cache, templates=shared_templates
            )
            watch(c)
            c.resume(f.cursors[i])
            rng[i] = deepcopy(c._rng)
        shared = f.cp.runner.SharedMemory(create=True, size=len(f.blob))
        storage.callback(shared.close)
        shared.buf[:] = f.blob
        publication = shared.name, len(f.blob), zlib.crc32(f.blob)
        rollout = f.cp.runner.Rollout(generation, count)
        storage.callback(rollout.close)

        class Connection:
            phase = 0
            closed = False

            def recv(self):
                if self.phase == 1:
                    return generation, generation, publication, [], count, width, 1.0
                if self.phase == 2:
                    return self.keys
                assert self.phase == 3
                return None

            def send(self, msg):
                msg = pickle.loads(pickle.dumps(msg, protocol=5))
                if self.phase == 0:
                    assert msg == "ready"
                elif self.phase == 1:
                    output, shards, _, _, self.counts, priorities = msg
                    assert set(output) == set(lanes)
                    for lane, result in output.items():
                        learner._validate_lane(result, lane, generation, count, False)
                        assert result["practice"] == result["replay"] == 0
                    rollout.accept(shards)
                    rollout.lanes.update(output)
                    self.keys = {key for bucket in priorities for _, key in bucket}
                    assert len(self.keys) == sum(self.counts) > 0
                else:
                    assert self.phase == 2 and set(msg) == self.keys
                    learner._validate_panel(msg, rollout.lanes)
                    rollout.samples.update(msg)
                self.phase += 1

            def close(self):
                self.closed = True

        conn = Connection()
        f.collector.worker(conn, Event(), lanes, report, f.cp.m.SHAPE, f.library)
        assert conn.closed and conn.phase == 3 and len(rollout.blocks) == 9
        assert all(c.panel is None and c.dispatch is None and not c._partial for c in lanes.values())
        # Windows keeps the consumer mappings alive after the worker closes its own handles.
        for i, c in lanes.items():
            state = rollout.lanes[i]
            rng[i].random(count)
            assert c._rng.bit_generator.state == rng[i].bit_generator.state
            blocks = [rollout.pop((i, j)) for j in range(0, count, width)]
            keys = [(generation, i, j) for j in range(0, count, width)]
            order = np.arange(count)[::-1].copy()
            public = forest.merge(blocks, keys, order).public(0, count)
            np.testing.assert_array_equal(public.macro.numpy(), state["macro"][order])
            again = f.collector.make_student(*hosts[i], i, oc.Report(), oc.SaveCache())
            watch(again)
            again.restore(state["stream"])
            assert again.checkpoint() == state["stream"]
        assert not rollout.blocks and sum(len(r["choice"]) for r in rollout.lanes.values()) == 36
        print("checked group", sorted(lanes), "sampled", conn.counts, "frames", frames, flush=True)


def test_nested_practice_matches_full_prefix_and_rejects_resealed_proof(fixture, isolated):
    student, sizes = isolated
    entry, save = fixture.entry(275)
    assert len(entry["prefix"]) == 160
    assert "RELIC.GAMBLING_CHIP" in dict(save.relics)
    long = student(0)
    assert long.practice.start(deepcopy(entry))
    assert sizes[0] == 8 and not long.env.student.lane.history.drops.seen
    short = student(0)
    short.practice.cache.put(entry, save)
    start = len(sizes)
    assert short.practice.start(entry)
    assert short.practice.cache.stats["restores"] == 1 and sizes[start] == 0
    assert short.env.public_proof() == long.env.public_proof()
    assert short.env.public_snapshot() == long.env.public_snapshot()
    assert short._frame.state["decision"] == "card_select" and short._frame.state["in_combat"]
    assert short.env.source
    view, d = short.env.student.lane.last
    result = _collect(fixture, short, 1)
    assert result["practice"] == 1 and not result["terminal"][0]
    step = offline.recorded(view, d, int(result["choice"][0]))
    tail = short.env.student.lane.last[0]
    _, decisions = offline.practice(tail, steps=(step,))
    assert decisions[0].base.mode == 0
    with pytest.raises(ValueError, match="projection diverged"):
        offline.practice(tail, steps=(replace(step, proof="0" * 64),))
    replay = student(0)
    start = len(sizes)
    replay.restore(result["stream"])
    assert sizes[start] == 8 and replay.checkpoint() == result["stream"]
    assert replay._frame.state["subset_progress"]["cursor"] == 1


def test_real_chained_terminal_and_every_intermediate_result(fixture, isolated):
    student, sizes = isolated
    c = student(0)
    entry, save = fixture.entry(9)
    assert entry["group"][:3] == [3, "Boss", 1] and len(entry["prefix"]) == 691
    entry["chain"] = True  # Original curriculum.Report.take rule for this group.
    practice, lane = c.practice, c.env
    practice.cache.put(entry, save)
    assert practice.start(entry)
    old = lane.frame
    policy = inference.Frozen(fixture.restored.actor("ema5m"), native=True, library=fixture.library)
    start = len(sizes)
    second = None
    wire = []
    accepted = lane.student.dispatched

    def remember(i, command):
        accepted(i, command)
        wire.append(command.kind)

    lane.student.dispatched = remember
    for i in range(1, 135):
        if i % 12 == 0:
            fixture.guard()
        view, decision = lane.student.lane.last
        assert decision.base.mode == 0 and combat(lane.frame.state)
        pick, = policy.choose((view,), (decision,))
        after = practice.bridge(lane.step(pick.command))
        if second is None and practice.second is not None:
            second = i
            with pytest.raises(ValueError, match="Stale"):
                practice.bridge(old)
            with pytest.raises(ValueError, match="Expired"):
                lane.step(old.actions[0])
            assert lane.frame is after
    assert second == 42 and after.done and after.won and lane.public_decision is None
    assert len(wire) == 135 and wire.count("select_map_node") == 1
    assert sum(sizes[start:]) == 2
    saved, proof = lane.snapshot(), lane.public_proof()
    assert len(saved["choices"]) == 134 and len(proof["steps"]) == 136
    commands = tuple(wire)
    wire.clear()
    start = len(sizes)
    with lane.verify_replay(proof):
        assert practice.restore_active(entry, saved)
    assert sizes[start] == 20 and sum(sizes[start + 1:]) == 2
    assert tuple(wire) == commands and lane.public_proof() == proof
