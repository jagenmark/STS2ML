"""CPU-only contracts for live overlap, checkpoint integrity and restart."""

from dataclasses import replace
from types import SimpleNamespace
import pickle
import json

import numpy as np
import pytest
import torch
from schema14_curriculum import Bank

from .. import overlap_runner as runner
from ..accelerated import FastRows
from ..model import AuxController
from ..native_actor import Staged
from ..overlap_collect import ForestBlock, Panel, menu_state
from ..packed_batch import collate
from ..packed_model import PackedSchema15Model
from ..projection import dynamic, numeric
from .fixtures import fight, view, event


def test_live_ema_archive_grid(tmp_path):
    journal = SimpleNamespace(train=tmp_path, sid="first")
    for version in range(52, 130):
        if version == 99:
            journal.sid = "resumed"
        runner.archive_live_ema(journal, version, {"weight": torch.tensor(version)})
    folder = tmp_path / "ema"
    assert set(folder.glob("*/*.pt")) == {folder / "first/v64.pt", folder / "resumed/v128.pt"}
    saved = torch.load(folder / "resumed/v128.pt", weights_only=True)
    assert saved["version"] == saved["ema"]["weight"].item() == 128


def test_gift_variables_and_upgraded_display():
    items = []
    data = dynamic(dict(Card="Backstab+", Curses=1, Sacrifices=1, CombatCount=2), items=items)
    numeric("option", data)
    assert items[0].identity == "CARD.BACKSTAB"
    assert items[0].fields["upgrades"] == 1
    assert items[0].prior.level == 1
    with pytest.raises(ValueError):
        dynamic(dict(Card="Unknown+"), items=[])


def test_sea_glass_display_marker():
    from ..overlap_collect import student_event
    from ..projection import option

    raw = dict(
        text_key="OROBAS.pages.INITIAL.options.SEA_GLASS", vars={"Character": 0, "Cards": 15}
    )
    state = dict(event_id="EVENT.OROBAS", options=[raw, dict(text_key="PROCEED")])
    adapted = student_event(state)
    clean = dict(raw, vars={"Cards": 15})
    assert adapted["options"] == [clean, state["options"][1]]
    assert raw["vars"]["Character"] == 0
    assert option(adapted["options"][0], [], {}, "OROBAS") == option(clean, [], {}, "OROBAS")
    assert student_event(dict(state, event_id="NEOW"))["options"][0] is raw
    for unexpected in (1, "Silent", None, False):
        with pytest.raises(ValueError, match="character marker"):
            student_event(dict(state, options=[dict(raw, vars={"Character": unexpected})]))


@pytest.mark.parametrize(
    "title,level",
    [("Dingy Dagger", 0), ("Dingy Dagger+2", 2), ("Fine Dagger+3", 3), ("Pristine Dagger+8", 8)],
)
def test_bridge_display_level(title, level):
    from ..overlap_collect import project_student
    from ..static_prior import DAGGER
    from .fixtures import commands

    raw = dict(
        text_key="SLIPPERY_BRIDGE.pages.INITIAL.options.OVERCOME", vars={"RandomCard": title}
    )
    state = dict(
        decision="event_choice",
        event_id="EVENT.SLIPPERY_BRIDGE",
        player=dict(deck=[dict(id=DAGGER, upgrades=level)]),
        options=[raw, dict(text_key="PROCEED")],
    )
    actions = commands(state)
    d = project_student(state, actions, calculate=True)
    assert tuple(actions) == d.bindings and raw["vars"]["RandomCard"] == title
    (option,) = [
        r
        for r in d.board
        if r.role == "option"
        and r.children
        and any(c.relation == "vars.randomcard" for c in r.children)
    ]
    (card,) = [r for r in option.children if r.relation == "vars.randomcard"]
    assert card.identity == DAGGER and card.prior.level == level
    assert card.fields.get("upgrades", 0) == level
    with pytest.raises(ValueError, match="public deck"):
        project_student(dict(state, player={}), actions)
    raw["vars"]["RandomCard"] = "Fine Dagger+2"
    with pytest.raises(ValueError, match="display level"):
        project_student(state, actions)


@torch.no_grad()
def test_worker_forest_and_abi():
    torch.set_num_threads(1)
    model = PackedSchema15Model()
    a = view(fight(), calculate=True)
    b = replace(view(event()), event_bias=(0.125, -0.25))
    rows = [a, b, b, replace(a, mode=0), a, b]
    assert menu_state(a) == menu_state(pickle.loads(pickle.dumps(a)))
    assert menu_state(a) != menu_state(replace(a, mode=0))
    wire = pickle.loads(pickle.dumps(ForestBlock(rows), protocol=5))
    for start, end in ((0, 6), (0, 3), (3, 6), (1, 3), (3, 4)):
        pub = wire.public(start, end)
        ref = collate(rows[start:end]).public
        assert torch.equal(pub.legal, ref.legal)
        torch.testing.assert_close(
            model.policy(pub).logits, model.policy(ref).logits, atol=2e-6, rtol=1e-5
        )
    cache = FastRows(lambda value: json.dumps(value).encode())
    for d in (a, b):
        old = Staged(d)
        new = Staged.accelerated(d, cache)
        for k in old.nodes.dtype.names:
            if k != "prior":
                np.testing.assert_array_equal(old.nodes[k], new.nodes[k])

        def gathered(s):
            table = s.arrays[7].view(np.float32).reshape(-1, 128)
            return np.vstack((table, np.zeros((1, 128))))[s.nodes["prior"]]

        np.testing.assert_array_equal(gathered(old), gathered(new))
        for i, (left, right) in enumerate(zip(old.arrays, new.arrays, strict=True)):
            if i not in (0, 7):
                assert left.tobytes() == right.tobytes()


def test_panel_and_cuts():
    panel = Panel(1, 5)
    for i in range(600):
        panel.offer(i % 2, (5, i), i, [1.0, 2.0, 3.0])
        panel.offer(False, (5, i), i, [0.0])
    assert panel.counts == [300, 300]
    for bucket in panel.samples:
        assert len({k for _, k, _, _ in bucket}) == 128
        for _, _, _, logp in bucket:
            assert np.exp(logp).sum() == pytest.approx(1)
    cuts, succ = runner.successors(np.array([False, True, False, False, False, True]), 3)
    assert cuts.tolist() == [False, True, True, False, False, True]
    assert succ.tolist() == [1, 0, 6, 4, 5, 0]


def test_restart_checks(monkeypatch):
    ok = [15, 26, 15]
    readings = iter([ok, ok, [15, 25, 15], ok, ok, ok, ok])
    monkeypatch.setattr(runner, "isolated", lambda: None)
    monkeypatch.setattr(runner, "free", lambda: next(readings))
    monkeypatch.setattr(runner, "sleep", lambda _: None)
    assert runner.restart_gate() == [ok] * 4
    assert next(readings, None) is None
    assert runner.safe([4, 7.5, 15], runner.OPERATING)
    assert not runner.safe([4, 7.49, 15], runner.OPERATING)
    assert not runner.recycle(0, 63, 7 * runner.GIB)
    assert runner.recycle(0, 64, 7 * runner.GIB)
    assert runner.recycle(64, 320, 0)


def test_publication_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("STS2_S14_GAP", "gap-v4")

    def fresh():
        model = torch.nn.Linear(2, 2)
        return SimpleNamespace(
            model=model,
            controller=AuxController(9),
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-5 + 4e-5, eps=1e-5),
        )

    a = fresh()
    a.model(torch.ones(1, 2)).sum().backward()
    a.optimizer.step()
    for entry in a.optimizer.state.values():
        entry["step"].fill_(64 * 24)
    a.controller.completed = 64
    a.controller.control.microbatches = 64 * runner.ROWS * 2 // 512
    ema = {k: x.clone() * 0.5 for k, x in a.model.state_dict().items()}
    streams = {i: dict(lane=i) for i in range(24)}
    group = SimpleNamespace(streams=streams, bank=Bank(None, 64))
    shape = runner.SHAPES[0]
    receipt = runner.publish(tmp_path, shape, 512, a, ema, group)
    with pytest.raises(FileExistsError):
        runner.publish(tmp_path, shape, 512, a, ema, group)
    b = fresh()
    restored = {k: torch.zeros_like(x) for k, x in ema.items()}
    bank, replayed, proof = runner.restore(tmp_path, shape, 512, b, restored)
    assert bank.generation == 64 and replayed == streams
    assert proof["hashes"] == receipt["contract"]["hashes"]
    from .. import manifest

    assert receipt["contract"]["execution_fingerprint"] == manifest.execution_fingerprint()
    with monkeypatch.context() as patch:
        patch.setattr(manifest, "execution_fingerprint", lambda: "0" * 64)
        with pytest.raises(ValueError, match="Incompatible"):
            runner.restore(tmp_path, shape, 512, b, restored)
    assert b.controller.state_dict() == a.controller.state_dict()
    assert all(torch.equal(restored[k], x) for k, x in ema.items())
    with pytest.raises(ValueError, match="Incompatible"):
        runner.restore(tmp_path, shape, 256, b, restored)
    with (tmp_path / "v64.pt").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="digest"):
        runner.restore(tmp_path, shape, 512, b, restored)


def test_public_basic_disambiguation():
    from ..projection import displayed_item

    def basic(hero):
        return SimpleNamespace(role="deck", identity="CARD.STRIKE_" + hero)

    s = basic("SILENT")
    assert displayed_item("Strike+", "CARD", [s, s]) == (s.identity, {"upgrades": 1})
    with pytest.raises(ValueError, match="ambiguous"):
        displayed_item("Strike", "CARD", [s, basic("DEFECT")])


def test_timing_and_selection():
    from ..watch import summarize, choose, ARMS

    rows = [
        dict(
            start_time=i * 24,
            version=i + 1,
            rows=runner.ROWS,
            epochs=2,
            steps=24,
            nonfinite=0,
            practice=10000,
            seed_replay=3000,
            fresh=runner.ROWS - 13000,
            panel=[{}] * 3,
            lag=int(i > 0),
            micro=512,
            target=1024,
            gap={"gap_explore_rows": 24576},
            overlap=i < 33,
            learner_last=i % 2,
            learner_s=21,
            next_collect_s=23,
            stage_and_target_s=2,
            shard_bytes=1024,
            panel_bytes=100,
        )
        for i in range(34)
    ]
    data = dict(
        updates=rows,
        memory=dict(min_ram_commit_disk_gib=[4, 8, 15], peak_private_bytes=4 * runner.GIB),
        micro=512,
    )
    timed = summarize(data)
    assert timed["decisions_s"] == 4096 and timed["learner_last"] == 0.5
    results = {k: dict(timed) for k in ARMS}
    results[ARMS[2]]["decisions_s"] = 4250
    assert choose(results) == ARMS[0]
    results[ARMS[2]]["decisions_s"] = 4550
    assert choose(results) == ARMS[2]
    for v in results.values():
        v["floor_pass"] = False
    assert choose(results) is None
    rows[4]["steps"] = 23
    with pytest.raises(ValueError):
        summarize(data)


def test_watcher_continues_only_compatible_arms(tmp_path, monkeypatch):
    from .. import watch, bundle
    from ..manifest import manifest_hash, execution_fingerprint
    from ..native_actor import DLL

    monkeypatch.setattr(watch, "ROOT", tmp_path)
    monkeypatch.setattr(watch, "archive_logs", lambda folder: None)
    arms = []

    def launch(folder, i, micro, count):
        arms.append(i)
        if i == 2 and len(arms) == 2:
            raise TimeoutError("preflight")
        return dict(
            manifest=manifest_hash(),
            execution_fingerprint=execution_fingerprint(),
            native=runner.digest(DLL),
            bundle=bundle.SIGNATURE,
            shape=watch.SHAPES[i] if i < 3 else None,
            micro=micro,
        ), 1.0

    monkeypatch.setattr(watch, "launch", launch)
    monkeypatch.setattr(watch, "summarize", lambda data: dict(floor_pass=False))
    with pytest.raises(TimeoutError):
        watch.qualify("initial", 512)
    with pytest.raises(ValueError):
        watch.qualify("retry", 256, resume=True)
    from .. import manifest

    with monkeypatch.context() as patch:
        patch.setattr(manifest, "execution_fingerprint", lambda: "0" * 64)
        with pytest.raises(ValueError, match="Cannot continue"):
            watch.qualify("retry", 512, resume=True)
    watch.qualify("retry", 512, resume=True)
    assert arms == [0, 2, 2, 1, 3]
    evidence = json.loads((tmp_path / "qualification.json").read_bytes())
    assert evidence["status"] == "failed_floor"
    assert len(evidence["runs"]) == 4 and not evidence["production_shape"]


def test_watcher_preserves_worker_error(tmp_path, monkeypatch):
    from .. import watch

    def fail(name, *args):
        (tmp_path / (name + ".log")).write_bytes(b"Traceback\r\nValueError: bad row\r\n\r\n")
        raise watch.subprocess.CalledProcessError(1, ["child"])

    monkeypatch.setattr(watch, "ROOT", tmp_path)
    monkeypatch.setattr(watch, "launch", fail)
    with pytest.raises(watch.subprocess.CalledProcessError):
        watch.qualify("fail", 512)
    evidence = json.loads((tmp_path / "qualification.json").read_bytes())
    assert evidence["reason"] == "ValueError: bad row"


def test_logs_remain_verifiable(tmp_path, monkeypatch):
    import gzip
    from .. import watch

    monkeypatch.setattr(watch, "ROOT", tmp_path)
    path = tmp_path / "arm" / "lane-0" / "engine.log"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"engine messages")
    watch.archive_logs(path.parent.parent)
    assert gzip.decompress(path.with_suffix(".log.gz").read_bytes()) == b"engine messages"


@pytest.mark.parametrize("early", [False, True])
def test_pipeline_restores_and_tail(monkeypatch, early):
    from collections import deque
    from itertools import count

    from schema14_collect import Prepared
    from schema14_workers import _NativeQueue, _interleaved
    from .. import overlap_collect

    pipeline = overlap_collect.pipeline
    monkeypatch.setenv("S15_EARLY_SEND", str(int(early)))
    clock = count(step=600_000)
    monkeypatch.setattr(overlap_collect, "perf_counter_ns", lambda: next(clock))

    class FakeQueue(_NativeQueue):
        def __init__(self):
            self.closed = False

        def start(self, actor, event):
            return event.batch

        def finish(self, menus):
            return [token for _, _, token in menus]

        def close(self):
            self.closed = True

    def simulate(optimized):
        log = []
        report = SimpleNamespace(new=[deque(maxlen=13)], results=[])
        probes = iter(range(10000))

        class FakeLane:
            dispatch = None

            def __init__(self, i):
                self.i = i

            def pending_collection(self, count, behavior, **kwargs):
                rows = []
                for j in range(count):
                    report.results.append((self.i, j))
                    report.new[0].append((self.i, j))
                    if self.i == 0 and j in (2, 15, 30):
                        yield "restore"
                    if self.dispatch is not None:
                        self.dispatch()
                    action = yield Prepared((self.i, j), None)
                    assert action == (self.i, j)
                    log.append(action)
                    rows.append(action)
                    yield
                report.results.append((self.i, count))
                yield rows

            def checkpoint(self):
                return len(log)

        lanes = {i: FakeLane(i) for i in range(3)}
        queue = FakeQueue()
        args = lanes, 32, SimpleNamespace(actor=None)
        result = list(
            pipeline(*args, None, queue, report, lambda lane: next(probes) % 4 != lane.i)
            if optimized
            else _interleaved(*args, None, None, queue)
        )
        assert queue.closed
        assert all(lane.dispatch is None for lane in lanes.values())
        return sorted(log), result, list(report.results), list(report.new[0])

    assert simulate(True) == simulate(False)


def test_panel_independent_of_host_latency():
    def collect(order):
        panel = Panel(4, 2)
        for lane in order:
            for position in range(512):
                panel.offer(position % 2, (lane, position), None, [1.0, 0.0])
        return [sorted((p, k) for p, k, _, _ in bucket) for bucket in panel.samples]

    assert collect([2, 10, 18]) == collect([18, 2, 10])


def test_sidecar_at_eof_and_restore_prefix(tmp_path, monkeypatch):
    from .. import overlap_collect as oc

    path = tmp_path / "selectors.jsonl"
    monkeypatch.setattr(oc.SequenceLane, "_publish", lambda self, state: state)
    monkeypatch.setattr(oc, "decode", lambda raw, state: raw["serial"])
    lane = oc.Lane.__new__(oc.Lane)
    lane._host = SimpleNamespace(side=path, close=lambda: None)
    state = {"decision": "card_select"}
    path.write_bytes(b'{"serial":1}\n')
    try:
        lane._publish(state)
        reader = lane.sidecar
        assert lane.source == 1
        lane._publish(dict(state, subset_progress={"cursor": 1}))
        assert lane.source == 1
        with pytest.raises(ValueError, match="Missing selector"):
            lane._publish(state)
        with path.open("ab") as f:
            f.write(b'{"serial":2}\n{"serial":3}\n')
        lane._publish(state)
        assert lane.source == 3 and reader is lane.sidecar
        with path.open("ab") as f:
            f.write(b'{"serial":5}\n')
        with pytest.raises(ValueError, match="serial gap"):
            lane._publish(state)
    finally:
        lane.close()
    assert reader.closed


def test_public_routes_are_lane_local_and_replayable():
    from ..calc import Facts, values
    from ..overlap_collect import Lane, project_student

    player = dict(hp=20, max_hp=70, relics=[dict(id="RELIC.PANTOGRAPH")])
    nodes = [
        dict(row=i, col=0, type=kind, children=[dict(row=i + 1, col=0)] if i < 4 else [])
        for i, kind in enumerate(("RestSite", "Elite", "RestSite", "Boss"), 1)
    ]

    def screen(i):
        decision = "map_select" if i % 2 == 0 else "rest_site" if i in (1, 5) else "combat_play"
        ctx = dict(
            act=1, floor=(i + 1) // 2, room_type="Map" if i % 2 == 0 else nodes[i // 2]["type"]
        )
        state = dict(decision=decision, context=ctx, player=player)
        if decision == "map_select":
            state["choices"] = [nodes[i // 2]]
        elif decision == "rest_site":
            state["options"] = [dict(option_id="HEAL")]
        else:
            state.update(hand=[], enemies=[])
        return state

    class Host:
        def reset(self, seed):
            self.i = 0
            return screen(self.i)

        def request(self, cmd):
            return dict(type="map", context=screen(self.i)["context"], rows=[[n] for n in nodes])

        def step(self, cmd):
            self.i += 1
            return screen(self.i)

    def project(lane):
        f = lane.frame
        d = project_student(f.state, f.actions, calculate=True, facts=lane.route_facts(Facts()))
        return values(d.board[d.refs[0][0]])

    lane, other = Lane(Host()), Lane(Host())
    lane.reset("seed")
    other.reset("seed")
    lane.step(lane.frame.actions[0])
    assert project(lane)["rest.upcoming"] == 0
    lane.step(lane.frame.actions[0])
    assert project(lane)["route.covered"] == 1 and project(lane)["route.all_covered"] == 1
    assert not other.route.memory.fire
    other.restore(lane.snapshot())
    assert project(lane) == project(other)
    lane.step(lane.frame.actions[0])
    assert not lane.route.memory.fire
    lane.step(lane.frame.actions[0])
    lane.step(lane.frame.actions[0])
    other.restore(lane.snapshot())
    assert project(lane)["rest.upcoming"] == project(other)["rest.upcoming"] == 25
    assert "rest.upcoming" not in values(view(screen(5), calculate=True).board[-1])


def test_unknown_room_history_and_mask():
    from ..routes import RouteHistory
    from ..calc import values

    node = dict(row=1, col=0, type="Unknown", children=[dict(row=2, col=0)])
    s = dict(
        decision="map_select",
        context=dict(act=1),
        choices=[node],
        player={},
        map_rows=[[node], [dict(row=2, col=0, type="Boss")]],
    )
    history = RouteHistory()
    history.observe(s)
    action = view(s).bindings[0]
    history.advance(s, action, dict(context=dict(room_type="Shop")))
    assert history.memory.shop and history.memory.odds == (20, 4, 3)
    history.advance(s, action, dict(context=dict(room_type="Event")))
    assert not history.memory.shop and history.memory.odds == (30, 6, 3)
    history.advance(s, action, {})
    assert history.memory.odds is None
    d = view(s, calculate=True)
    root = values(d.board[d.refs[0][0]])
    assert not {"route.covered", "route.all_covered", "odds.Event"} & root.keys()


def test_private_recycle_headroom_and_empty_panel(monkeypatch):
    from ..packed_learner import FixedPanel

    monkeypatch.setattr(runner, "isolated", lambda: None)
    monkeypatch.setattr(runner, "free", lambda: [20, 30, 40])
    monitor = runner.Monitor(None)
    monitor.process = SimpleNamespace(memory_info=lambda: SimpleNamespace(private=private))
    private = 7 * runner.GIB + 1
    monitor.sample()
    assert runner.recycle(0, 64, private)
    private = int(7.5 * runner.GIB)
    with pytest.raises(RuntimeError, match="guard tripped"):
        monitor.sample()
    with pytest.raises(ValueError, match="Empty fixed panel"):
        FixedPanel(None, (), (), (0, 0), None, None).score(None)


def test_large_panel_fp64_normalization():
    panel = Panel(1, 0)
    logits = np.random.default_rng(515).normal(0, 12, 1024).astype(np.float32)
    panel.offer(1, (0, 0), None, logits)
    logp = panel.samples[1][0][-1]
    expected = torch.from_numpy(logits).double().log_softmax(0).float()
    np.testing.assert_array_equal(logp, expected.numpy())
    assert abs(torch.from_numpy(logp).logsumexp(0)) <= 2e-6


@pytest.mark.parametrize("heads", (4, 6))
def test_rocm_board_read_shapes_on_cpu(monkeypatch, heads):
    from .. import packed_model

    def apply(q, k, v, menu, memory):
        assert q.shape == (1, 3, heads, 64)
        assert k.shape == v.shape == (1, 5, heads, 64)
        return q

    monkeypatch.setattr(packed_model._BoardRead, "apply", apply)
    q = torch.randn(3, heads * 64)
    assert torch.equal(packed_model._board_read(q, torch.randn(5, 2 * heads * 64), None, None), q)
