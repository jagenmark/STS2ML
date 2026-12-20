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


def test_gift_variables_and_upgraded_display():
    items = []
    data = dynamic(dict(Card="Backstab+", Curses=1, Sacrifices=1, CombatCount=2), items=items)
    numeric("option", data)
    assert items[0].identity == "CARD.BACKSTAB"
    assert items[0].fields["upgrades"] == 1
    assert items[0].prior.level == 1
    with pytest.raises(ValueError):
        dynamic(dict(Card="Unknown+"), items=[])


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
    from ..manifest import manifest_hash

    monkeypatch.setattr(watch, "ROOT", tmp_path)
    monkeypatch.setattr(watch, "archive_logs", lambda folder: None)
    arms = []

    def launch(folder, i, micro, count):
        arms.append(i)
        if i == 2 and len(arms) == 2:
            raise TimeoutError("preflight")
        return dict(
            manifest=manifest_hash(),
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
    watch.qualify("retry", 512, resume=True)
    assert arms == [0, 2, 2, 1, 3]
    evidence = json.loads((tmp_path / "qualification.json").read_bytes())
    assert evidence["status"] == "failed_floor"
    assert len(evidence["runs"]) == 4 and not evidence["production_shape"]


def test_logs_remain_verifiable(tmp_path, monkeypatch):
    import gzip
    from .. import watch

    monkeypatch.setattr(watch, "ROOT", tmp_path)
    path = tmp_path / "arm" / "lane-0" / "engine.log"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"engine messages")
    watch.archive_logs(path.parent.parent)
    assert gzip.decompress(path.with_suffix(".log.gz").read_bytes()) == b"engine messages"
