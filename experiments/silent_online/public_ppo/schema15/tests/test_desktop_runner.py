"""CPU contract tests for Schema 15 low-RAM desktop mode."""

from __future__ import annotations

import json
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import pickle
import sys
import zlib

import numpy as np
import pytest

from .. import desktop_runner as dr
from ..manifest import execution_fingerprint, manifest_hash
from ..overlap_collect import FreshBank


def _fake_desktop_worker(conn, cancel, folder, group, shape, streams, frozen=None, *, fresh_only=False):
    """Minimal spawn-safe fake worker exercising the exact DesktopGroups wave protocol."""
    lane_dir = Path(folder) / f"lane-fake-g{group}"
    lane_dir.mkdir(exist_ok=True)
    (lane_dir / "engine.log").write_bytes(b"fake-log")
    conn.send("ready")
    job = conn.recv()
    if job is None:
        return
    version, generation, publication, tickets, count, target, temperature = job
    lanes = {}
    desc = {}
    shms = []
    # 3 lanes per group: i, i+8, i+16
    for i in range(group, 24, 8):
        raw = pickle.dumps({"lane": i, "v": version})
        shm = SharedMemory(create=True, size=len(raw))
        shm.buf[: len(raw)] = raw
        shms.append(shm)
        desc[(i, 0)] = (shm.name, len(raw), zlib.crc32(raw))
        lanes[i] = dict(
            choice=np.zeros(count, dtype=np.int64),
            reward=np.zeros(count, dtype=np.float32),
            terminal=np.zeros(count, dtype=bool),
            logp=np.zeros(count, dtype=np.float32),
            macro=np.zeros(count, dtype=bool),
            aux=np.zeros((count, 12), dtype=np.float32),
            practice=0,
            replay=0,
            episodes=[],
            stream=dict(lane=i, last_version=version, wave_group=group),
        )
    # 20 priority items per domain so global top-128 merge across 8 groups is tested
    keys = [
        [(group * 1000 + k, (group, 0, k)) for k in range(20)],
        [(group * 1000 + k, (group, 1, k)) for k in range(20)],
    ]
    counts = [20, 20]
    metrics = {} if fresh_only else {"gap_fresh_rows": 0, "gap_target_rows": count if group < 6 else 0}
    conn.send((lanes, desc, dict(used=[], new=[], results=[]), metrics, counts, keys))
    requested = conn.recv()
    if requested is None:
        return
    samples = {}
    for d in (0, 1):
        for _, k in keys[d]:
            if k in requested:
                samples[k] = ({"k": k}, np.zeros(2, dtype=np.float32))
    conn.send(samples)
    # Wait for close signal so parent has already called batch.accept(desc)
    conn.recv()
    for shm in shms:
        shm.close()


class _FakeMonitor:
    def __init__(self, cancel):
        self.cancel = cancel
        self.failure = None

    def check(self):
        if self.failure:
            raise self.failure


def test_desktop_preserves_manifest_and_execution_fingerprint():
    from ..manifest import EXECUTION_FILES

    assert "desktop_runner.py" not in EXECUTION_FILES
    assert manifest_hash() == "0ac4a4e323fd5c1890c65614dc146034682c2ff985ef413a674a9f1d585d8cda"
    assert execution_fingerprint() == "fbdd9210c2208d0bfecc2807415d6b283c151f410a3318d50f9dd0c414ff739c"


def test_desktop_groups_waves_kl_merge_and_lane_cleanup(tmp_path):
    cancel = mp.get_context("spawn").Event()
    monitor = _FakeMonitor(cancel)
    bank = FreshBank(None, 0)
    groups = dr.DesktopGroups(
        tmp_path,
        dr.SHAPES[1],
        monitor,
        bank,
        {},
        active_groups=2,
        worker_fn=_fake_desktop_worker,
    )
    with groups:
        batch = groups.collect(version=7, actor=b"actor-bytes", count=4, target=4, temperature=1.0)
        try:
            # All 24 lanes collected across 4 waves of 2 groups
            assert set(batch.lanes) == set(range(24))
            assert set(groups.streams) == set(range(24))
            for i in range(24):
                assert groups.streams[i]["last_version"] == 7
                # SharedMemory blocks remain readable after wave workers exited
                obj = batch.pop((i, 0))
                assert obj == {"lane": i, "v": 7}
            # Global KL panel top-128 per domain (total 256 out of 8*20*2=320)
            assert batch.counts == [160, 160]
            assert len(batch.samples) == 256
            # Every wave's temp lane-* folder was cleaned immediately
            assert [p for p in tmp_path.iterdir() if p.name.startswith("lane-")] == []
        finally:
            batch.close()


def test_desktop_restart_gate_respects_stop_and_thresholds(tmp_path, monkeypatch):
    monkeypatch.setattr(dr, "isolated", lambda: None)
    monkeypatch.setattr(dr, "sleep", lambda _s: None)
    monkeypatch.setattr(dr, "free", lambda: [6.0, 10.0, 20.0])
    samples = dr.desktop_restart_gate(tmp_path, timeout=5.0)
    assert len(samples) == 4

    # STOP exits immediately even if RAM is low
    (tmp_path / "STOP").write_text("pause", encoding="utf-8")
    monkeypatch.setattr(dr, "free", lambda: [3.0, 5.0, 20.0])
    with pytest.raises(InterruptedError, match="Live training paused"):
        dr.desktop_restart_gate(tmp_path, timeout=5.0)


def test_desktop_monitor_and_trim(monkeypatch):
    cancel = mp.get_context("spawn").Event()
    monkeypatch.setattr(dr, "isolated", lambda: None)
    monkeypatch.setattr(dr, "free", lambda: [2.5, 5.0, 20.0])
    mon = dr.DesktopMonitor(cancel)
    mon.sample()
    assert mon.samples == 1

    monkeypatch.setattr(dr, "free", lambda: [1.2, 5.0, 20.0])
    with pytest.raises(RuntimeError, match="Helmer desktop guard tripped"):
        mon.sample()

    res = dr.trim_desktop_memory(None)
    assert "win32" in res and res["win32"]["rss_before"] > 0


def test_supervisor_desktop_ram_yield_classification(tmp_path, monkeypatch):
    scripts_dir = Path(__file__).resolve().parents[5] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import schema15_live_supervisor as sup

    monkeypatch.setattr(sup, "LIVE", tmp_path)
    monkeypatch.setattr(sup, "free_disk_gib", lambda: 25.0)

    # Desktop RAM guard -> graceful yield
    (tmp_path / "resume.json").write_text(
        json.dumps({"error": "Helmer desktop guard tripped: free=[1.7, 4.0, 25.0] private=3.1"}),
        encoding="utf-8",
    )
    assert sup.is_desktop_ram_yield(tmp_path) is True

    # Low disk -> NOT a RAM yield (must still escalate!)
    monkeypatch.setattr(sup, "free_disk_gib", lambda: 14.5)
    assert sup.is_desktop_ram_yield(tmp_path) is False

    # Nonfinite -> NEVER a RAM yield (must stop & escalate!)
    monkeypatch.setattr(sup, "free_disk_gib", lambda: 25.0)
    (tmp_path / "resume.json").write_text(
        json.dumps({"error": "Nonfinite loss detected"}),
        encoding="utf-8",
    )
    assert sup.is_desktop_ram_yield(tmp_path) is False


def test_desktop_stage_matches_mix_stage_exact(tmp_path, monkeypatch):
    import torch
    from types import SimpleNamespace
    from .. import mix
    from ..overlap_collect import ForestBlock
    from ..overlap_runner import Rollout
    from ..packed_learner import ScratchLearner
    from ..packed_model import PackedSchema15Model
    from .fixtures import event, fight, view

    monkeypatch.setattr(mix, "MICRO", 32)
    count = 64
    combat, macro = view(fight(), calculate=True), view(event())

    def make_batch():
        batch = Rollout(512, count)
        batch.pop = batch.blocks.pop
        for lane in range(24):
            rows = [macro if (lane + j) % 3 == 0 else combat for j in range(count)]
            choices = torch.tensor([j % len(row.menu) for j, row in enumerate(rows)])
            cut = macro if lane % 5 == 0 else None
            private = np.ones((2, count + int(cut is not None), 1 + lane % 3), np.int16)
            private[0, :, 0] = lane + 1
            aux = np.zeros((count, 12), np.float32)
            aux[:, 0] = lane * count + np.arange(count)
            batch.lanes[lane] = dict(
                macro=np.array([r.macro for r in rows]),
                choice=choices.numpy(),
                aux=aux,
                private=private,
                cut=cut,
            )
            batch.blocks[lane, 0] = ForestBlock(rows)
        return batch

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(515)
        learner = ScratchLearner(PackedSchema15Model(dr.SHAPES[1]))
    mon = SimpleNamespace(check=lambda: None)
    tr_ref, perm_ref, pred_ref, dom_ref = mix.stage(make_batch(), learner, mon, "cpu")
    stage_dir = tmp_path / "stage"
    paths_desk, perm_desk, pred_desk, dom_desk = dr.desktop_stage(
        make_batch(), learner, mon, "cpu", stage_dir
    )
    assert len(paths_desk) == len(tr_ref)
    assert all(p.is_file() for p in paths_desk)
    loaded0 = torch.load(paths_desk[0], map_location="cpu", weights_only=False)
    assert torch.equal(loaded0.choices, tr_ref[0].choices)
    assert torch.equal(loaded0.aux, tr_ref[0].aux)
    assert torch.equal(perm_desk, perm_ref)
    assert torch.equal(dom_desk, dom_ref)
    torch.testing.assert_close(pred_desk, pred_ref, atol=0.0, rtol=0.0)
