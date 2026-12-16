"""Verify pause ownership, result fingerprints and public packet partitioning without a job."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/archive/perf_legacy"))
    import perf07_window
    import perf07_workers
    return perf07_window, perf07_workers


def test_maintenance_owner_and_content(tmp_path, bench):
    window, _ = bench
    path = tmp_path / "STOP"
    marker = window.OWNER + b"test"
    sha = hashlib.sha256(marker).hexdigest()
    with pytest.raises(FileNotFoundError):
        window.verify_stop(path, sha)
    path.write_bytes(marker)
    window.verify_stop(path, sha)
    for changed in (marker+b" changed", b"unrelated"):
        path.write_bytes(changed)
        with pytest.raises(RuntimeError):
            window.verify_stop(path, sha)
    with pytest.raises(RuntimeError):
        window.verify_stop(path, hashlib.sha256(path.read_bytes()).hexdigest())
    assert path.read_bytes() == b"unrelated"


def test_fingerprint_checks_content_and_shape(bench):
    _, workers = bench
    batch = SimpleNamespace(action=np.arange(4), behavior_logp=np.array([.125, 0.], np.float32))
    streams = {0: dict(seed=1, rng=dict(position=12)), 1: dict(seed=2)}
    original = workers.fingerprint(batch, streams)
    assert original == workers.fingerprint(batch, dict(reversed(list(streams.items()))))
    streams[0]["rng"]["position"] += 1
    assert workers.fingerprint(batch, streams)["streams"] != original["streams"]
    batch.action = batch.action.reshape(2, 2)
    assert workers.fingerprint(batch, streams)["arrays"] != original["arrays"]
    batch.action = batch.action.ravel()
    batch.behavior_logp[1] = -0.
    assert workers.fingerprint(batch, streams)["arrays"] != original["arrays"]
    batch.action = np.array([None])
    with pytest.raises(ValueError):
        workers.fingerprint(batch, streams)


def test_device_requests_preserve_three_lane_groups(bench):
    from perf07_gpu import packets_for

    class Codec:
        def pack(self, rows, vocab, wire):
            assert vocab == 17
            wire[:len(rows)] = rows
            return len(rows)

    samples = [(i, None) for i in range(8)]
    packets = packets_for(Codec(), 17, samples)
    assert [p.tolist() for p in packets] == [[0, 1, 2], [3, 4, 5], [6, 7]]


def test_desktop_requires_a_complete_matched_reference(bench, tmp_path):
    from perf07_joint import desktop_reference
    log = tmp_path / "receipt.jsonl"
    events = [dict(event="device", behavior=19),
              dict(event="parity", passed=True, same_rng=True, changed_actions=0, changed_argmax=0,
                   menus=768, exact_menus=dict(logit=768, logp=768))]
    for arm in ("full", "desktop", "full-gpu"):
        for i, count in enumerate([128, 512, 1024]):
            events.append(dict(arm=arm, version=19, index=i, rows=24*count, receipt=dict(arrays=i, streams=i)))

    def read(version):
        log.write_text("".join(json.dumps(r)+"\n" for r in events), encoding="utf-8-sig")
        return desktop_reference(log, version)

    assert read(19) == events[2:5]
    with pytest.raises(ValueError, match="Unmatched"):
        read(20)
    events[1]["exact_menus"]["logp"] -= 1
    with pytest.raises(ValueError, match="Unverified"):
        read(19)
    events[1]["exact_menus"]["logp"] += 1
    events[-1]["receipt"]["streams"] = 0
    with pytest.raises(ValueError, match="mismatched"):
        read(19)
    events.pop()
    with pytest.raises(ValueError, match="Incomplete"):
        read(19)


def test_preflight_requires_a_drained_published_segment(bench, tmp_path, monkeypatch):
    import psutil
    window, _ = bench
    marker = window.OWNER + b"test"
    sha = hashlib.sha256(marker).hexdigest()
    (tmp_path/"STOP").write_bytes(marker)
    (tmp_path/"train").mkdir()
    (tmp_path/"train/latest.json").write_text('{"version":64}')
    (tmp_path/"watch-state.json").write_text('{"status":"pause"}')
    journal = tmp_path / "segments.jsonl"
    fake = SimpleNamespace(OUT=tmp_path, PHASE_TWO=16, COMBAT_MANIFEST="v2",
                           guard=lambda: None, stopped=lambda: None, check_publication=lambda *args: None,
                           published_contract=lambda *args: "v2")
    monkeypatch.setattr(psutil, "process_iter", lambda attrs: [])
    for event in (dict(event="start", generation=64), dict(event="end", end_generation=48)):
        journal.write_text(json.dumps(event))
        with pytest.raises(RuntimeError, match="drain"):
            window.preflight(fake, sha)
    journal.write_text('{"event":"end","end_generation":64}')
    assert window.preflight(fake, sha) == dict(version=64)
    (tmp_path/"paired-evals").mkdir()
    (tmp_path/"paired-evals/cpu.lock").touch()
    with pytest.raises(RuntimeError, match="paired evaluator"):
        window.preflight(fake, sha)


def test_checked_in_worker_receipts_are_reproducible(bench, tmp_path):
    from perf07_joint import report
    root = Path(__file__).resolve().parents[1]
    saved = json.loads((root / "docs/evidence/perf07-trial.json").read_bytes())
    cuts = saved["matched_cuts"]
    joint = tmp_path / "joint.jsonl"
    desktop = tmp_path / "desktop.jsonl"
    events = saved["diagnostics"] + [r for label, rows in cuts.items() if label != "desktop-gpu" for r in rows]
    desktop.write_text("".join(json.dumps(r)+"\n" for r in cuts["desktop-gpu"]))
    joint.write_text("".join(json.dumps(r)+"\n" for r in events))
    result = report(joint, desktop)
    # Regrouping the same events changes the raw file checksums.
    assert result.pop("source_sha256") != saved.pop("source_sha256")
    assert result == saved
    cuts["full-overlap"][-1]["concurrent_update"]["optimizer_steps"] -= 1
    joint.write_text("".join(json.dumps(r)+"\n" for r in events))
    with pytest.raises(ValueError, match="workload"):
        report(joint, desktop)
