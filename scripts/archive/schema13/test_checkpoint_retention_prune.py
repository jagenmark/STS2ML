"""Private Windows publications. No main checkpoint, supervisor, engine or GPU access."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

import checkpoint_retention_prune as tool
from checkpoint_files import check_boundary, check_copy_protocol
from test_checkpoint_inventory import PROTOCOL, publish
from pipeline_state import sha


TAG = b"scheduled EMA " + b"a" * 32
OLD = 1_000_000_000
CANDIDATE = {"boundary-24832.json", "checkpoint-time-24832.json", "opt-24832.pt", "v24832.npz", "v24831.npz"}


def add(train, v, *, legacy=False):
    marker = publish(train, v, legacy=legacy)
    os.utime(marker, (OLD, OLD))
    (train / f"checkpoint-time-{v}.json").write_text('{"seconds": 0.125}')


@pytest.fixture
def train(tmp_path, monkeypatch):
    folder = tmp_path / "copy/train"
    folder.mkdir(parents=True)
    (folder.parent / ".train.lock").touch()
    (folder / "protocol.json").write_text(json.dumps(PROTOCOL))
    np.savez(folder / "v000.npz", schema=13, ema_steps=0)
    for v in (21618, 24704, 24832, 24960, 25088):
        add(folder, v)
    for name in ("metrics-24832.jsonl", "episodes-24832.jsonl", "eval-24832.json", "../segments.jsonl"):
        (folder / name).write_bytes(b"untouched")
    monkeypatch.setattr(tool, "private_workers_idle", lambda _: True)
    return folder


def call(capsys, train, *args, code=0):
    assert tool.main([str(train), *args]) == code
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == ("ok" if code == 0 else "hold")
    return result


def contents(folder):
    return {p.relative_to(folder): (sha(p), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}


def test_default_dry_and_age_cutoff(train, monkeypatch, capsys):
    before = contents(train.parent)
    (train.parent / ".train.lock").unlink()
    monkeypatch.setattr(time, "time", lambda: OLD + 8 * 3600)
    assert not call(capsys, train)["candidates"]
    monkeypatch.setattr(time, "time", lambda: OLD + 8 * 3600 + 1)
    result = call(capsys, train, "--dry-run")
    assert result["dry_run"] and result["review_versions"] == [24832]
    assert not result["deleted"] and result["retained"] == 4
    before.pop(Path(".train.lock"))
    assert contents(train.parent) == before


def test_protection_union_and_timing(train, capsys):
    for v in (24833, 25216, 25344, 25472, 25600, 25728):
        add(train, v)
    (train.parent / "ema-eval-v24960-copy.json").write_text("{}")
    (train.parent / "ema-eval/v25088").mkdir(parents=True)
    (train.parent / "ema-eval/v25216.log.stderr").touch()
    (train / "v25343.npz").unlink()
    (train / "timing-25472.json").write_text("{}")
    before = contents(train.parent)
    result = call(capsys, train, "--execute", "--pin", "25216")
    assert result["review_versions"] == [24832]
    assert set(result["deleted"]) == CANDIDATE - {"v24832.npz"}
    assert result["after"] == {"intact": 9, "missing": 1}
    check_boundary(train, 24833)
    for name in result["deleted"]:
        before.pop(Path("train") / name)
    assert contents(train.parent) == before


def test_ledger_and_noop(train, monkeypatch, capsys):
    assert {0, 10941, 18583, 19903, 20630, 21293, 21618, 24596, 25395} <= tool.ledger()
    path = train.parent / "register.json"
    monkeypatch.setattr(tool, "LEDGER", path)
    path.write_text('{"schema_version":1,"pins":{"0":"base","21618":"rollback","24832":"manual"}}')
    before = contents(train.parent)
    result = call(capsys, train, "--execute")
    assert not result["candidates"] and not result["deleted"]
    assert result["logical_bytes"] == result["physical_bytes"] == 0
    assert result["before"] == result["after"]
    assert contents(train.parent) == before
    path.write_text('{"schema_version":1,"pins":{"0":"base","0":"duplicate"}}')
    assert not call(capsys, train, "--execute", code=1)["deleted"]


@pytest.mark.parametrize("name", sorted(CANDIDATE))
def test_hardlink_retains_set(train, name, capsys):
    os.link(train / name, train.parent / "extra")
    assert os.stat(train / name, follow_symlinks=False).st_nlink == 2
    assert not call(capsys, train, "--execute")["deleted"]


def test_legacy_and_invalid_timing(train, capsys):
    add(train, 24960, legacy=True)
    add(train, 25216)
    (train / "checkpoint-time-24832.json").write_text('{"seconds": -1}')
    assert not call(capsys, train, "--execute")["deleted"]


@pytest.mark.parametrize("problem", ["lock", "manual", "bad-sha", "mismatch", "unpublished", "worker",
                                     "reservation", "bad-marker", "orphan", "unknown-pin", "bad-ema"])
def test_fail_closed(train, capsys, monkeypatch, problem):
    args = ["--execute"]
    run = train.parent
    if problem == "lock":
        (run / ".train.lock").unlink()
    elif problem == "manual":
        tag = b"Overnight safety hold"
        (run / "STOP").write_bytes(tag)
        args += ["--stop-sha", sha256(tag).hexdigest()]
    elif problem == "bad-sha":
        (run / "STOP").write_bytes(TAG)
        args += ["--stop-sha", "b" * 64]
    elif problem == "mismatch":
        args += ["--expect-latest", "24960"]
    elif problem == "unpublished":
        (train / "v25089.npz").write_bytes(b"moving")
        assert call(capsys, train)["issues"]
    elif problem == "worker":
        monkeypatch.setattr(tool, "private_workers_idle", lambda _: False)
    elif problem == "reservation":
        (run.parent / "batch-walltime-ab").mkdir()
        (run.parent / "batch-walltime-ab/gpu-reserved.json").touch()
    elif problem == "bad-marker":
        (train / "boundary-24832.json").write_text("{}")
    elif problem == "orphan":
        (train / "checkpoint-time-24777.json").write_text("{}")
    elif problem == "unknown-pin":
        args += ["--pin", "1"]
    elif problem == "bad-ema":
        (run / "ema-eval/v24832-old").mkdir(parents=True)
    before = contents(run)
    assert not call(capsys, train, *args, code=1)["deleted"]
    assert contents(run) == before


@pytest.mark.parametrize("offset", [0, 1])
def test_busy_byte(train, offset, capsys):
    with tool.gate.locked(train.parent / ".train.lock", offset):
        assert "Busy" in call(capsys, train, "--execute", code=1)["reason"]


def test_junction_refused(train, capsys):
    junction = train.parent / "ema-eval"
    # _winapi creates a true junction without requiring symbolic link privileges.
    import _winapi
    _winapi.CreateJunction(str(train), str(junction))
    try:
        assert not call(capsys, train, "--execute", code=1)["deleted"]
        assert not call(capsys, junction, "--execute", code=1)["deleted"]
    finally:
        junction.rmdir()


@pytest.mark.parametrize("worker", ["ppo_long", "ppo_timed", "ppo_learner", "ppo_actor"])
def test_detect_only_targeted_private_worker(tmp_path, monkeypatch, worker):
    train = tmp_path / "train"
    args = ["py", "-m", "package." + worker, str(train.parent if worker == "ppo_long" else train)]
    proc = SimpleNamespace(pid=0, info={"name": "python.exe"}, cmdline=lambda: args)
    monkeypatch.setattr(tool.psutil, "process_iter", lambda _: [proc])
    assert not tool.private_workers_idle(train)
    assert tool.private_workers_idle(tmp_path / "another/train")


@pytest.mark.parametrize("problem", ["stop", "ledger", "ema", "retained", "candidate"])
def test_drift_during_inventory(train, capsys, monkeypatch, problem):
    stop = train.parent / "STOP"
    stop.write_bytes(TAG)
    pins = train.parent / "pins.json"
    shutil.copyfile(tool.LEDGER, pins)
    monkeypatch.setattr(tool, "LEDGER", pins)
    inventory = tool.audit.inventory

    def change(*args, **kw):
        report = inventory(*args, **kw)
        if problem == "stop":
            temp = train.parent / "replacement"
            shutil.copy2(stop, temp)
            temp.replace(stop)
        elif problem == "ledger":
            pins.write_bytes(pins.read_bytes() + b" ")
        elif problem == "ema":
            (train.parent / "ema-eval/v24832").mkdir(parents=True, exist_ok=True)
        else:
            os.utime(train / ("v24831.npz" if problem == "candidate" else "v24960.npz"), (OLD, OLD))
        return report

    monkeypatch.setattr(tool.audit, "inventory", change)
    assert not call(capsys, train, "--execute", "--stop-sha", sha(stop), code=1)["deleted"]


def test_recheck_at_unlink_and_report_partial_progress(train, monkeypatch, capsys):
    unlink = os.unlink

    def drift(path):
        unlink(path)
        # Replacement with identical size and timestamp must still abort.
        receipt = train / "checkpoint-time-24832.json"
        other = train.parent / "other"
        shutil.copy2(receipt, other)
        other.replace(receipt)

    monkeypatch.setattr(os, "unlink", drift)
    result = call(capsys, train, "--execute", code=1)
    assert result["deleted"] == ["boundary-24832.json"]
    assert "Changed candidate" in result["unlink_error"]
    assert result["deleted_logical_bytes"] == result["candidates"][0]["logical_bytes"]
    assert "after" in result and (train / "checkpoint-time-24832.json").exists()


def test_execute_accounting_and_inventory(train, capsys, monkeypatch):
    inventory = tool.audit.inventory
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs.get("latest"))
        return inventory(*args, **kwargs)

    monkeypatch.setattr(tool.audit, "inventory", record)
    logical = sum((train / name).stat().st_size for name in CANDIDATE)
    physical = sum(tool.physical_size(train / name) for name in CANDIDATE)
    result = call(capsys, train, "--execute", "--expect-latest", "25088")
    assert calls == [None, 25088, None, 25088]
    assert result["logical_bytes"] == result["deleted_logical_bytes"] == logical
    assert result["physical_bytes"] == result["deleted_physical_bytes"] == physical
    assert result["free_delta_bytes"] == result["free_after"] - result["free_before"]
    assert result["before"] == {"intact": 5} and result["after"] == {"intact": 4}


def test_postflight_rejects_changed_retained_row(train, monkeypatch, capsys):
    inventory = tool.audit.inventory

    def damage_report(*args, **kwargs):
        report = inventory(*args, **kwargs)
        if report["scope"] == "history" and not (train / "boundary-24832.json").exists():
            report["rows"][0]["status"] = "missing"
        return report

    monkeypatch.setattr(tool.audit, "inventory", damage_report)
    result = call(capsys, train, "--execute", code=1)
    assert set(result["deleted"]) == CANDIDATE and "Retained inventory" in result["reason"]


def test_independent_cli_restore(train, tmp_path):
    copy = tmp_path / "offline/train"
    shutil.copytree(train.parent, copy.parent)
    before = contents(copy.parent)
    result = subprocess.run([sys.executable, "-B", str(Path(tool.__file__)), str(copy), "--execute"],
                            text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert set(json.loads(result.stdout)["deleted"]) == CANDIDATE
    for name in CANDIDATE:
        before.pop(Path("train") / name)
    assert contents(copy.parent) == before
    assert tool.audit.ready(tool.audit.inventory(copy))
    for v in (21618, 24704, 24960, 25088):
        check_copy_protocol(tool.audit.read(copy / "protocol.json"), check_boundary(copy, v))
        for n in (v - 1, v):
            with np.load(copy / f"v{n}.npz", allow_pickle=False) as weights:
                assert weights["value"] == weights["ema__value"] == n
        with ZipFile(copy / f"opt-{v}.pt") as archive:
            assert archive.testzip() is None


@pytest.mark.parametrize("problem", [None, "no-owner", "main01", "stale", "worker", "unknown-pin", "bad-end"])
def test_main_handoff_in_private_directory(train, monkeypatch, capsys, problem):
    run = train.parent
    root = run.parent
    monkeypatch.setattr(tool, "ROOT", root)
    monkeypatch.setattr(tool, "MAIN", train)
    monkeypatch.setattr(tool, "LEDGER", root / "pins.json")
    monkeypatch.setattr(tool.gate, "known_workers_idle", lambda: problem != "worker")
    pins = {"0": "base", "21618": "rollback"}
    if problem == "unknown-pin":
        pins["17"] = "missing"
    tool.LEDGER.write_text(json.dumps(dict(schema_version=1, pins=pins)))
    if problem == "main01":
        (root / "perf04-runs").mkdir()
        (root / "perf04-runs/main01.lock").touch()
    (run / "STOP").write_bytes(TAG)
    journal = [dict(event="start", generation=24960),
               dict(event="boundary_requested", reason="user"),
               dict(event="end", start_generation=24960, end_generation=25088, reason="user",
                    emergency=problem == "bad-end", returncode=0)]
    (run / "segments.jsonl").write_text("".join(json.dumps(dict(event, segment="test")) + "\n" for event in journal))
    folder = run / "ema-eval/v25088"
    folder.mkdir(parents=True)
    common = dict(schema=13, weights="ema", act_list="seeded", seeds=192, panel="TIME1129_EVAL")
    protocol = dict(**common, checkpoint_sha256=sha(train / "v25088.npz"), host_sha256=PROTOCOL["host"],
                    seed_start=0, max_episode=3000, action_selection="sample", long_diagnostic=False,
                    policy_options=dict(commit_smith=True))
    (folder / "eval-protocol.json").write_text(json.dumps(protocol))
    receipts = [dict(seed=f"TIME1129_EVAL_{i:07d}", status="terminal") for i in range(192)]
    (folder / "receipts.json").write_text(json.dumps(receipts))
    report = dict(**common, checkpoint="v25088", evaluation_protocol=protocol,
                  host_errors=0, terminal_runs=192, step_limits=0)
    for name in ("ema-eval-latest.json", "ema-eval-v25088.json"):
        (run / name).write_text(json.dumps(report))
    if problem == "stale":
        os.utime(folder / "receipts.json", (OLD, OLD))
    args = ["--execute", "--expect-latest", "25088"]
    if problem != "no-owner":
        args += ["--stop-sha", sha(run / "STOP")]
    result = call(capsys, train, *args, code=int(problem is not None))
    assert set(result["deleted"]) == (set() if problem else CANDIDATE)
    assert (run / "STOP").read_bytes() == TAG
