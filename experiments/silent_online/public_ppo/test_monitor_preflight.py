"""Private Windows fixtures for CKPT-01. No training, evaluator or engine starts."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

import monitor_preflight as gate
from pipeline_state import sha
from test_checkpoint_inventory import PROTOCOL, publish


def write(path, data):
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")


def end(run, **changes):
    data = dict(event="end", segment="test", reason=None, emergency=False,
                start_generation=6, end_generation=9, returncode=1) | changes
    start(run)
    with (run / "segments.jsonl").open("a", encoding="utf-8") as journal:
        if data["reason"]:
            print(json.dumps(dict(event="boundary_requested", segment="test", reason=data["reason"])), file=journal)
        print(json.dumps(data), file=journal)


def start(run):
    write(run / "segments.jsonl", dict(event="start", segment="test", generation=6))


def evaluated(run, tag, *, options=None, **changes):
    with (run / "STOP").open("xb") as stream:
        stream.write(tag)
    end(run, reason="user", returncode=0)
    common = dict(schema=13, weights="ema", act_list="seeded", seeds=192, panel="TIME1129_EVAL")
    protocol = dict(**common, checkpoint_sha256=sha(run / "train/v009.npz"), host_sha256=PROTOCOL["host"],
                    seed_start=0, max_episode=3000, action_selection="sample", long_diagnostic=False,
                    policy_options=dict(commit_smith=True))
    protocol.update(options or {})
    folder = run / "ema-eval/v009"
    folder.mkdir(parents=True)
    write(folder / "eval-protocol.json", protocol)
    write(folder / "receipts.json", [dict(seed=f"TIME1129_EVAL_{i:07d}", status="terminal" if i else "step_limit")
                                    for i in range(192)])
    report = dict(**common, checkpoint="v009", terminal_runs=191, step_limits=1, host_errors=0,
                  evaluation_protocol=protocol)
    for name in ("ema-eval-v009.json", "ema-eval-latest.json"):
        write(run / name, report | changes)


def space(monkeypatch, free):
    monkeypatch.setattr(gate.shutil, "disk_usage", lambda _: SimpleNamespace(free=free))


@pytest.fixture
def run(tmp_path, monkeypatch):
    run = tmp_path / "main"
    train = run / "train"
    train.mkdir(parents=True)
    (run / ".train.lock").touch()
    monkeypatch.setitem(PROTOCOL, "commit_smith", True)
    write(train / "protocol.json", PROTOCOL)
    publish(train, 9)
    end(run)
    monkeypatch.setattr(gate, "known_workers_idle", lambda: True)
    space(monkeypatch, 2 * gate.audit.RESERVE)
    return run


def args(run):
    return dict(latest=9, other_bytes=2048, ema_coverage=True, protocol_sha256=sha(run / "train/protocol.json"))


def watchdog(run, **changes):
    with gate.monitor(run, "watchdog") as (tag, review):
        assert tag is None
        return review(**(args(run) | changes))


def contents(run):
    # Windows refuses reads spanning the locked byte, even beyond EOF in the empty lock file.
    return {p.relative_to(run): (sha(p) if p.stat().st_size else None, p.stat().st_mtime_ns)
            for p in run.rglob("*") if p.is_file()}


@pytest.mark.parametrize("role", ["watchdog", "ema"])
@pytest.mark.parametrize("content", [
    b"Manual pause requested at v21618 on 2026-12-12.", b"Paused at user request", b"scheduled EMA old",
    b"EMA - insufficient space", b"", b"?", b"\xff", b"scheduled EMA " + b"a" * 32,
])
def test_preexisting_stop_always_wins_before_lock_or_inspection(tmp_path, role, content):
    marker = tmp_path / "STOP"
    marker.write_bytes(content)
    with pytest.raises(ValueError):
        with gate.monitor(tmp_path, role):
            pytest.fail("A STOP can never be inherited")
    assert list(tmp_path.iterdir()) == [marker] and marker.read_bytes() == content


def test_command_exit_codes_and_read_only_candidate(run, capsys):
    before = contents(run)
    argv = [str(run), "--latest", "9", "--other-bytes", "2048", "--protocol-sha256", args(run)["protocol_sha256"]]
    assert gate.main(argv) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "hold"
    assert gate.main(argv + ["--ema-coverage"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "candidate" and (report["latest"], report["behavior"]) == (9, 8)
    assert set(report["protect"]) == {"protocol.json", "v009.npz", "v008.npz", "opt-9.pt", "boundary-9.json"}
    assert contents(run) == before
    (run / "STOP").write_text("Manual pause requested")
    assert gate.main(argv + ["--ema-coverage"]) == 1
    assert json.loads(capsys.readouterr().out) == {"status": "hold", "reason": "Manual pause"}


def test_only_current_clean_ema_may_review_its_marker(run):
    start(run)
    with gate.monitor(run, "ema") as (tag, review):
        evaluated(run, tag)
        before = contents(run)
        assert review(**args(run))["monitor"] == "ema"
        assert contents(run) == before
    with pytest.raises(ValueError, match="Expired"):
        review(**args(run))
    with pytest.raises(ValueError, match="STOP"):
        watchdog(run)


def test_failed_ema_never_retries_or_transfers_after_space_returns(run, monkeypatch):
    start(run)
    with gate.monitor(run, "ema") as (tag, review):
        evaluated(run, tag)
        before = contents(run)
        space(monkeypatch, gate.audit.RESERVE)
        with pytest.raises(ValueError, match="Insufficient space"):
            review(**args(run))
        space(monkeypatch, 2 * gate.audit.RESERVE)
        with pytest.raises(ValueError, match="Expired"):
            review(**args(run))
    for role in ("ema", "watchdog"):
        with pytest.raises(ValueError, match="STOP"):
            with gate.monitor(run, role):
                pytest.fail("Stale owner")
    assert contents(run) == before


@pytest.mark.parametrize("changes", [
    dict(host_errors=1), dict(terminal_runs=190), dict(checkpoint="v008"), dict(weights="raw"),
    dict(options=dict(checkpoint_sha256="b" * 64)), dict(options=dict(policy_options={})),
    dict(options=dict(host_sha256="c" * 64)), dict(options=dict(seed_start=1)),
])
def test_partial_or_wrong_ema(run, changes):
    start(run)
    with gate.monitor(run, "ema") as (tag, review):
        evaluated(run, tag, **changes)
        with pytest.raises(ValueError, match="EMA"):
            review(**args(run))


@pytest.mark.parametrize("failure", [
    "latest", "wrong_segment", "emergency", "lost", "changed", "duplicate_seed", "stale", "error", "truncated",
])
def test_ema_requires_matching_clean_end_and_retained_ownership(run, failure):
    start(run)
    with gate.monitor(run, "ema") as (tag, review):
        evaluated(run, tag)
        if failure == "latest":
            write(run / "ema-eval-latest.json", {})
        elif failure in ("wrong_segment", "emergency"):
            end(run, reason="user", returncode=0, segment="other" if failure == "wrong_segment" else "test",
                emergency=failure == "emergency")
        elif failure == "lost":
            (run / "STOP").unlink()
        elif failure == "changed":
            (run / "STOP").write_bytes(tag + b"\n")
        elif failure == "stale":
            os.utime(run / "ema-eval-v009.json", (1000, 1000))
        elif failure == "truncated":
            (run / "segments.jsonl").write_bytes(b'{"event":')
        else:
            path = run / "ema-eval/v009/receipts.json"
            rows = json.loads(path.read_bytes())
            if failure == "duplicate_seed":
                rows[1]["seed"] = rows[0]["seed"]
            else:
                rows[1]["status"] = "host_error"
            write(path, rows)
        with pytest.raises(ValueError):
            review(**args(run))


@pytest.mark.parametrize("role", ["ema", "watchdog"])
def test_second_monitor_excluded_even_between_review_and_exit(run, role):
    with gate.monitor(run, "watchdog") as (_, review):
        assert review(**args(run))["status"] == "candidate"
        program = """
import monitor_preflight as gate, sys
with gate.monitor(sys.argv[1], sys.argv[2]):
    raise AssertionError('unexpected owner')
"""
        child = subprocess.run([sys.executable, "-B", "-c", program, str(run), role], text=True,
                               cwd=Path(gate.__file__).parent, capture_output=True, timeout=15)
        assert child.returncode != 0 and "Busy or unavailable monitor lock" in child.stderr
    assert watchdog(run)["status"] == "candidate"


def test_distinct_supervisor_and_monitor_bytes(run):
    with gate.monitor(run, "watchdog") as (_, review):
        # Match ppo_long.supervise, without importing or starting a supervisor.
        with (run / ".train.lock").open("a+b") as lock:
            gate.msvcrt.locking(lock.fileno(), gate.msvcrt.LK_NBLCK, 1)
            with pytest.raises(ValueError, match="supervisor lock"):
                review(**args(run))
    assert watchdog(run)["status"] == "candidate"


def test_missing_lock_never_created_and_changed_format_rejected(run):
    path = run / ".train.lock"
    path.unlink()
    with pytest.raises(FileNotFoundError):
        watchdog(run)
    assert not path.exists()
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="lock format"):
        watchdog(run)
    assert path.read_bytes() == b"other"


def test_inactive_training_cannot_be_restarted_by_ema(run):
    with pytest.raises(ValueError, match="running segment"):
        with gate.monitor(run, "ema"):
            pytest.fail("The EMA monitor cannot take the crash path")


def test_no_user_stop_fallback_if_marker_disappears(run):
    end(run, reason="user", returncode=0)
    with pytest.raises(ValueError):
        watchdog(run)


def test_unknown_probe_returns_hold(run, monkeypatch, capsys):
    def denied():
        raise gate.psutil.AccessDenied(pid=3)

    monkeypatch.setattr(gate, "known_workers_idle", denied)
    argv = [str(run), "--latest", "9", "--other-bytes", "2048", "--protocol-sha256", args(run)["protocol_sha256"]]
    assert gate.main(argv + ["--ema-coverage"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "hold"


@pytest.mark.parametrize("change", [
    dict(reason="user"), dict(reason="scheduled"), dict(returncode=0), dict(emergency=True),
    dict(event="start"), dict(end_generation=8), dict(returncode=True),
])
def test_watchdog_requires_positive_crash_evidence(run, change):
    end(run, **change)
    with pytest.raises(ValueError):
        watchdog(run)


@pytest.mark.parametrize("change", [
    dict(ema_coverage=False), dict(ema_coverage=None), dict(checkpoints=23), dict(other_bytes=0),
    dict(other_bytes=-1), dict(protocol_sha256="f" * 64), dict(latest=8),
])
def test_absent_coverage_or_incomplete_budget_or_wrong_input(run, change):
    publish(run / "train", 8)
    with pytest.raises(ValueError):
        watchdog(run, **change)


@pytest.mark.parametrize("name", ["v008.npz", "v009.npz", "opt-9.pt", "boundary-9.json"])
def test_missing_or_corrupt_latest_never_falls_back(run, name):
    train = run / "train"
    publish(train, 6)
    path = train / name
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        watchdog(run)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        watchdog(run)


@pytest.mark.parametrize("fault", [
    "sync", "lag", "legacy", "publication", "v010.npz", "boundary-10.tmp", "protocol.tmp", "v010.tmp.npz", "old",
])
def test_lag_and_publication_are_mandatory(run, fault):
    train = run / "train"
    marker = train / "boundary-9.json"
    if fault == "sync":
        publish(train, 9, lagged=False)
    elif fault == "lag":
        data = gate.audit.read(marker)
        data["weights"]["previous"] = data["weights"]["current"]
        write(marker, data)
    elif fault == "legacy":
        publish(train, 9, legacy=True)
    elif fault == "publication":
        data = gate.audit.read(marker)
        del data["optimizer_sha256"]
        write(marker, data)
    elif fault == "old":
        publish(train, 15)
    else:
        (train / fault).touch()
    with pytest.raises(ValueError):
        watchdog(run)


def test_budget_includes_every_byte_and_rechecks_free_space(run, monkeypatch):
    total = sum(p.stat().st_size for p in (run / "train").iterdir())
    required = gate.audit.RESERVE + 24 * total + args(run)["other_bytes"]
    space(monkeypatch, required)
    assert watchdog(run)["required_bytes"] == required
    readings = iter([required, required - 1])
    monkeypatch.setattr(gate.shutil, "disk_usage", lambda _: SimpleNamespace(free=next(readings)))
    with pytest.raises(ValueError, match="Insufficient space"):
        watchdog(run)


@pytest.mark.parametrize("during", ["pause", "reservation", "worker", "unknown", "changed", "newer"])
def test_changes_during_inventory_block_release(run, monkeypatch, during):
    original = gate.audit.inventory

    def race(*a, **kw):
        result = original(*a, **kw)
        if during == "pause":
            (run / "STOP").write_text("Manual pause requested")
        elif during == "reservation":
            folder = run.parent / "batch-walltime-ab"
            folder.mkdir()
            (folder / "gpu-reserved.json").touch()
        elif during in ("worker", "unknown"):
            monkeypatch.setattr(gate, "known_workers_idle", lambda: False if during == "worker" else None)
        elif during == "changed":
            (run / "train/v008.npz").write_bytes(b"replaced")
        elif during == "newer":
            publish(run / "train", 10)
        return result

    monkeypatch.setattr(gate.audit, "inventory", race)
    with pytest.raises(ValueError):
        watchdog(run)


@pytest.mark.parametrize("command", [
    ["ppo_long.py"], ["ppo_timed.py"], ["evaluate.py"], ["Sts2Headless.dll"],
    ["-m", "eval.evaluate"], ["-c", "from multiprocessing.spawn import spawn_main"],
])
def test_known_process_probe(monkeypatch, command):
    proc = SimpleNamespace(pid=os.getpid() + 1, info={"name": "python.exe"}, cmdline=lambda: ["py", *command])
    monkeypatch.setattr(gate.psutil, "process_iter", lambda _: [proc])
    assert not gate.known_workers_idle()
    proc.cmdline = lambda: []
    with pytest.raises(ValueError, match="Unknown worker"):
        gate.known_workers_idle()


def test_missing_process_name_needs_independent_pid_match(monkeypatch):
    proc = SimpleNamespace(pid=37, info={"name": ""}, cmdline=lambda: ["py", "evaluate.py"])
    monkeypatch.setattr(gate.psutil, "process_iter", lambda _: [proc])

    def tasklist(command, **kw):
        assert "PID eq 37" in command
        return output

    monkeypatch.setattr(gate.subprocess, "check_output", tasklist)
    output = b'"Secure System","37","Services","0","0 K"'
    assert gate.known_workers_idle()
    output = b'"python.exe","37","Console","1","0 K"'
    assert not gate.known_workers_idle()
    output = b'"Secure System","38","Services","0","0 K"'
    with pytest.raises(ValueError, match="Unknown process"):
        gate.known_workers_idle()
