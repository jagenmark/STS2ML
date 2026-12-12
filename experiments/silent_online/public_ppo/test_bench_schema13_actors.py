import json
from types import SimpleNamespace

import pytest

from bench_schema13_actors import check_guard, check_hosts, check_module, differences


def test_restarted_game_invalidates_window():
    process = SimpleNamespace(pid=99)
    actor = SimpleNamespace(lanes=1, games=[SimpleNamespace(_game=SimpleNamespace(process=process))])
    modules = dict(engines={99: "verified.dll"})
    check_hosts(actor, modules)
    process.pid = 55
    with pytest.raises(RuntimeError, match="replaced"):
        check_hosts(actor, modules)


def test_module_check_uses_loaded_path_even_if_same_dll_name(tmp_path):
    a = tmp_path / "old" / "Sts2Headless.dll"
    b = tmp_path / "new" / "Sts2Headless.dll"
    for path in (a, b):
        path.parent.mkdir()
        path.write_bytes(b"same contents")
    assert check_module([str(b)], b) == str(b)
    for mapped in ([], [a], [a, b]):
        with pytest.raises(RuntimeError, match="Expected"):
            check_module(mapped, b)


def test_report_distinguishes_observation_and_action_changes():
    original = [{"action": "a", "digest": "b"}, {"action": "c", "digest": "d"}]
    changed = [{"action": "a", "digest": "e"}, {"action": "f", "digest": "d"}]
    assert differences(original, original) == {}
    assert differences(original, changed) == {0: ["digest"], 1: ["action"]}
    with pytest.raises(ValueError):
        differences(original, changed[:1])


def test_benchmark_rechecks_boundary_after_resume(tmp_path):
    args = SimpleNamespace(available_gib=0, paused_run=tmp_path)
    stop = tmp_path / "STOP"
    stop.touch()
    events = tmp_path / "segments.jsonl"
    events.write_text(json.dumps(dict(event="end", emergency=False, returncode=0)) + "\n")
    check_guard(args)
    stop.unlink()
    with pytest.raises(InterruptedError):
        check_guard(args)
    stop.touch()
    with events.open("a") as log:
        log.write(json.dumps(dict(event="start")) + "\n")
    with pytest.raises(InterruptedError):
        check_guard(args)
