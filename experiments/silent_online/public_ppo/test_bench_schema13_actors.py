import json
from types import SimpleNamespace

import pytest

from bench_schema13_actors import (
    check_canonical, check_guard, check_hosts, check_module, check_roles, differences, variant_layout,
)


@pytest.mark.parametrize("name", ["_root_roles_v1", "_root_roles_v3"])
def test_role_check_requires_the_selected_function_in_the_expected_build(tmp_path, name):
    def role():
        pass

    role.__module__ = name
    path = tmp_path / (name + ".pyd")
    modules = {name: SimpleNamespace(__file__=str(path), role_board=role)}
    assert check_roles(role, tmp_path, modules) == path
    assert check_roles(None, "python", modules) is None
    for wrong in ("python", tmp_path.parent):
        with pytest.raises(RuntimeError, match="Expected"):
            check_roles(role, wrong, modules)
    with pytest.raises(RuntimeError, match="Expected"):
        check_roles(None, tmp_path, modules)
    modules[name].role_board = lambda: None
    with pytest.raises(RuntimeError, match="does not match"):
        check_roles(role, tmp_path, modules)


def test_layout_reuses_global_lanes_across_variants():
    assert variant_layout(("a", "b", "c"), [("c", "2"), ("b", "3")], 6, 4) == {
        "a": (6, 4), "b": (8, 3), "c": (12, 2)}
    for invalid in [[("b", "2"), ("b", "2")], [("x", "2")], [("a", "1")],
                    [("a", "0")], [("a", "5")], [("a", "3")]]:
        with pytest.raises(ValueError):
            variant_layout(("a", "b"), invalid, 2, 4)


@pytest.mark.parametrize("version", [1, 2])
def test_frozen_sources_cannot_silently_change_session_encoder(tmp_path, version):
    path = tmp_path / f"_response_canonical_v{version}.cp314-win_amd64.pyd"
    module = SimpleNamespace(Encoder=dict, __file__=str(path))
    assert check_canonical(tmp_path, None, None) is None
    with pytest.raises(RuntimeError, match="Unexpected canonical"):
        check_canonical(tmp_path, module, {})
    path.touch()
    assert check_canonical(tmp_path, module, {}) == str(path)
    with pytest.raises(RuntimeError, match="not in use"):
        check_canonical(tmp_path, module, None)
    with pytest.raises(RuntimeError, match="Expected canonical"):
        check_canonical(tmp_path, None, None)
    if version == 1:
        (tmp_path / "_response_canonical_v2.cp314-win_amd64.pyd").touch()
        with pytest.raises(RuntimeError, match="Expected canonical"):
            check_canonical(tmp_path, module, {})
    module.__file__ = str(tmp_path.parent / path.name)
    with pytest.raises(RuntimeError, match="Expected canonical"):
        check_canonical(tmp_path, module, {})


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
