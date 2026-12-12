import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from response_wire import ResponseWire, load_msgspec
from settings import REPO


def reference(value):
    wire = json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(wire.encode()).hexdigest()


@pytest.fixture
def codec():
    original = sys.path.copy()
    package = load_msgspec(REPO / "artifacts/public-ppo-schema13-wire-deps")
    assert sys.path == original
    if package is None:
        pytest.skip("Optional actor JSON codec is absent")
    return ResponseWire(package, reference)


@pytest.mark.parametrize("line", [
    r'{"z":[true,null,false,1,2],"a":{"full":"C:\\a","k":"x\"y","A":"a/b"}}',
    r'{"numbers":[-0,-0.0,0.0,1e-07,1e+20,1.12345678901234567,2.2e-308]}',
    r'{"x":[123456789012345678901234567890,-123456789012345678901234567890]}',
    r'{"card":"\u00e5\u00e4\u00f6 \ud83e\udd8a","text":"龍","\u007f":true}',
    r'{"lone":"\ud800"}',
    json.dumps({"controls": "".join(map(chr, range(128)))}),
    json.dumps({"controls": "".join(map(chr, range(127)))}),
])
def test_response_digest_matches_pinned_json(codec, line):
    result = codec.loads(line)
    expected = json.loads(line)
    assert json.dumps(result) == json.dumps(expected)
    assert codec.digest(result) == reference(expected)


def test_errors_and_nonfinite_response_keep_original_behavior(codec):
    with pytest.raises(json.JSONDecodeError):
        codec.loads('{"broken":')
    for token in ("NaN", "Infinity", "-Infinity", "1e999"):
        with pytest.raises(ValueError):
            codec.digest(codec.loads('{"x":' + token + '}'))


def test_lanes_do_not_share_digest_hints(codec):
    barrier = Barrier(4)

    def check(i):
        value = codec.loads(json.dumps({"lane": i, "value": i if i % 2 else -0.0}))
        barrier.wait(timeout=10)
        assert codec.digest(value) == reference(value)
        value["value"] = 1e-7
        assert codec.digest(value) == reference(value)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check, range(4)))


@pytest.mark.parametrize("extra", [{"n": 1}, {"n": 1e-7}, {"n": [-0.0, 0.1]}])
def test_pimc_timing_floats_only_relax_digest_after_removal(codec, extra):
    line = json.dumps(dict(_pimc_profile={"engine_ms": 1e-7, "steps": 3}, **extra))
    result = codec.loads(line)
    assert codec.digest(result) == reference(result)
    result = codec.loads(line)
    result.pop("_pimc_profile")
    assert codec.digest(result) == reference(extra)


@pytest.mark.parametrize("text", [
    "a\x7fb", "Åäö", "“quoted” and ’", "龍", "🦊", "\\u201c and “", "x\\🦊\n\"",
    "".join(chr(i) for i in range(128, 200)), "龍" * 1000,
])
def test_response_digest_ascii_escaping(codec, text):
    line = json.dumps({text: [text, {text: True}], "empty": None}, ensure_ascii=False)
    result = codec.loads(line)
    assert result == json.loads(line)
    assert codec.digest(result) == reference(result)


def test_choice_is_detached_and_does_not_consume_rpc_hint(codec):
    pending = codec.loads('{"key":"\\u201d"}')
    encoded = b'["play_card",{"card_index":0},{"nested":[1e-07,-0.0,1.12345678901234567]}]'
    result = codec.choice(encoded)
    assert json.dumps(result) == json.dumps(json.loads(encoded))
    result[2]["nested"].clear()
    assert codec.choice(encoded) == json.loads(encoded)
    assert codec.digest(pending) == reference(pending)


def test_action_commands_preserve_exact_wire_and_mutations(codec):
    cmd = dict(cmd="action", action="play_card", args={"card_index": 1})
    assert codec.dumps(cmd) == json.dumps(cmd)
    cmd["args"]["card_index"] = 2
    assert codec.dumps(cmd) == json.dumps(cmd)
    cmd["args"] = {"x": 1.0, "y": True}
    assert codec.dumps(cmd) == json.dumps(cmd)
    cmd["args"] = {"y": 1, "x": 1}
    assert codec.dumps(cmd) == json.dumps(cmd)
    for value in ({"cmd": "get_map"}, {"cmd": "restore", "path": "ö"}, {"type": "error"}):
        assert codec.dumps(value) == json.dumps(value)


def test_response_digest_after_mutation_and_hint_replacement(codec):
    first = codec.loads('{"x":{"hp":1},"z":[true,2]}')
    first["x"]["hp"] = 2
    first["a"] = -0.0
    assert codec.digest(first) == reference(first)
    first["z"][0] = 1
    assert codec.digest(first) == reference(first)
    old = codec.loads('{"x":true}')
    new = codec.loads('{"x":1}')
    assert codec.digest(old) == reference(old)
    assert codec.digest(new) == reference(new)


def test_canonical_writer_matches_sorted_bytes_and_resolves_collisions():
    encoder = pytest.importorskip("_response_canonical_v2").Encoder()
    slots = {}
    for i in range(2049):
        key = f"name-{i}"
        h = hash(key) & ((1 << 64) - 1)
        slot = (h ^ (h >> 21)) & 2047
        if slot in slots:
            pair = slots[slot], key
            break
        slots[slot] = key
    text = "".join(map(chr, range(256))) + "🦊\ud800"
    cases = [{k: i} for i, k in enumerate(pair * 10)]
    cases += [{"z": text, "a": None}, {"a": False, "z": [True, -0.0]}]
    cases += [{str(i): i, "common": [i, str(i)]} for i in range(520)]
    cases += [{"\n": {"a": 2**31 - 1, "z": -(2**31)}, "🦊": [1e-7, 5e-324, 1.0, 1e90]}]
    cases += [{str(i): i for i in range(64)}, {"x": "a" * 65528}]
    for value in cases:
        assert encoder.encode(value) == json.dumps(
            value, separators=(",", ":"), sort_keys=True, allow_nan=False
        ).encode()


def test_canonical_writer_limits_keep_reference_digest(codec):
    encoder = pytest.importorskip("_response_canonical_v2").Encoder()
    deep = 1
    for _ in range(40):
        deep = [deep]
    for value in ({"x": 1 << 80}, {"x": "a" * 65529}, {"key" * 100: 1}, {"a": deep},
                  {str(i): i for i in range(65)}):
        assert encoder.encode(value) is None
        assert codec.digest(codec.loads(json.dumps(value))) == reference(value)
        assert encoder.encode({"fresh": 1}) == b'{"fresh":1}'
    for value in ({1: "int key"}, (1, 2), float("inf"), float("nan")):
        assert encoder.encode(value) is None


@pytest.fixture
def rows(codec):
    pytest.importorskip("_response_canonical_v2")
    from response_wire import _RowWire
    return _RowWire(codec, RuntimeError)


def test_row_wire_private_commands_and_ordinary_responses(rows, codec):
    command = {"cmd": "action", "action": "play_card", "args": {"index": 1}}
    assert json.loads(rows.dumps(command)) == dict(command, _public_rows_v1=True)
    assert "_public_rows_v1" not in command
    trace = {"command": command, "response_digest": "test"}
    assert rows.dumps(trace) == json.dumps(trace)
    assert rows.dumps({"cmd": "save_restore"}) == json.dumps({"cmd": "save_restore"})
    untouched = codec.loads('{"draw_pile":[{"id":"strike"}]}')
    assert rows.digest(untouched) == reference(untouched)
    assert rows.rows.serial == 0


def test_private_rows_follow_wire_order_and_rebuild_independent_trees(rows, codec):
    first = {"name": "🦊", "stats": [{"x": [1, {"y": 2}]}], "exact": -0.0, "flags": [False, True]}
    second = {"id": 2, "text": "\u0080\n", "rest": {"rows": [1, 2, 3]}}
    response = {"_public_rows_v1": [1, 0],
                "player": {"relics": [[0, first]], "deck": [0, [1, second]]},
                "combat_state": {"player": {"deck": [1, 0], "relics": [0]},
                                 "draw_pile": [1], "exhaust_pile": [0], "play_pile": [0],
                                 "discard_pile": [1], "public_combat_history": [1, {"x": 1}]},
                "draw_pile": [1, 0, None], "hand": [1, 2],
                "other": {"player": {"deck": [0]}, "play_pile": [1]}}
    actual = rows.digest(response)
    assert "_public_rows_v1" not in response
    assert actual == reference(response)
    assert response["other"] == {"player": {"deck": [0]}, "play_pile": [1]}
    assert response["hand"] == [1, 2]
    assert response["draw_pile"] == [second, first, None]
    assert response["combat_state"]["public_combat_history"] == [second, {"x": 1}]
    expected = json.loads(json.dumps([first, second]))
    first.clear()
    response["player"]["deck"][0]["stats"][0]["x"][1].clear()
    response["player"]["deck"][1]["rest"]["rows"].clear()
    assert response["player"]["relics"] == [expected[0]]
    assert response["combat_state"]["player"]["deck"] == expected[::-1]
    follow = codec.loads('{"_pimc_profile": 0.125, "_public_rows_v1": [2,2], "draw_pile":[0,1]}')
    follow.pop("_pimc_profile")
    assert rows.digest(follow) == reference({"draw_pile": expected})
    assert codec._pending is None
    assert follow == {"draw_pile": expected}


def test_row_wire_table_follows_simulator_across_threads(rows, codec):
    from response_wire import _RowWire

    other = _RowWire(codec, RuntimeError)
    for wire, name in [(rows, "one"), (other, "two")]:
        wire.digest({"_public_rows_v1": [1, 0], "play_pile": [[0, {"name": name}]]})
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in [2, 3]:
            for wire, name in [(other, "two"), (rows, "one")]:
                response = {"_public_rows_v1": [i, 1], "play_pile": [0]}
                assert pool.submit(wire.digest, response).result() == reference({"play_pile": [{"name": name}]})


def test_private_rows_reset_only_between_messages(rows):
    entries = [[i, {"id": i}] for i in range(1024)]
    full = {"_public_rows_v1": [1, 0], "play_pile": entries + [1023, 0, {"id": 1024}]}
    assert rows.digest(full) == reference(full)
    assert full["play_pile"][-3:] == [{"id": 1023}, {"id": 0}, {"id": 1024}]
    reset = {"_public_rows_v1": [2, 0], "draw_pile": [[0, {"new": 1}], 0]}
    assert rows.digest(reset) == reference({"draw_pile": [{"new": 1}, {"new": 1}]})


@pytest.mark.parametrize("value", [{"x": 2**80}, {"label": "a" * 65536},
                                   {"x": "b" * 315}, {"x": "z" * 1350}])
def test_private_rows_handles_large_canonical_and_python_fallback(rows, value):
    for i in [1, 2]:
        payload = [0] * (1100 if len(str(value)) < 2000 else 2)
        response = {"_public_rows_v1": [i, i - 1], "exhaust_pile": ([[0, value]] if i == 1 else [0]) + payload}
        assert rows.digest(response) == reference(response)
        assert all(row == value for row in response["exhaust_pile"])
    fresh = {"_public_rows_v1": [3, 1], "x": "ok"}
    assert rows.digest(fresh) == reference({"x": "ok"})


@pytest.mark.parametrize("header,items", [
    ([0, 0], []), ([1, 1], []), ([True, 0], []), ([1, False], []), ([1], []), (None, []),
    ([1, 0], [-1]), ([1, 0], [0]), ([1, 0], [[0, {}], [0, {}]]), ([1, 0], [[1, {}]]),
    ([1, 0], [[0, None]]), ([1, 0], [[False, {}]]), ([1, 0], [1.0]), ([1, 0], [False]),
    ([1, 0], [[0, {}], 1]), ([1, 0], [[i, {}] for i in range(1025)]),
])
def test_private_rows_reject_invalid_traffic_and_invalidate(rows, header, items):
    with pytest.raises(RuntimeError, match="Invalid public row response"):
        rows.digest({"_public_rows_v1": header, "draw_pile": items})
    with pytest.raises(RuntimeError, match="Invalidated"):
        rows.digest({"_public_rows_v1": [1, 0], "draw_pile": []})
