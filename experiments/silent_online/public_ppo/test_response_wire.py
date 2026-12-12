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
    encoder = pytest.importorskip("_response_canonical_v1").Encoder()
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
    encoder = pytest.importorskip("_response_canonical_v1").Encoder()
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
