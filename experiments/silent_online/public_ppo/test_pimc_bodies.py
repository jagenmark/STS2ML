"""Exercise the optional per-root Schema 13 combat encoder without a model."""

import marshal
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import pimc_bodies as bodies
import schema12_features as wire
from schema13_features import CommandHistory


def history(count):
    return CommandHistory([("end_turn", {"phase": "combat_play", "turn": i}) for i in range(count)])


def frame(combat, groups, commands):
    prefix, latest = wire.pack_history(commands)
    groups = list(groups) + ([latest] if latest else [])
    layout = b"".join((len(g) // wire.RECORD.size).to_bytes(2, "little") for g in groups)
    return b"".join([wire.base.HEADER.pack(combat, len(groups), len(prefix) // wire.RECORD.size),
                     layout, prefix, *groups])


@pytest.mark.parametrize("initial", [0, 1, 5])
def test_refresh_history_and_preserve_distinct_actions(initial, monkeypatch):
    if not hasattr(wire._native, "board_frame"):
        monkeypatch.setattr(wire, "_board_frame", frame)
    groups = [b"a" * wire.RECORD.size, b"b" * (2 * wire.RECORD.size)]
    src = history(initial)
    item = bodies.PublicBody((frame(True, groups, src), [b"end"], np.zeros(1, np.float32), None), src)
    for n in (1, 7, 0, wire.base.HISTORY_LIMIT + 2):
        commands = history(n)
        board, docs, prior, extra = item.resolve(commands)
        assert board == frame(True, groups, commands)
        assert docs == [b"end"] and prior.tolist() == [0] and extra is None
        docs.clear()
        prior.fill(9)


def test_typed_keys_capacity_and_clear(monkeypatch):
    monkeypatch.setitem(sys.modules, "root_signals", SimpleNamespace(root_signals=lambda state: None))
    if not hasattr(wire._native, "board_frame"):
        monkeypatch.setattr(wire, "_board_frame", frame)
    if wire._key_encoder is None:
        monkeypatch.setattr(wire, "_key_encoder", lambda state: marshal.dumps(state, 2))

    def encode(view, legal, **options):
        assert options == dict(include_teacher=False, share_history=False, canonical=True)
        board = frame(True, [bytes(wire.RECORD.size)], view["observed_history"])
        return board, [b"end"], np.zeros(1, np.float32), None

    def request(cache, visible, *, slot=1, n=0):
        view = dict(macro_context={"a": (1,)}, visible=visible, observed_history=history(n))
        legal = [SimpleNamespace(kind="end_turn", args={"slot": slot})]
        return cache.encode(view, {}, legal, encode)

    cache = bodies.PublicBodies()
    request(cache, 1)
    cache.capacity = cache.used + 256
    request(cache, 1, n=4)
    request(cache, True)
    request(cache, True, slot=2)
    request(cache, 1)
    assert (cache.hits, cache.misses) == (1, 4)
    assert 0 < cache.used <= cache.capacity and len(cache.items) == 1
    cache.clear()
    assert not cache.used and not cache.items
    request(cache, 1)
    assert cache.misses == 5
    disabled = bodies.PublicBodies(capacity=0)
    request(disabled, 1)
    assert not disabled.used and not disabled.items


def test_unsupported_codec_or_options(monkeypatch):
    monkeypatch.setattr(bodies, "ACTIVE", {"hand_damage": True})
    assert bodies.combat_cache() is None
    monkeypatch.setattr(bodies, "ACTIVE", {"commit_smith": True})
    monkeypatch.setattr(wire, "_key_encoder", None)
    assert bodies.combat_cache() is None
