"""An address or wire slot must never substitute for exact public content."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from . import forest, public_codec


@pytest.fixture
def codec():
    module = public_codec.load()
    if module is None:
        pytest.skip("Set both S16_PUBLIC_CODEC pins for the accelerated-path tests")
    return module


def test_repeated_scalar_validation_tracks_both_contracts_and_each_owner(codec):
    ci, ai = {"c": 1}, {"a": 0}
    context = {"c": 0}
    rows = ({"a": 1}, {"a": False})
    def validate():
        return codec.valid_maps(context, rows, ci, ai)
    assert validate() and validate()
    for data, key in ((rows[0], "a"), (rows[1], "a"), (context, "c")):
        for bad in (float("nan"), 1e99, -float("inf"), "0", [], 2**64):
            data[key] = bad
            assert not validate()
            data[key] = 0.0
            assert validate()
    for index, key in ((ci, "c"), (ai, "a")):
        old = index.pop(key)
        assert not validate()
        index[key] = old
        assert validate()
    assert not codec.valid_maps({"unknown": 1}, rows, ci, ai)
    assert not codec.valid_maps(context, (rows[0], {"unknown": 1}), ci, ai)
    rows[1].clear()
    assert validate()
    rows[1].update(a=1, unknown=0)
    assert not validate()
    many = ({"a": 1},) * 130
    assert codec.valid_maps(context, many, ci, ai)
    many[3]["a"] = None
    assert not codec.valid_maps(context, many, ci, ai)


def test_typed_slots_reorder_nested_mutation_and_detachment(codec):
    try:
        encoder = forest.require_extension().fast_encode
    except FileNotFoundError:
        pytest.skip("No matching prebuilt S15 encoder")
    slots = {}
    key = codec.wire_keys(encoder, slots)
    row = {"id": "CARD.DEFEND", "a": [{"index": 1, "power": 0.0}], "b": False}
    template = deepcopy(row)
    other = deepcopy(row)
    clone = deepcopy(row)
    slots[id(row)] = row, 0, False
    slots[id(other)] = other, 1, False
    slots[id(clone)] = clone, 0, False
    initial = key([row, other])
    assert initial == tuple(map(encoder, (row, other)))
    assert key([clone, clone]) == initial
    assert codec.wire_info(key) == (2, 2, 2)
    for value in (True, 1, 1.0, -0.0, 0.0, {"k": 3}, ["a", "b"]):
        clone["a"][0]["power"] = value
        assert key(clone) == encoder(clone)
        assert key([clone, other]) == tuple(map(encoder, (clone, other)))
        assert key(row) == encoder(template)
        assert key([row, other]) == initial
    clone["a"][0]["power"] = {"x": (3,)}
    assert key([clone]) == encoder([clone])
    clone["a"][0]["power"] = 0.0
    clone["a"][0]["index"] = clone["a"][0].pop("index")
    assert key(clone) == encoder(clone) != encoder(template)
    # A reset may assign an old slot to an entirely new row. The key must
    # depend only on current content and never include the wire address.
    slots.clear()
    fresh = {"index": 99, "id": "another"}
    slots[id(fresh)] = fresh, 0, False
    assert key([fresh]) == (encoder(fresh),)
    assert key([fresh, row]) == encoder([fresh, row])
    for link in ((row, 0, False), (fresh, True, False), (fresh, 1024, True), None):
        slots[id(fresh)] = link
        assert key([fresh]) == encoder([fresh])
    assert key([None]) == encoder([None])
    assert key([]) == encoder([])
    assert codec.wire_keys(SimpleNamespace(), {}) is NotImplemented
