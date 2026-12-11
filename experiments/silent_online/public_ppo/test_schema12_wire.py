"""Byte parity for the optional CPython actor encoder and the portable codec."""

import os
import random

import pytest

import schema12_features as wire


@pytest.fixture(scope="module")
def fast():
    if os.getenv("PUBLIC_SCHEMA13_FASTWIRE") != "1":
        pytest.skip("Build the actor encoder and set PUBLIC_SCHEMA13_FASTWIRE=1")
    import _schema12_wire

    assert wire._record is _schema12_wire.pack
    return wire._record


def test_wire_all_axes_and_roles(fast):
    rng = random.Random(17256)
    values = [0, False, True, 1, -3, 5.4, -0.5, None, "outside", [0.01, 1, -3]]
    for role in wire.ROLE_IDS:
        payload = {k: rng.choice(values) for k in wire.FIELD_INDEX if k not in ("id", "count", "second_boss_id")}
        payload.update(count=17, id=next(iter(wire.MODEL_IDS)), arbitrary={
            "nested": [None, 42, False, {"abc": 3.14, "description": "omitted"}],
            "ordered": (0.25, -2, "text", 1.1),
        })
        assert fast(role, payload) == wire._record_python(role, payload)


@pytest.mark.parametrize("role,payload,odds", [
    ("enemy", {"target_index": 1, "hp": 42}, None),
    ("macro", {"second_boss_id": wire.SECOND_BOSSES[0]}, None),
    ("action/play_card", {"hits": 1, "_schema12_overrides": {"hits": 3}}, None),
    ("action/choose_card_reward_alternative", {"count": 0}, None),
    ("event_odds", {"id": "test", "probability": 0.1}, {"test": 0.5}),
    ("hand", {"skills": 3, "description": "skip", "_schema12_internal": True}, None),
])
def test_wire_corrections_and_legacy_fields(fast, role, payload, odds):
    assert fast(role, payload, odds) == wire._record_python(role, payload, odds)


def test_wire_unknown_model_is_rejected(fast):
    with pytest.raises(ValueError, match="absent"):
        fast("hand", {"id": "CARD.UNREGISTERED_TEST_CARD"})
