import pytest

import numeric
from public_cache import reuse_public


def test_public_cache_tracks_order_types_mutation_and_projection_options():
    calls = []

    @reuse_public
    def project(card, **kw):
        calls.append(None)
        return len(calls)

    card = {"stats": {"Damage": 4, "damage": 5}}
    assert project(card, living_slots=(0,)) == project(card.copy(), living_slots=(0,)) == 1
    assert project(card, living_slots=(1,)) == 2
    card["stats"] = {"damage": 5, "Damage": 4}
    assert project(card, living_slots=(0,)) == 3
    card["stats"]["Damage"] = 4.0
    assert project(card, living_slots=(0,)) == 4
    assert project(card, pile=True) == 5


def test_cached_wire_retains_canonical_order_and_rejects_nonfinite_values():
    a = {"card": 1, "target": 3}
    b = {"target": 3, "card": 1}
    assert numeric._repeated_wire(a) == numeric._repeated_wire(b) == numeric.wire(a)
    a["card"] = float("nan")
    with pytest.raises(ValueError):
        numeric._repeated_wire(a)
