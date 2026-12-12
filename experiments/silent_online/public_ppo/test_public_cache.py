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


def test_private_pile_sort_uses_current_typed_json_and_canonical_bytes():
    import sys

    if sys.version_info[:2] != (3, 14) or numeric.SCHEMA != 13:
        pytest.skip("Optional actor ABI")
    import rollout
    keys = getattr(rollout.PrivateSession, "_pile_keys", None)
    if keys is None:
        pytest.skip("Private JSON codec disabled")
    card = {"id": "CARD.EXAMPLE", "stats": {"damage": 1}}
    for value in (1, 1.0, True, 0.0, -0.0, None, "A\nλ", [1, 2], {"a": False}, 2**80):
        card["stats"]["damage"] = value
        assert keys.key(card) == numeric.wire(card)
    for value in (float("nan"), float("inf"), -float("inf")):
        card["stats"]["damage"] = value
        with pytest.raises(ValueError):
            keys.key(card)
    rows = [{"id": "B"}, {"id": "A"}, {"id": "A"}]
    board = dict(pile_order="unordered", draw_pile=rows, discard_pile=[], exhaust_pile=[],
                 play_pile=[], player_powers=[{"visible": False}])
    actual = numeric.public_board({"combat_state": board}, pile_key=keys.key)["combat_state"]
    assert actual == numeric.public_board(board)
    assert actual["player_powers"] is None
    assert actual["draw_pile"][0] is rows[1] and actual["draw_pile"][1] is rows[2]
    assert rows[0]["id"] == "B"
    with pytest.raises(ValueError, match="Unreviewed pile visibility"):
        numeric.public_board(dict(board, pile_order="ordered"), pile_key=keys.key)
