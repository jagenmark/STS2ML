"""Differential checks for public combat projection with independent episode caches."""

from copy import deepcopy
import json
import shutil
import sys
from types import MappingProxyType
from unittest.mock import patch

import pytest

from .. import projection
from ..accelerated import FastRows, kernels
from ..calc import Facts
from ..dispatch import current
from ..fast_search import Native
from ..native_actor import Staged
from .fixtures import commands, fight, selector

pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or not shutil.which("g++"), reason="Windows CPython and g++ required"
)


@pytest.fixture
def paths():
    if not hasattr(kernels(), "combat_project"):
        pytest.skip("Requires the fused combat projection extension")
    from ..combat_projection import project

    return (projection.project, FastRows(json.dumps)), (project, FastRows(json.dumps))


def compare(paths, state, *, calculate=True, mode=1, **options):
    actions = commands(state)[::-1]
    original = deepcopy((state, actions))
    outputs = []
    for project, cache in paths:
        calls = []
        decision = project(
            state,
            actions,
            mode=mode,
            calculate=calculate,
            facts=Facts(search=Native(solve=kernels().solve)) if calculate else None,
            cache=cache,
            on_projected=lambda: calls.append(current.get()),
            **options,
        )
        assert calls == [cache]
        assert current.get() is None
        assert (state, actions) == original
        assert all(a is b for a, b in zip(decision.bindings, actions, strict=True))
        decision.validate()
        packed = Staged.accelerated(decision, cache)
        outputs.append((decision, tuple(a.tobytes() for a in packed.arrays)))
    assert outputs[0][0] == outputs[1][0]
    assert outputs[0][1] == outputs[1][1]
    return outputs[0][0]


def test_native_dispatch_cold_warm_and_mutated(paths):
    state = fight()
    with patch.object(kernels(), "combat_project", wraps=kernels().combat_project) as native:
        first = compare(paths, state)
        assert compare(paths, state) == first
        assert native.call_count == 2
    state["energy"] = 1
    state["round"] += 1
    state["player"]["block"] = 3
    state["player"]["potion_slots"].reverse()
    state["player"]["potions"][0]["can_discard"] = True
    state["enemies"][0]["hp"] -= 2
    state["enemies"].reverse()
    state["hand"][0].update(index=8, target_type="AnyEnemy")
    state["hand"][0]["damage_by_target"][0]["damage"] = 9
    state["hand"].reverse()
    state["discard_pile"] = [state["draw_pile"].pop()]
    state["observed_history"].append(["end_turn", {}])
    state["public_combat_history"].append(dict(round=3, enemies=deepcopy(state["enemies"])))
    changed = compare(paths, state, mode=0)
    assert changed.refs != first.refs and changed.mode == 0
    assert compare(paths, fight()) == first


def test_public_boundary_and_forced_menu(paths):
    state = fight()
    first = compare(paths, state)
    state.update(seed="unused", private={"roll": 99}, hidden_draw_order=[2, 1, 0])
    state["player"]["rng_state"] = 100
    state["hand"][0]["instance_id"] = "unused"
    assert compare(paths, state) == first
    state["hand"] = []
    state["player"].update(potions=[], potion_slots=[-1, -1, -1])
    forced = compare(paths, state)
    assert tuple(row.role for row in forced.menu) == ("end_turn",)


def test_optional_rows_and_fallbacks(paths):
    state = fight()
    state.update(
        known_draw=state["draw_pile"][:2],
        orbs=[dict(type="LIGHTNING_ORB", passive=3, evoke=8)],
        osty=dict(hp=5, max_hp=6, alive=True),
    )
    expected = compare(paths, state, event_bias=[0.25] * len(commands(state)))
    assert {"orb", "osty", "known_draw"} <= {r.role for r in expected.board}
    compare(paths, dict(selector(), combat_state=fight()))


def test_custom_hooks_and_nested_dispatch(paths):
    state = fight()
    actions = commands(state)
    outer = object()
    token = current.set(outer)
    try:
        for project, cache in paths:
            order = []

            def calculate(decision):
                order.append(("calc", current.get()))
                return decision

            project(
                state,
                actions,
                cache=cache,
                hooks=projection.Hooks(calc=calculate),
                on_projected=lambda: order.append(("projected", current.get())),
            )
            assert order == [("projected", cache), ("calc", cache)]
            assert current.get() is outer
    finally:
        current.reset(token)


def test_non_dict_player_uses_generic_projection(paths):
    state = fight()
    actions = commands(state)
    state["player"] = MappingProxyType(state["player"])
    with patch.object(kernels(), "combat_project", side_effect=AssertionError):
        baseline, candidate = [fn(state, actions, cache=cache) for fn, cache in paths]
    assert baseline == candidate


def test_inventory_rebases_when_an_inactive_enemy_is_added(paths):
    state = fight()
    original = compare(paths, state)
    # Preserve both target addresses but shift the inventory offset by one.
    state["enemies"].append(dict(state["enemies"][0], hp=0, index=30))
    shifted = compare(paths, state)
    assert len(shifted.board) == len(original.board) + 1
    assert compare(paths, fight()) == original


def test_context_cache_invalidations(paths):
    state = fight()
    initial = compare(paths, state)
    state["energy"] = 0
    state["play_pile"] = []
    assert compare(paths, state).board[0].fields["play_pile_count"] == 0
    state.update(play_pile_count=1, play_pile=[state["draw_pile"][0]])
    assert compare(paths, state).board[0].fields["play_pile_count"] == 1
    state["context"]["boss"]["id"] = "QUEEN_BOSS"
    compare(paths, state)
    assert compare(paths, fight()) == initial


@pytest.mark.parametrize(
    "invalid",
    [
        lambda s, a: s.update(unclassified_field=1),
        lambda s, a: s.update(pile_order="ordered"),
        lambda s, a: s["player"].update(deck_size=0),
        lambda s, a: s["player"].update(potion_slots=[3, -1, True]),
        lambda s, a: s["player"].update(unclassified_field=1),
        lambda s, a: s["enemies"][0].update(index=20),
        lambda s, a: s["hand"][0].update(index=True),
        lambda s, a: s["hand"][0]["damage_by_target"][0].update(target_index=20),
        lambda s, a: a.pop(),
        lambda s, a: a.append(a[0]),
    ],
    ids=(
        "root",
        "visibility",
        "deck",
        "slots",
        "player",
        "enemy",
        "hand",
        "preview",
        "missing",
        "duplicate",
    ),
)
def test_rejection_and_cache_recovery(paths, invalid):
    expected = compare(paths, fight())
    state = fight()
    actions = commands(state)
    invalid(state, actions)
    for project, cache in paths:
        with pytest.raises(ValueError):
            project(
                state,
                actions,
                calculate=True,
                cache=cache,
                on_projected=lambda: pytest.fail("Dispatched before validation"),
            )
        assert current.get() is None
    assert compare(paths, fight()) == expected


@pytest.mark.parametrize(
    "options",
    [
        dict(mode=-1),
        dict(event_bias=(0.0,)),
        dict(event_bias=(float("nan"),) * len(commands(fight()))),
        dict(hooks=projection.Hooks(calc=lambda decision: decision)),
    ],
    ids=("mode", "short-bias", "nonfinite-bias", "conflicting-hooks"),
)
def test_projection_options_validated_before_dispatch(paths, options):
    state = fight()
    for project, cache in paths:
        with pytest.raises(ValueError):
            project(
                state,
                commands(state),
                calculate=True,
                cache=cache,
                on_projected=lambda: pytest.fail("Dispatched before validation"),
                **options,
            )
        assert current.get() is None


def test_dispatch_failure_restores_context(paths):
    state = fight()

    def interrupt():
        raise RuntimeError("interrupted dispatch")

    for project, cache in paths:
        with pytest.raises(RuntimeError, match="interrupted dispatch"):
            project(state, commands(state), calculate=True, cache=cache, on_projected=interrupt)
        assert current.get() is None
    compare(paths, state)
