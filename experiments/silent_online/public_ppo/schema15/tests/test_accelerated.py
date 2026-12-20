"""Cross-check accelerated projection, native search and typed CSR on CPU."""

from dataclasses import replace
import json
import shutil
import sys

import pytest

from .. import coverage_gate, routes
from ..accelerated import FastRows, kernels
from ..benchmark import qualify
from ..calc import Facts
from ..calc_combat import Body, Fight, Hit, Play, coupled_search
from ..fast_search import Native
from ..dispatch import current
from ..manifest import LAYOUTS
from ..projection import numeric
from ..projection import project
from ..staging import stage
from .fixtures import commands, fight, macro_states, selector

pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or not shutil.which("g++"), reason="Windows CPython and g++ required"
)


@pytest.fixture
def cache():
    return FastRows(json.dumps)


def test_native_numeric_layouts(cache):
    for layout in LAYOUTS:
        for value in (None, False, True, 0, -3, 0.125):
            fields = dict.fromkeys(reversed(layout.fields), value)
            assert cache.numeric(layout.role, fields) == numeric(layout.role, fields)
    for fields in ({"invalid": None}, {"energy": float("inf")}, {"energy": "1"}):
        with pytest.raises(ValueError):
            cache.numeric("context", fields)


def test_card_cache_ownership_and_dispatch_reset(cache):
    state = fight()
    for index in (8, 3, 8):
        state["hand"][0]["index"] = index
        state["hand"][0]["damage_by_target"][0]["damage"] = index
        state["draw_pile"] = [dict(state["hand"][1], index=i) for i in range(index)]
        actions = commands(state)[::-1]
        assert project(state, actions, cache=cache, calculate=True) == project(
            state, actions, calculate=True
        )
    state["hand"][0]["index"] = True
    with pytest.raises(ValueError):
        project(state, [], cache=cache)
    assert current.get() is None


@pytest.mark.parametrize("state", [fight(), *macro_states()])
def test_complete_forest_and_payload(cache, state):
    actions = commands(state)
    expected = project(state, actions, calculate=True)
    for _ in range(2):
        actual = project(
            state,
            actions,
            calculate=True,
            cache=cache,
            facts=Facts(search=Native(solve=kernels().solve)),
        )
        assert actual == expected
        batch = cache.pack_decision(actual)
        batch.validate()
        baseline = stage(r.live for root in (*expected.board, *expected.menu) for r in root.walk())
        for name in ("offsets", "layouts", "masks", "ordinals", "values"):
            assert getattr(batch, name).tobytes() == getattr(baseline, name).tobytes()


def test_pair_order_and_rejections(cache):
    state = dict(selector(), min_select=2)
    actions = commands(state)[::-1]
    assert project(state, actions, cache=cache, calculate=True) == project(
        state, actions, calculate=True
    )
    for invalid in [actions[:-1], [actions[0], *actions[:-1]]]:
        with pytest.raises(ValueError):
            project(state, invalid, cache=cache, calculate=True)
    actions[0].args["indices"] = "0,01"
    with pytest.raises(ValueError):
        project(state, actions, cache=cache, calculate=True)


def test_removal_checks_every_card(cache):
    state = dict(selector(), min_select=2, selection_source={"purpose": "remove"})
    actions = commands(state)
    assert project(state, actions, cache=cache, calculate=True) == project(
        state, actions, calculate=True
    )
    state["cards"][-1]["is_unremovable"] = True
    for path in (None, cache):
        with pytest.raises(ValueError, match="Ineligible removal"):
            project(state, actions, cache=path, calculate=True)


def test_route_branches_and_dead_ends(cache):
    cache.graph = {
        (1, 0): ("Shop", [(2, 1), (2, 0)]),
        (1, 1): ("Unknown", [(2, 0), (2, 2)]),
        (2, 0): ("Elite", [(3, 0)]),
        (2, 1): ("RestSite", [(3, 0)]),
        (2, 2): ("Monster", []),
        (3, 0): ("Boss", []),
    }
    roots = [(1, 0), (1, 1), (2, 2)]
    for memory in (routes.Memory(odds=None), routes.Memory(odds=None, fire=True), routes.Memory()):
        assert cache.summaries(roots, memory) == routes.summaries(cache.graph, roots, memory)


def test_validate_against_current_owner_and_flags(cache):
    state = fight()
    d = project(state, commands(state), cache=cache)
    cache.pack_decision(d)
    # An unchanged hand still needs the target checked against its new owner.
    invalid = replace(d, board=(d.board[0], d.board[0], *d.board[2:]))
    with pytest.raises(ValueError, match="target"):
        cache.validate(invalid)
    ctx = d.board[0]
    bad = replace(ctx, live=replace(ctx.live, mask=16))
    with pytest.raises(ValueError, match="flags"):
        cache.pack_decision(replace(d, board=(bad, *d.board[1:])))
    with pytest.raises(ValueError):
        cache.validate(replace(d, refs=((0, 0), *d.refs[1:])))
    with pytest.raises(ValueError):
        cache.validate(replace(d, event_bias=(float("nan"), *d.event_bias[1:])))


def test_generated_shiv_thorns_and_revival():
    search = Native(solve=kernels().solve)
    attack = tuple(Play(1, 1, targets=(i,), amounts=(6,), preview=True) for i in range(2))
    cards = (attack, attack, (Play(1, 0, block=6, shivs=1),))
    for hp in (1, 3, 10):
        for revives in (True, False):
            f = Fight(
                Body(hp),
                (Body(7, thorns=2, revives=revives), Body(3)),
                ((Hit(3, "capped", 3),), ()),
                energy=3,
                hand_size=3,
            )
            for cap in (1, 6, 192):
                assert search(f, cards, cap=cap) == coupled_search(f, cards, cap=cap)
    assert search.hits and search.fallback


@pytest.mark.skipif(
    not (coverage_gate.ART / "stress.json.gz").is_file(), reason="Frozen panel required"
)
def test_frozen_native_parity():
    result = qualify(coverage_gate.panel(), Native(solve=kernels().solve))
    assert result["decisions"] == 407
    assert result["forced"] == 39
    assert result["native"] == 318 and not result["fallback"]
