"""Compare public route summaries with the original Python transition rules."""

import json
import random
import shutil
import sys

import pytest

from .. import routes
from ..accelerated import kernels

pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or not shutil.which("g++"), reason="Windows CPython and g++ required"
)


@pytest.fixture
def fast():
    if not hasattr(kernels(), "route_odds"):
        pytest.skip("Requires the isolated route-odds extension")
    from ..route_odds import RouteRows as FastRows

    return FastRows(json.dumps)


def compare(fast, roots, memory):
    expected = routes.summaries(fast.graph, roots, memory)
    actual = fast.summaries(roots, memory)
    assert tuple(actual) == tuple(expected)
    for point, row in expected.items():
        got = actual[point]
        assert got == row
        # The pre-existing missing-odds kernel uses its own field insertion order.
        if memory.odds is not None or memory.fire is None or memory.event_only:
            assert tuple(got) == tuple(row)
        for key, value in row.items():
            assert type(got[key]) is type(value)
            if isinstance(value, float):
                assert got[key].hex() == value.hex()


def test_known_odds_reach_native(fast, monkeypatch):
    fast.graph = {
        (1, 0): ("Unknown", [(2, 0)]),
        (2, 0): ("Unknown", [(3, 0)]),
        (3, 0): ("Boss", []),
    }
    roots = [(1, 0)]
    expected = routes.summaries(fast.graph, roots, routes.Memory())

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("Ordinary public odds fell back to Python")

    monkeypatch.setattr(routes, "summaries", unexpected_fallback)
    assert fast.summaries(roots, routes.Memory()) == expected


def test_unknown_room_transitions(fast):
    # The dead end contributes no paths but prevents an all-shop suffix.
    # The boss ends the path even though it has a valid outgoing edge.
    fast.graph = {
        (1, 0): ("Unknown", [(2, 1), (2, 0)]),
        (1, 1): ("Unknown", [(2, 0)]),
        (1, 2): ("Shop", [(3, 0)]),
        (2, 0): ("Shop", [(3, 0)]),
        (2, 1): ("Monster", []),
        (3, 0): ("Unknown", [(4, 1), (4, 0)]),
        (4, 0): ("Unknown", [(5, 0)]),
        (4, 1): ("Unknown", [(5, 1), (5, 0)]),
        (5, 0): ("Elite", [(6, 0)]),
        (5, 1): ("RestSite", [(6, 0)]),
        (6, 0): ("Boss", [(7, 0)]),
        (7, 0): ("Unknown", []),
    }
    roots = [(2, 1), (1, 2), (1, 1), (1, 0), (3, 0), (6, 0)]
    for memory in (
        routes.Memory(),
        routes.Memory(shop=True, fire=True),
        routes.Memory(no_monster=True, fire=None),
        routes.Memory(odds=(0, 0, 0)),
        routes.Memory(odds=(90, 12, 21)),
        routes.Memory(odds=(130, 16, 54), no_monster=True),
        routes.Memory(odds=None),
        routes.Memory(odds=None, fire=None),
        routes.Memory(odds=None, event_only=True),
        routes.Memory(event_only=True, shop=True),
    ):
        compare(fast, roots, memory)


def test_random_public_dags(fast):
    rng = random.Random(231573)
    kinds = (*routes.KINDS, "Ancient", "Unknown", "Unknown")
    for _ in range(60):
        graph = {}
        for row in range(7):
            targets = [(row + 1, col) for col in range(3)]
            for col in range(3):
                kind = rng.choice(kinds)
                edges = rng.sample(targets, rng.randrange(1, 4))
                graph[row, col] = kind, edges
        for col in range(3):
            graph[7, col] = ("Boss" if col else "Monster"), []
        fast.graph = graph
        roots = rng.sample(list(graph), len(graph))
        compare(fast, roots, routes.Memory())
        compare(
            fast,
            roots,
            routes.Memory(
                odds=tuple(rng.randrange(121) for _ in range(3)),
                fire=rng.choice([True, False, None]),
                shop=rng.choice([True, False]),
                no_monster=rng.choice([True, False]),
                event_only=rng.choice([True, False]),
            ),
        )


def test_large_path_counts_keep_python_precision(fast):
    fast.graph = {
        (row, col): ("Monster", [(row + 1, 0), (row + 1, 1)])
        for row in range(54)
        for col in range(2)
    }
    fast.graph.update({(54, col): ("Boss", []) for col in range(2)})
    compare(fast, [(0, 0)], routes.Memory())


@pytest.mark.parametrize("target", [(1, 1), (1, 0), (2, 1)])
def test_bad_public_edges_rejected(fast, target):
    fast.graph = {
        (1, 0): ("Unknown", [target]),
        (1, 1): ("Shop", [(2, 0)]),
        (2, 0): ("Boss", []),
    }
    roots = [(1, 0)]
    with pytest.raises(ValueError, match="Invalid public DAG"):
        routes.summaries(fast.graph, roots, routes.Memory())
    with pytest.raises(ValueError):
        fast.summaries(roots, routes.Memory())


def test_memo_limit_preserves_iterator_and_unknown_roots(fast, monkeypatch):
    fast.graph = {(1, 0): ("Unknown", [(2, 0)]), (2, 0): ("Boss", [])}
    roots = [(2, 0), (1, 0), (9, 0)]
    expected = routes.summaries(fast.graph, roots, routes.Memory())
    monkeypatch.setattr(fast.native, "route_odds", lambda *args: None)
    assert fast.summaries(iter(roots), routes.Memory()) == expected


def test_invalid_fire_does_not_alias_true(fast):
    fast.graph = {(1, 0): ("Boss", [])}
    for fn in (fast.summaries, lambda r, m: routes.summaries(fast.graph, r, m)):
        with pytest.raises(KeyError):
            fn([(1, 0)], routes.Memory(fire=2))


def test_incremental_reuse_and_in_place_topology_change(fast):
    edges = [(2, 0)]
    fast.graph = {(1, 0): ("Unknown", edges), (2, 0): ("Boss", []), (2, 1): ("Boss", [])}
    compare(fast, [(1, 0)], routes.Memory())
    plan = fast.topology
    after = routes.Memory().advance("Unknown", "Event")
    compare(fast, [(2, 0)], after)
    assert fast.topology is plan and fast.route_misses == 0
    edges.append((2, 1))
    compare(fast, [(1, 0)], routes.Memory())
    assert fast.topology is not plan and fast.route_misses > 0
