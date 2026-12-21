"""CPU-only byte comparisons for the private oversized deck-pool staging cache."""

from dataclasses import replace
import gc
import json
import shutil
import sys
from types import SimpleNamespace
import weakref

import pytest

from ..accelerated import FastRows, SPECS
from ..manifest import EXECUTION_FILES
from ..native_actor import Staged
from ..projection import record
from ..staging import stage
from .fixtures import fight, selector, view

pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or not shutil.which("g++"), reason="Windows CPython and g++ required"
)


@pytest.fixture
def cache():
    if "deck_cache.h" not in EXECUTION_FILES:
        pytest.skip("Requires the PERF-16 extension")
    return FastRows(json.dumps)


def large_fight():
    state = fight()
    deck = selector(32)["cards"] + state["player"]["deck"]
    state["player"].update(deck=deck, deck_size=len(deck))
    return state


def pool(d):
    return next(row for row in d.board if row.role == "deck_pool")


def stats(cache):
    return cache.native.deck_cache_stats(cache.payloads)


def compare(d, cache):
    d.validate()
    cache.native.deck_cache_enabled(False)
    try:
        expected = Staged.accelerated(d, FastRows(json.dumps))
    finally:
        cache.native.deck_cache_enabled(True)
    actual = Staged.accelerated(d, cache)
    for a, b in zip(actual.arrays, expected.arrays, strict=True):
        assert a.tobytes() == b.tobytes()
    assert actual.input.board == expected.input.board
    csr = stage(row.live for root in (*d.board, *d.menu) for row in root.walk())
    for name, a in zip(
        ("offsets", "layouts", "masks", "ordinals", "values"), actual.arrays[1:6], strict=True
    ):
        assert a.tobytes() == getattr(csr, name).tobytes()
    return actual


def test_offsets_prior_interning_and_repeated_occurrences(cache):
    state = large_fight()
    first = view(state, cache=cache)
    compare(first, cache)
    assert stats(cache) == (0, 1, 0, 1)
    # Changing earlier roots shifts preorder, tags, live fields and prior indices.
    state["player"]["relics"] = []
    second = view(state, cache=cache)
    assert pool(first) is pool(second)
    compare(second, cache)
    assert stats(cache) == (1, 1, 1, 1)
    compare(replace(second, board=(*second.board, pool(second))), cache)
    assert stats(cache) == (3, 1, 3, 1)


def test_one_slot_identity_replacement_and_episode_ownership(cache):
    d = view(large_fight())
    ref = weakref.ref(pool(d))
    clone = replace(d, board=tuple(replace(r) if r.role == "deck_pool" else r for r in d.board))
    assert pool(d) == pool(clone) and pool(d) is not pool(clone)
    for decision in (d, clone, d):
        compare(decision, cache)
    assert stats(cache) == (0, 3, 0, 3)
    other = FastRows(json.dumps)
    compare(d, other)
    assert stats(other) == (0, 1, 0, 1)
    del d, decision, other
    gc.collect()
    assert ref() is not None
    cache.payloads = cache.native.new_cache()
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize(
    "role,rows,eligible",
    [
        ("deck_pool", 64, False),
        ("deck_pool", 65, True),
        ("deck_pool", 512, True),
        ("deck_pool", 513, False),
        ("player", 65, False),
    ],
)
def test_role_and_size_limits(cache, role, rows, eligible):
    d = view(fight())
    leaf = record("deck_pool_item", dict(count=1, upgrades=0))
    root = record(role, children=(leaf,) * (rows - 1))
    d = replace(d, board=tuple(root if r.role == "deck_pool" else r for r in d.board))
    for _ in range(2):
        compare(d, cache)
    assert stats(cache) == ((1, 1, 1, 1) if eligible else (0, 0, 0, 0))


def test_preview_rebased_and_revalidated_for_current_owner(cache):
    state = large_fight()
    state["hand"] = []
    state["player"].update(potions=[], potion_slots=[-1] * 3)
    state["player"]["deck"][0]["damage_by_target"] = [dict(target_index=20, damage=7)]
    first = view(state, cache=cache)
    before = compare(first, cache)
    state["enemies"][0]["powers"] = []
    second = view(state, cache=cache)
    assert pool(first) is pool(second)
    after = compare(second, cache)
    assert stats(cache) == (1, 1, 1, 1)
    assert max(before.nodes["target"]) > max(after.nodes["target"]) >= 0
    target = next(r.target for r in pool(second).walk() if r.role == "preview")
    board = list(second.board)
    board[target] = board[0]
    with pytest.raises(ValueError, match="target"):
        Staged.accelerated(replace(second, board=tuple(board)), cache)


def test_schema_checks_and_disabled_control(cache):
    root = pool(view(large_fight()))
    native = cache.native
    expected = native.pack((root,), (), SPECS, cache.payloads)
    assert stats(cache) == (0, 1, 0, 0)
    # A new layout tuple must pass normal cold validation, even for a pinned root.
    changed = list(SPECS)
    changed[root.live.layout_id] = (0, -1, False)
    with pytest.raises(ValueError, match="ordinal"):
        native.pack((root,), (), tuple(changed), cache.payloads)
    native.deck_cache_enabled(False)
    try:
        assert native.pack((root,), (), SPECS, cache.payloads) == expected
    finally:
        native.deck_cache_enabled(True)
    assert stats(cache) == (0, 1, 0, 0)
    assert native.pack((root,), (), SPECS, cache.payloads) == expected
    assert stats(cache) == (1, 1, 0, 0)


def test_worker_switch_restores_unprobed_stager(cache, monkeypatch, tmp_path):
    from .. import perf16_benchmark as benchmark

    incoming = iter((0, i, None, None, 2, 1024) for i in range(4))
    conn = SimpleNamespace(recv=lambda: next(incoming), send=lambda value: None)
    original = Staged.accelerated

    def collect(pipe, *args):
        source = benchmark.oc.FastRows(json.dumps)
        assert isinstance(source, benchmark.RouteRows)
        d = view(large_fight(), cache=source)
        for g in range(4):
            pipe.recv()
            assert (Staged.accelerated == original) == (g != 0)
            for _ in range(2):
                Staged.accelerated(d, source)
            pipe.send(())

    monkeypatch.setattr(benchmark.oc, "worker", collect)
    benchmark.worker(conn, None, tmp_path, 0, None, None)
    rows = json.loads((tmp_path / "deck-0.json").read_bytes())
    assert rows[0]["scores"] == 2
    assert [r["counts"] for r in rows] == [[1, 1, 1, 1], [0] * 4, [0] * 4, [1, 1, 1, 1]]
