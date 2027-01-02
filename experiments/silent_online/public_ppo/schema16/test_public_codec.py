"""Adversarial tests for the optional, explicitly pinned public encoder."""

from copy import deepcopy
from dataclasses import replace
import gc
import hashlib
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from . import additions, bridge, encounters, events, forest, history, offline, public_codec
from .observation import ACTION_FIELDS, CONTEXT_FIELDS, Decision, Frame, Lane
from .reward_capture import Reader
from .sparse import Sparse
from .test_bridge import Script
from .test_lane import frame
from .test_model import records


@pytest.fixture
def codec():
    module = public_codec.load()
    if module is None:
        pytest.skip("Set both S16_PUBLIC_CODEC pins for the accelerated-path tests")
    return module


def _seal(codec, d, cache=None):
    return public_codec.Boundary.seal(
        codec, d, "history", offline.contract(), offline.TRACE_VERSION, cache=cache
    )


def _current(codec, s, d):
    return s.matches(codec, d, "history", offline.contract(), offline.TRACE_VERSION)


def test_codec_pin_and_unavailable_fallback(monkeypatch, tmp_path):
    with monkeypatch.context() as m:
        m.delenv("S16_PUBLIC_CODEC", raising=False)
        m.delenv("S16_PUBLIC_CODEC_SHA256", raising=False)
        assert public_codec.load() is None
        m.setenv("S16_PUBLIC_CODEC", str(tmp_path / public_codec.filename()))
        with pytest.raises(ValueError, match="Incomplete"):
            public_codec.load()
        (tmp_path / public_codec.filename()).write_bytes(b"fixture")
        m.setenv("S16_PUBLIC_CODEC_SHA256", "0" * 64)
        with pytest.raises(ValueError, match="Unpinned"):
            public_codec.load()


def test_original_canonical_bytes_and_detached_equal_values(codec, monkeypatch):
    stamp = offline.contract()
    cache = codec.make_cache()
    objects = records()
    with monkeypatch.context() as m:
        raw = []

        def capture(data):
            raw.append(data)
            return hashlib.sha256(data)

        m.setattr(offline, "hashlib", SimpleNamespace(sha256=capture))
        for d in objects:
            expected = offline.fingerprint(d, history="history")
            s = _seal(codec, d, cache)
            assert s.digest == expected and _current(codec, s, d) is True
            board, menu, _ = codec.records(d.base.board, d.base.menu, cache)
            a, b, c = public_codec._fields(codec, d, "history", stamp, offline.TRACE_VERSION)
            assert b"".join((a, board, b, menu, c)) == raw.pop()
            assert _current(codec, s, replace(d)) is False
            assert _current(codec, s, replace(d, base=replace(d.base))) is False
            assert s.matches(codec, d, "different", stamp, offline.TRACE_VERSION) is False
    assert codec.cache_info(cache)[0] > 0


def test_cache_rereads_all_owners_and_descends_children(codec):
    cache = codec.make_cache()
    d = deepcopy(records()[0])
    root = d.base.board[0]
    child = d.base.menu[-1]
    object.__setattr__(root, "children", (child,))
    for obj, attr, new in (
        (child, "role", "different"),
        (child, "tags", (42,)),
        (root.live, "layout_id", 393),
        (root.live, "pairs", ((0, -0.0),)),
        (root.live, "mask", 379),
        (child, "relation", 'nested"\\'),
        (child, "target", 92),
        (child, "children", (replace(child, children=()),)),
    ):
        old = getattr(obj, attr)
        before = _seal(codec, d, cache)
        assert _current(codec, before, d) is True
        object.__setattr__(obj, attr, new)
        assert _current(codec, before, d) is not True
        after = _seal(codec, d, cache)
        assert after.digest != before.digest
        assert after.digest == offline.fingerprint(d, history="history")
        object.__setattr__(obj, attr, old)
        assert _current(codec, before, d) is True

    prior_row = next(r for r in deepcopy(records()[2]).base.board if r.prior)
    object.__setattr__(root, "prior", prior_row.prior)
    before = _seal(codec, d, cache)
    for attr, new in (("level", 13), ("identity", "CARD.ATTACK")):
        old = getattr(root.prior, attr)
        object.__setattr__(root.prior, attr, new)
        assert _current(codec, before, d) is not True
        assert _seal(codec, d, cache).digest == offline.fingerprint(d, history="history")
        object.__setattr__(root.prior, attr, old)

    object.__setattr__(child, "tags", ([],))
    assert _seal(codec, d, cache) is None
    object.__setattr__(child, "tags", ())
    for unsafe in ("control\n", "a\x7f", "Ω"):
        object.__setattr__(child, "role", unsafe)
        assert _seal(codec, d, cache) is None


def test_current_proof_checks_dict_replacement_and_descriptor_changes(codec, monkeypatch):
    d = deepcopy(records()[0])
    root = d.base.board[0]
    child = d.base.menu[0]
    object.__setattr__(root, "children", (child,))
    cache = codec.make_cache()
    before = _seal(codec, d, cache)
    assert _current(codec, before, d) is True
    for row, field, changed in (
        (root, "children", ()),
        (child, "role", "changed"),
        (child.live, "pairs", ((3, -0.0),)),
    ):
        original = vars(row)
        object.__setattr__(row, "__dict__", dict(original, **{field: changed}))
        assert _current(codec, before, d) is not True
        object.__setattr__(row, "__dict__", original)
        assert _current(codec, before, d) is True
        old = original[field]
        original.update({field: changed})
        assert _current(codec, before, d) is not True
        original[field] = old
        assert _current(codec, before, d) is True
    with monkeypatch.context() as m:
        m.setattr(type(root), "role", property(lambda _: "changed"), raising=False)
        assert _current(codec, before, d) is not True
        assert _seal(codec, d, cache).digest == offline.fingerprint(d, history="history")
    assert _current(codec, before, d) is True


def test_repeated_row_version_hints_are_never_authority(codec):
    cache = codec.make_cache()
    d = deepcopy(records()[2])
    root = next(r for r in d.base.board if r.prior)
    child = d.base.menu[0]
    object.__setattr__(root, "children", (child,))
    for row, name, changed in (
        (root, "role", "different"),
        (child.live, "pairs", ((0, -0.0),)),
        (root.prior, "level", 27),
        (root.prior, "identity", "CARD.ATTACK"),
        (root, "children", (child, child)),
    ):
        original = vars(row)
        first = _seal(codec, d, cache)
        assert _seal(codec, d, cache).digest == first.digest
        object.__setattr__(row, "__dict__", dict(original, **{name: changed}))
        assert _current(codec, first, d) is not True
        current = _seal(codec, d, cache)
        assert first.digest != current.digest == offline.fingerprint(d, history="history")
        object.__setattr__(row, "__dict__", original)
        assert _seal(codec, d, cache).digest == first.digest
        assert _current(codec, first, d) is True


def test_timeline_head_reuse_preserves_scalar_types_and_checks_entire_tail(codec):
    cache = codec.make_cache()
    d = deepcopy(records()[0])
    live = d.base.board[0].live
    anchor, tail = (2, 0.125), (3, 0.5)
    previous = None
    for head in (0.0, -0.0, 0, False, True, 1, 1.0, 1e-12):
        object.__setattr__(live, "pairs", ((1, head), anchor, tail))
        if previous is not None:
            assert _current(codec, previous, d) is not True
        current = _seal(codec, d, cache)
        assert _current(codec, current, d) is True
        assert current.digest == offline.fingerprint(d, history="history")
        previous = current
    original = live.pairs
    for pairs in (
        (original[0], anchor, (3, -0.5)),
        (original[0], anchor),
        ((42, 1e-12), anchor, tail),
    ):
        object.__setattr__(live, "pairs", pairs)
        assert _current(codec, previous, d) is not True
        current = _seal(codec, d, cache)
        assert previous.digest != current.digest == offline.fingerprint(d, history="history")
    for bad in ((1, []), (1, "control\n"), (1, float("nan"))):
        object.__setattr__(live, "pairs", (bad, anchor, tail))
        assert _current(codec, previous, d) is not True
        assert _seal(codec, d, cache) is None
    object.__setattr__(live, "pairs", original)
    assert _current(codec, previous, d) is True
    assert _seal(codec, d, cache).digest == previous.digest


def test_json_float_spelling(codec):
    d = deepcopy(records()[0])
    for x in (-0.0, 0.0, -1.0, 9.0, 1e9, -1e9, 1e9 + 1, 1e10, 1e-10, 3.5):
        object.__setattr__(d.base.board[0].live, "pairs", ((2, x),))
        assert _seal(codec, d).digest == offline.fingerprint(d, history="history")


def test_json_float_bits_and_collisions(codec):
    rng = np.random.default_rng(5916)
    bits = rng.integers(0, 2**64, 4096, dtype=np.uint64)
    values = bits.view(np.float64)
    x = values[np.isfinite(values)].tolist() + [5e-324, -5e-324, -0.0, 0.0]
    d = deepcopy(records()[0])
    for data in (x, x[::-1], x[:16] * 60):
        object.__setattr__(d.base.board[0].live, "pairs", tuple(enumerate(data)))
        assert _seal(codec, d).digest == offline.fingerprint(d, history="history")


@pytest.mark.skipif(sys.version_info[:2] != (3, 11), reason="Requires CPython version tags")
def test_recurring_branch_rechecks_every_mutable_owner(codec, monkeypatch):
    cache = codec.make_cache()
    leaf = next(r for r in deepcopy(records()[2]).base.board if r.prior)
    root = replace(leaf, children=tuple(deepcopy(leaf) for _ in range(10)))
    last = root.children[-1]
    board = (root,)

    def seal():
        return public_codec._records(codec, board, (), cache)

    original = seal()
    assert seal()[:2] == original[:2]
    assert codec.branch_info(cache)[0] == 1
    for obj, key, value in (
        (last, "role", "different"),
        (last.live, "pairs", ((3, -0.0),)),
        (last.prior, "level", 97),
        (last, "children", (deepcopy(leaf),)),
        (root, "children", root.children[:-1]),
    ):
        data = vars(obj)
        object.__setattr__(obj, "__dict__", dict(data, **{key: value}))
        assert public_codec._matches(codec, board, (), original[2]) is not True
        fresh = seal()
        assert fresh[:2] == codec.records(board, ())[:2] != original[:2]
        object.__setattr__(obj, "__dict__", data)
        assert public_codec._matches(codec, board, (), original[2]) is True
        assert seal()[:2] == original[:2]
    with monkeypatch.context() as m:
        m.setattr(type(root), "role", property(lambda _: "changed"), raising=False)
        assert public_codec._matches(codec, board, (), original[2]) is not True
        assert seal()[:2] == codec.records(board, ())[:2] != original[:2]
    assert seal()[:2] == original[:2]
    owners = [weakref.ref(item) for item in (root, last, last.live, last.prior)]
    del root, last, original, fresh, data, obj, value, board
    gc.collect()
    assert all(ref() is None for ref in owners)


def test_cache_bounded_and_never_owns_a_record(codec):
    cache = codec.make_cache()
    row = deepcopy(records()[0].base.board[0])
    hit, miss, count, limit = codec.cache_info(cache)
    assert (hit, miss, count, limit) == (0, 0, 0, 2048)
    for i in range(3 * limit):
        test = replace(row, live=replace(row.live, pairs=((0, i),)))
        codec.records((test,), (), cache)
    assert codec.cache_info(cache)[1] >= 3 * limit
    assert 0 < codec.cache_info(cache)[2] <= limit
    owner = weakref.ref(test)
    del test
    gc.collect()
    assert owner() is None
    with pytest.raises(ValueError):
        codec.cache_info(object())


def test_typed_dynamic_values_reorder_and_invalid_keys(codec):
    d = deepcopy(records()[0])
    k = next(iter(d.context))
    action = d.actions[0]
    action[ACTION_FIELDS[0]] = 0
    args = d.base.bindings[0].args
    args["nested"] = {"x": [True, -0.0, '"\\']}
    for row, key, initial, changed in (
        (d.context, k, 0, False),
        (d.context, k, 0.0, -0.0),
        (d.context, k, 0, 0.0),
        (action, ACTION_FIELDS[0], 1, True),
        (args["nested"]["x"], 0, True, 1),
        (args["nested"]["x"], 1, -0.0, 0.0),
    ):
        row[key] = initial
        s = _seal(codec, d)
        assert _current(codec, s, d) is True
        assert s.digest == offline.fingerprint(d, history="history")
        row[key] = changed
        assert _current(codec, s, d) is not True
        assert _seal(codec, d).digest != s.digest
    s = _seal(codec, d)
    d.context[k] = d.context.pop(k)
    assert _current(codec, s, d) is True
    args["nested"]["x"].append(100)
    assert _current(codec, s, d) is not True
    for bad in (float("inf"), float("nan"), 1e99, 2**500, "7", []):
        d.context[k] = bad
        with pytest.raises(ValueError, match="nonfinite"):
            _current(codec, s, d)
    d.context[k] = 2**80
    assert _seal(codec, d).digest == offline.fingerprint(d, history="history")
    d.context["unknown"] = 1
    with pytest.raises(ValueError):
        _seal(codec, d)


@pytest.mark.parametrize("attack", ("replace_frame", "old_projection", "prior_binding", "history", "public"))
def test_audited_lane_rejects_stale_or_mutated_ownership(attack, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    script = Script()
    lane = bridge.make_lane(script, fresh=True, audit=True)
    try:
        lane.reset("private-fixture")
        saved = lane.public_proof()
        old_frame, old_decision = lane.frame, lane.public_decision
        lane.reset("private-fixture")
        assert saved == lane.public_proof()
        command = lane.frame.actions[0]
        if attack == "replace_frame":
            lane.frame = replace(lane.frame)
        elif attack == "old_projection":
            lane.student.lane.last = lane.student.lane.last[0], old_decision
        elif attack == "prior_binding":
            command = old_frame.actions[0]
        elif attack == "history":
            lane.student.lane.history.events.seen.add("BYRDONIS_NEST")
        elif attack == "public":
            lane.public_decision.actions[0]["path.forced_elite"] = 123
        with pytest.raises(ValueError):
            lane.step(command)
        assert not script.sent
    finally:
        lane.close()


def test_history_digest_uses_only_exact_public_values():
    from .shop import Pending, Stock

    lane = Lane.new_game()
    lane.observe(Frame(frame()))
    h = lane.history
    original = h.snapshot()
    restored = history.History.restore(original)

    def verify():
        result = h.digest()
        assert h.digest() == result == h.snapshot()["sha256"]
        assert restored.snapshot() == original
        return result

    current = verify()
    assert h._memo[0] is h.map.topology
    h.events.exchangeable = set()
    h.merchant = Pending("relic", (Stock("relic", 19),), 19, True, None, "RELIC.SOZU")
    h.drops.seen = {"1/2": [1, 2, "Monster", 0]}
    h.map.memory = replace(h.map.memory)
    h.legacy.memory = replace(h.legacy.memory)
    current = verify()
    for change in (
        lambda: h.events.seen.add("BYRDONIS_NEST"),
        lambda: h.events.exchangeable.add("BYRDONIS_NEST"),
        lambda: h.pools.hallway.append(None),
        lambda: object.__setattr__(h.map.memory, "fire", True),
        lambda: object.__setattr__(h.legacy.memory, "shop", True),
        lambda: object.__setattr__(h.merchant.stock[0], "price", 20),
        lambda: h.drops.seen["1/2"].__setitem__(3, 1),
        lambda: h.drops.latest.update(signed=-0.0),
        lambda: h.drops.latest.update(signed=0.0),
        lambda: h.drops.latest.update(signed=0),
        lambda: h.drops.latest.update(signed=False),
        lambda: h.drops.latest.update(signed="fallback\n"),
    ):
        change()
        new = verify()
        assert new != current
        current = new

    h.map.topology = ([1, "Monster"],)
    before = verify()
    assert h._memo is None
    h.map.topology[0][1] = "Shop"
    assert verify() != before
    h.map.topology = ((True, "Shop"),)
    assert verify() and h._memo is None
    h.map.topology = ((1, "Shop"),)
    assert verify() and h._memo[0] is h.map.topology
    topology = h.map.topology
    h.drops.latest.update(topology=[], a='a "topology":[]', signed=-0.0)
    old = verify()
    h.drops.latest.pop("topology")
    assert verify() != old and h._memo[0] is topology
    h.map.topology = ((1, 'Shop " Ω \n'),)
    assert verify() != old
    h.drops.latest["unsafe"] = float("nan")
    with pytest.raises(ValueError):
        h.digest()


def test_context_cache_change_and_result_isolation():
    state = frame()
    lane = Lane.new_game()
    decision = lane.observe(Frame(state))
    h, p = lane.history, state["player"]
    first = h.pools.describe()
    copy = h.pools.describe()
    copy.clear()
    assert h.pools.describe() == first
    h.pools.hallway.append("NIBBITS_WEAK")
    assert h.pools.describe() != first
    initial = h.events.describe(h.pools.act, p, 1, ())
    initial_copy = h.events.describe(h.pools.act, p, 1, ())
    initial_copy.clear()
    assert h.events.describe(h.pools.act, p, 1, ()) == initial
    p["gold"] += 300
    more = h.events.describe(h.pools.act, p, 1, ())
    assert more != initial
    h.events.seen.add("BYRDONIS_NEST")
    assert h.events.describe(h.pools.act, p, 1, ()) != more
    for changes in (dict(), dict(hp=1), dict(relics=[{"id": "RELIC.MINIATURE_TENT"}])):
        p.update(changes)
        shared, actions = h.map.describe(state, initial, 2)
        assert actions and h.map.describe(state, initial, 2, include_actions=False) == (shared, {})
        assert decision.context
    for i in range(150):
        h.events.seen.add("fixture" + str(i))
        h.events.describe(h.pools.act, p, 1, ())
        h.pools.hallway.append(None)
        h.pools.describe()
    for cache in (encounters._context, events._context):
        assert cache.cache_info().currsize <= cache.cache_info().maxsize == 128


def test_card_cache_uses_content_not_row_or_sparse_identity(codec):
    d = deepcopy(records()[2].base)
    row = next(r for r in d.board if r.identity and r.identity.startswith("CARD."))
    object.__setattr__(row, "children", ())
    original = additions._read_card(row, codec)
    assert original == additions.Card.read(row)
    object.__setattr__(original, "key", "changed")
    assert additions._read_card(row, codec) == additions.Card.read(row)
    object.__setattr__(row.prior, "level", 7)
    assert additions._read_card(row, codec) == additions.Card.read(row)
    for n in range(additions._CARD_LIMIT + 10):
        object.__setattr__(row.prior, "level", n)
        assert additions._read_card(row, codec).level == n
    assert len(additions._cards) <= additions._CARD_LIMIT
    object.__setattr__(row.live, "pairs", ())
    assert additions._read_card(row, codec) == additions.Card.read(row)
    affliction = replace(
        row, relation="affliction", prior=replace(row.prior, identity="AFFLICTION.TEST")
    )
    object.__setattr__(row, "children", (affliction,))
    assert additions._read_card(row, codec).affliction == "AFFLICTION.TEST"
    object.__setattr__(affliction.prior, "identity", "AFFLICTION.CHANGED")
    assert additions._read_card(row, codec).affliction == "AFFLICTION.CHANGED"


@pytest.mark.parametrize("protocol", (4, 5))
def test_public_pickle_and_sparse_precision(protocol, monkeypatch):
    d = records()[0]
    values = (True, False, 0, 0.0, -0.0, 1, -3, 0.3333333334, 2**80, 3.4028234663852886e38)
    context = {k: values[i % len(values)] for i, k in enumerate(reversed(CONTEXT_FIELDS))}
    actions = ({k: values[i % len(values)] for i, k in enumerate(ACTION_FIELDS)}, {})
    public = replace(d, actions=actions, context=context)
    expected = Sparse.encode(public)
    original = offline.fingerprint(public)
    for candidate in (public, pickle.loads(pickle.dumps(public, protocol=protocol))):
        assert list(candidate.context) == list(context)
        assert offline.fingerprint(candidate) == original
        actual = forest._sparse(candidate)
        for key in ("offsets", "index", "values"):
            x, y = getattr(expected, key), getattr(actual, key)
            assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
    data = pickle.dumps((public, public, records()[1]), protocol=protocol)
    monkeypatch.delenv("S16_PUBLIC_CODEC", raising=False)
    monkeypatch.delenv("S16_PUBLIC_CODEC_SHA256", raising=False)
    first, second, fight = pickle.loads(data)
    assert first is second and forest._sparse(fight) is None
    assert offline.fingerprint(first) == original
    with pytest.raises(ValueError):
        forest._sparse(Decision(fight.base, {}, ({},)))


def test_forest_zero_bitmap_is_bit_exact_and_bounded():
    index = np.arange(577, dtype=np.uint16)
    values = np.zeros(len(index), dtype=np.float32)
    values[::17] = -0.0
    values[12::49] = 0.07123
    lengths = np.array([len(values)], np.int32)
    cols = forest.Columns(lengths, index, values)
    restore, (sizes, keys, bits, data) = cols.__reduce_ex__(5)
    assert restore is forest._restore_values
    packed = pickle.dumps(cols, protocol=5)
    assert len(packed) < values.nbytes + index.nbytes
    copy = pickle.loads(packed)
    assert copy.values.tobytes() == values.tobytes() and np.array_equal(copy.index, index)
    assert not np.shares_memory(copy.values, values)
    for bitmap, payload in (
        (bits[:-1], data), (bits + b"\x00", data), (bits[:-1] + b"\x80", data),
        (bits, data[:-1]), (bits, np.zeros_like(data)), (bits, data.astype(np.float64)),
    ):
        with pytest.raises(ValueError, match="bitmap"):
            restore(sizes, keys, bitmap, payload)


def test_retained_reward_file_retries_validation_and_rejects_path_change(tmp_path):
    path = tmp_path / "host-records"
    good = b'{"version":1,"act":1,"floor":2,"room":"Monster","potions":1}\n'
    path.write_bytes(good)
    with path.open("rb", buffering=0) as stream:
        r = Reader(path, stream=stream)
        assert len(r.drain()) == 1 and not r.drain()
        with path.open("ab") as out:
            out.write(good + b"{}")
        for _ in range(2):
            with pytest.raises(ValueError, match="Incomplete"):
                r.drain()
        with path.open("ab") as out:
            out.write(b"\n")
        for _ in range(2):
            with pytest.raises(ValueError):
                r.drain()
            assert r.offset == len(good)
        path.write_bytes(b"")
        with pytest.raises(ValueError, match="Truncated"):
            r.drain()
        r.path = tmp_path / "another"
        with pytest.raises(ValueError, match="Changed"):
            r.drain()
