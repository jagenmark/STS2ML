"""Compare the overlap worker's private payload with per-observation NumPy assignment."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import numpy as np
import pytest
from schema14_rows import Decision, Observation

from .. import overlap_collect as oc


@pytest.fixture
def worker_lane(monkeypatch):
    # Exercise worker replies without opening a game, model or shared memory.
    monkeypatch.delenv("S15_PROFILE_GROUPS", raising=False)
    monkeypatch.setattr(oc.gc, "set_threshold", lambda *args: None)
    lane = Mock(buffer=None, teacher=None)
    report = Mock(metrics={})
    monkeypatch.setattr(oc, "make_group", lambda *a, **kw: ({0: lane}, report, None))
    monkeypatch.setattr(oc, "behavior_for", lambda *a: nullcontext(SimpleNamespace(actor=None)))
    monkeypatch.setattr(oc, "Scorer", lambda *a: None)
    monkeypatch.setattr(oc, "summarize", lambda *a: {})
    return lane


@pytest.fixture
def pack(monkeypatch, worker_lane):
    lane = worker_lane

    def run(obs, cut=False):
        rows = [Decision(o, 0, 0, 0.0, 0.0) for o in obs]
        lane.cut = 0 if cut else None
        if cut:
            rows.pop()
            rows[-1] = Decision(rows[-1].observation, 0, 0, 0.0, 0.0, cut_successor=obs[-1])
        lane.position = len(rows)
        monkeypatch.setattr(oc, "pipeline", lambda *a: [(0, rows, None)])
        conn = Mock()
        conn.recv.side_effect = [(0, 0, None, [], len(rows), None), None]
        oc.worker(conn, Mock(is_set=lambda: False), None, 0, True, None)
        result = conn.send.call_args.args[0][0][0]
        assert result["cut"] == lane.cut
        return result["private"]

    return run


def observations(pairs):
    return [Observation(0, 0, i, {}, {}, ids, slots) for i, (ids, slots) in enumerate(pairs)]


def test_private_pack_releases_inputs_between_jobs(monkeypatch, worker_lane):
    refs = []

    def pipeline(*args):
        worker_lane.position = 2
        worker_lane.cut = 0
        pair = (1, 2), (3,)
        if refs:
            # Arrays also let us track the last pair of local variables by weak reference.
            pair = np.array(pair[0]), np.array(pair[1])
            refs.extend(weakref.ref(values) for values in pair)
        obs = observations([pair] * 3)
        refs.extend(weakref.ref(o) for o in obs)
        yield 0, [
            Decision(obs[0], 0, 0, 0.0, 0.0),
            Decision(obs[1], 0, 0, 0.0, 0.0, cut_successor=obs[2]),
        ], None

    def requests():
        for generation in range(2):
            yield (0, generation, None, [], 2, None)
            yield set()
            # The worker is still alive and waiting for the next collection job.
            assert len(refs) == (3, 8)[generation]
            assert all(ref() is None for ref in refs)
        yield None

    monkeypatch.setattr(oc, "pipeline", pipeline)
    conn = Mock()
    conn.recv.side_effect = requests()
    oc.worker(conn, Mock(is_set=lambda: False), None, 0, True, None)


def reference(obs):
    width = max(len(o.future_ids) for o in obs)
    out = np.zeros((2, len(obs), width), np.int16)
    for j, o in enumerate(obs):
        out[0, j, : len(o.future_ids)] = o.future_ids
        out[1, j, : len(o.future_slots)] = o.future_slots
    return out


def test_private_pack(pack):
    ids, slots = (-32768, 0, 32767), (3, 5)
    pair = ids, slots
    equal = tuple(list(ids)), tuple(list(slots))
    ragged = [pair, pair, equal, (ids, ()), ((7,), slots), ((), slots), pair]
    for pairs, cut in (
        ([((), ())] * 3, False),
        (ragged, False),
        ([((i,), (i,)) for i in range(4096)], False),
        ([pair] * 4096 + [((1, 2, 3, 4), (7,))], True),
        (ragged + [pair], True),
    ):
        obs = observations(pairs)
        expected = reference(obs)
        actual = pack(obs, cut)
        assert actual.flags.c_contiguous and actual.dtype == expected.dtype
        assert actual.shape == expected.shape and actual.tobytes() == expected.tobytes()


def test_private_pack_broadcast_has_disjoint_memory_bounds(pack, monkeypatch):
    overlaps = []

    class CheckedArray(np.ndarray):
        def __setitem__(self, key, value):
            if isinstance(value, np.ndarray):
                target = self[key]
                if target.size > value.size:
                    # Interleaved plane bounds can trigger a full temporary even when
                    # the actual elements are disjoint. Check bounds only.
                    overlaps.append(np.may_share_memory(target, value, max_work=0))
            super().__setitem__(key, value)

    def zeros(shape, dtype):
        return np.zeros(shape, dtype).view(CheckedArray)

    monkeypatch.setattr(oc, "np", SimpleNamespace(zeros=zeros, int16=np.int16))
    pair = tuple(range(64)), tuple(range(32))
    pack(observations([pair] * 128))
    assert overlaps, "Expected a multi-row broadcast"
    assert not any(overlaps), "Overlapping bounds can force NumPy to copy the entire run"


def test_private_pack_mixed_episode_boundaries(pack):
    wide = tuple(range(1, 9))
    a, b = (11, 12), (21,)
    x, y = (4,), (5, 6)
    # Break active runs by changing only one tuple, then switch on every row.
    episodes = [(5, wide, wide), (3, a, x), (2, b, x), (2, b, y)]
    episodes += [(1, a, y), (1, a, x), (1, b, x), (1, b, y)] * 8
    episodes += [(4, wide, wide), (3, (), ()), (2, a, x)]
    obs = [
        Observation(0, trajectory, step, {}, {}, ids, slots)
        for trajectory, (length, ids, slots) in enumerate(episodes)
        for step in range(length)
    ]
    actual = pack(obs)
    expected = reference(obs)
    assert actual.flags.c_contiguous and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def test_private_pack_never_compares_values(pack):
    class Token(int):
        def __eq__(self, other):
            raise AssertionError("Only tuple identity can establish a shared run")

    a, b = (Token(3),), (Token(3),)
    obs = observations([(a, a), (a, b), (b, b)])
    assert pack(obs).tobytes() == reference(obs).tobytes()


def test_private_pack_checks_ids_before_missing_slots(pack):
    obs = [SimpleNamespace(future_ids=(32768,))]
    with pytest.raises(OverflowError):
        pack(obs)


@pytest.mark.parametrize("field", ["ids", "slots", "ids_before_missing_slots"])
def test_private_pack_reconverts_nonstandard_values_at_cut(pack, field):
    class Token(int):
        calls = 0

        def __int__(self):
            self.calls += 1
            return 7 if self.calls == 1 else 32768

    def rows():
        value = (Token(7),)
        if field == "ids_before_missing_slots":
            # Looking ahead for a shared pair must not preempt the second ID conversion.
            return observations([(value, (1,))]) + [SimpleNamespace(future_ids=value)]
        pair = (value, (1,)) if field == "ids" else ((1,), value)
        return observations([pair, pair])

    with pytest.raises(OverflowError) as error:
        reference(rows())
    with pytest.raises(OverflowError) as actual:
        pack(rows(), cut=True)
    assert str(actual.value) == str(error.value)


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        [((32768,), ())] * 2,
        [((1,), (-32769,))] * 2,
        [((1,), (2, 3))] * 2,
        [((1,), ()), ((1,), ("bad",))],
    ],
)
def test_private_pack_errors(pack, pairs):
    obs = observations(pairs)
    with pytest.raises((ValueError, OverflowError)) as error:
        reference(obs)
    with pytest.raises(type(error.value)) as actual:
        pack(obs)
    assert str(actual.value) == str(error.value)
