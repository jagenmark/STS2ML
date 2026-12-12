"""Bitwise and lifetime checks for the optional Schema 13 shard transport."""

import os
import struct
from zipfile import BadZipFile

import numpy as np
import pytest

import rollout_shard as shards
import sparse_wire as wire


pytestmark = pytest.mark.skipif(wire.library() is None, reason="Build the AVX-512 sparse board codec")


def board(seed, *, history=3):
    rng = np.random.default_rng(seed)
    header = struct.pack("<BHHHH", seed % 2, 2, history, 1, 5)
    bits = rng.integers(0, 2**32, (6 + history, 289), dtype="<u4")
    if seed % 3 == 0:
        bits[:, 1:] = 0
    elif seed % 3 == 1:
        bits[:, 3:120] = 0
        bits[:, 1:3] = [0x80000000, 0x7fc00001]  # negative zero and a NaN payload
    return header + bits.tobytes()


@pytest.mark.parametrize("history", [0, 3, 25])
def test_opaque_fp32_round_trip(history):
    for seed in range(6):
        raw = board(seed, history=history)
        compact = wire.SparseBoard.pack(raw)
        assert compact.raw_size == len(raw)
        assert compact.unpack() == raw
        assert shards.expand_row((compact, 2))[0] == raw


def test_reject_bad_streams():
    raw = board(2)
    for bad in (b"", raw[:-1], b"\x02" + raw[1:], raw[:5] + b"\0\0" + raw[7:]):
        with pytest.raises(ValueError):
            wire.SparseBoard.pack(bad)
    compact = wire.pack(raw)
    for bad in (b"", compact[:9], compact[:-1], compact + b"\0", compact[:9] + b"\xff" * 4 + compact[13:]):
        with pytest.raises(ValueError):
            wire.SparseBoard(bad).unpack()
    with pytest.raises(ValueError):
        wire.expand([wire.SparseFields(2, bytes(72))], np.empty((1, wire.FIELDS), dtype=np.float32))


@pytest.mark.skipif(os.name != "nt", reason="Named shared memory uses Windows map handles")
def test_overlap_ownership_and_crc(tmp_path):
    owner = shards.ShardPublisher()
    path = tmp_path / "actor.npz"
    try:
        for generation in range(4):
            owner.begin()
            receipt = owner.save(path, [(board(generation), [b"test-action"])], version=generation)
            assert receipt["shared"] and not path.exists()
            assert len(owner.pending) == min(generation + 1, 2)
            if generation:
                with shards.shard_source(path, previous) as fp, np.load(fp) as archive:
                    assert archive["version"] == generation - 1
                    assert wire.SparseBoard(archive["sx"].tobytes()).unpack() == board(generation - 1)
            previous = receipt["shared"]
        mapping = owner.pending[-1]
        index = mapping.find(b"test-action")
        assert index > 0
        mapping[index] ^= 1
        with shards.shard_source(path, previous) as fp, np.load(fp) as archive, pytest.raises(BadZipFile):
            archive["a"]
    finally:
        owner.close()
    assert mapping.closed


@pytest.mark.skipif(os.name != "nt", reason="Named shared memory uses Windows map handles")
def test_direct_sparse_read_owns_bytes_and_checks_full_member(tmp_path):
    path = tmp_path / "actor.npz"
    owner = shards.ShardPublisher()
    actions = [b"", b"large:" + b"\x80" * (320 * 1024), b"", b"tail"]
    arrays = dict(text=np.array(["Å", "漢"]), indices=np.arange(24, dtype=">i4").reshape(4, 6),
                  non_contiguous=np.arange(40)[1::2], empty=np.empty((2, 0), np.float32), version=11)
    try:
        record = owner.save(path, [(board(0), actions[:2]), (board(1), actions[2:])], **arrays)
        assert record["shared"] and not path.exists()
        with shards.shard_source(path, record["shared"]) as fp, np.load(fp) as archive:
            assert len(fp) == record["size"]
            for name, value in arrays.items():
                actual = archive[name]
                assert actual.dtype == np.asarray(value).dtype
                assert actual.shape == np.asarray(value).shape
                assert actual.tobytes() == np.asarray(value).tobytes()
            docs = shards.read_documents(fp, archive, "a", archive["ao"])
            boards = shards.read_documents(fp, archive, "sx", archive["xo"])
            with pytest.raises(ValueError, match="offsets"):
                shards.read_documents(fp, archive, "a", np.array([0, 3, 1, sum(map(len, actions))]))
        mapping = owner.pending[-1]
        index = mapping.find(b"large:")
        assert index > 0
        mapping[index + 160 * 1024] ^= 1
        with shards.shard_source(path, record["shared"]) as fp, np.load(fp) as archive:
            with pytest.raises(BadZipFile):
                shards.read_documents(fp, archive, "a", archive["ao"])
    finally:
        owner.close()
    assert docs == actions and all(type(doc) is bytes for doc in docs + boards)
    assert [wire.SparseBoard(doc).unpack() for doc in boards] == [board(0), board(1)]


@pytest.mark.skipif(os.name != "nt", reason="Named shared memory uses Windows map handles")
def test_shared_overflow_closes_incomplete_mapping_and_rewrites_on_disk(tmp_path, monkeypatch):
    allocated = []
    original = shards.ShardMap

    def small_mapping(*args, **kwargs):
        mapped = original(-1, 200, **kwargs)
        allocated.append(mapped)
        return mapped

    monkeypatch.setattr(shards, "ShardMap", small_mapping)
    owner = shards.ShardPublisher()
    path = tmp_path / "actor.npz"
    try:
        info = owner.save(path, [(board(1), [b"abc", b"d"])], version=5)
        assert not owner.pending and info["shared"] is None
        assert allocated and all(mapped.closed for mapped in allocated)
        assert info["size"] == path.stat().st_size
        with shards.shard_source(path, None) as fp, np.load(fp) as archive:
            assert shards.read_documents(fp, archive, "a", archive["ao"]) == [b"abc", b"d"]
            assert wire.SparseBoard(shards.read_documents(fp, archive, "sx", archive["xo"])[0]).unpack() == board(1)
    finally:
        owner.close()


@pytest.mark.skipif(os.name != "nt", reason="Named shared memory uses Windows map handles")
def test_paced_release_keeps_current_mapping_and_handles_disk_fallback(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ppo_timed import TimedActor

    path = tmp_path / "actor.npz"
    owner = shards.ShardPublisher()
    actor = SimpleNamespace(shard_publisher=owner)
    try:
        first = owner.save(path, [(board(0), [b"abc"])], version=0)
        actor.shard_info = owner.save(path, [(board(1), [b"def"])], version=1)
        old, latest = owner.pending
        assert TimedActor.release_consumed_shards(actor) == first["size"]
        assert old.closed and not latest.closed
        assert TimedActor.release_consumed_shards(actor) == 0
        with shards.shard_source(path, actor.shard_info["shared"]) as fp, np.load(fp) as archive:
            assert archive["version"] == 1

        def unavailable(*args, **kwargs):
            raise OSError("no mapping")

        size = actor.shard_info["size"]
        monkeypatch.setattr(shards, "ShardMap", unavailable)
        actor.shard_info = owner.save(path, [(board(2), [b"ghi"])], version=2)
        assert TimedActor.release_consumed_shards(actor) == size
        assert latest.closed and not owner.pending
        with np.load(path) as archive:
            assert archive["version"] == 2
    finally:
        owner.close()


def test_mapping_failure_publishes_to_disk(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("no mapping")

    monkeypatch.setattr(shards, "ShardMap", unavailable)
    path = tmp_path / "actor.npz"
    owner = shards.ShardPublisher()
    receipt = owner.save(path, [(board(0), [b"abc"])], schema=13)
    assert not owner.pending and receipt["shared"] is None
    assert path.stat().st_size == receipt["size"] < receipt["raw_size"]
    with np.load(path) as archive:
        assert wire.SparseBoard(archive["sx"].tobytes()).unpack() == board(0)


def test_native_gather_bounds_and_lifetimes():
    from sparse_gather import AVAILABLE, SparseBatch

    if not AVAILABLE:
        pytest.skip("Needs the minibatch gather extension")
    raw = board(2)
    state = wire.SparseBoard.pack(raw)
    doc = struct.pack("<hh", -1, 5) + raw[-wire.RECORD:]
    actions = [memoryview(doc), doc]
    prior = np.array([-.125, -1e6], dtype=np.float32)
    batch = SparseBatch([(state, actions, prior)])
    for bad in ([], [-1], [1], [[0]]):
        with pytest.raises(ValueError):
            batch.collate(bad, True)
    for row in ((state, [doc], prior), (state, [doc, doc[:-1]], prior),
                (wire.SparseBoard(state.data[:4]), actions, prior),
                (wire.SparseBoard(state.data[:9] + bytes(8) + state.data[17:]), actions, prior)):
        with pytest.raises(ValueError):
            SparseBatch([row])
    # Neither a modified history nor a truncated value bank may read across
    # the row boundary, even when a valid document follows immediately.
    for data in (state.data[:-4], state.data[:13] + bytes(4) + state.data[17:]):
        with pytest.raises(ValueError):
            SparseBatch([(wire.SparseBoard(data), actions, prior), (state, actions, prior)]).collate([0, 1], False)


def test_native_gather_preserves_document_layout():
    from sparse_gather import AVAILABLE, SparseBatch
    import schema13_features as features

    if not AVAILABLE:
        pytest.skip("Needs the minibatch gather extension")
    records = np.zeros(6, features.DTYPE)
    records["ids"][:, 0] = features.ROLE_IDS["deck"]
    records["fields"][:, 0] = -0.
    raw = struct.pack("<BHHHH", 1, 2, 0, 1, 5) + records.tobytes()
    doc = struct.pack("<hh", -1, 5) + raw[-wire.RECORD:]
    row = raw, [doc, doc + raw[-wire.RECORD:]], np.array([-.125, -1e6], np.float32)
    batch = SparseBatch([(wire.SparseBoard.pack(raw), *row[1:])])
    ix = np.array([0, 0])
    prepared = batch.collate(ix, True)
    ix[:] = -1
    del batch
    for expected, item in zip(features.collate([row, row]), prepared, strict=True):
        actual = item if isinstance(item, np.ndarray) else item.fill(np.empty(item.shape, item.dtype))
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
