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
        mapping[mapping.find(b"test-action")] ^= 1
        with shards.shard_source(path, previous) as fp, np.load(fp) as archive, pytest.raises(BadZipFile):
            archive["a"]
    finally:
        owner.close()
    assert mapping.closed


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
