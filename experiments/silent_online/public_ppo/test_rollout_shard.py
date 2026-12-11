import numpy as np
import pytest

from rollout_shard import CompressedBoard, document_views, read_boards, save_shard


@pytest.mark.parametrize("compressed", [False, True])
def test_read_boards_keeps_crc_and_releases_file_after_last_row(tmp_path, compressed):
    path = tmp_path / "test.npz"
    docs = [b"a" * 2048, b"z" * 31]
    if compressed:
        np.savez_compressed(path, x=np.frombuffer(b"".join(docs), np.uint8), xo=[0, 2048, 2079])
    else:
        save_shard(path, [(x, [b"end"]) for x in docs])
    with path.open("rb") as source, np.load(source) as archive:
        offsets = archive["xo"]
        data = read_boards(source, archive)
        assert isinstance(data, np.memmap) == (not compressed)
        rows = document_views(data, offsets)
    del data
    assert list(map(bytes, rows)) == docs
    del rows
    path.unlink()  # Windows forbids unlinking a file with a live mapping.


def test_mapped_boards_reject_payload_corruption(tmp_path):
    from zipfile import BadZipFile

    path = tmp_path / "broken.npz"
    save_shard(path, [(b"sentinel" * 2048, [b"end"])])
    path.write_bytes(path.read_bytes().replace(b"sentinel", b"modified", 1))
    with path.open("rb") as source, np.load(source) as archive, pytest.raises(BadZipFile):
        read_boards(source, archive)


@pytest.mark.parametrize("compact", [False, True])
def test_streamed_shard_preserves_bytes_and_offsets(tmp_path, compact):
    states = [b"\x00macro", b"\x01" + bytes(range(256)) * 4100, b"\x01last"]
    actions = [[b"A", b"B"], [b"C" * (2**20)], [b"D", b""]]
    rows = [(CompressedBoard.pack(x) if compact and x[0] else x, a) for x, a in zip(states, actions)]
    path = tmp_path / "actor.npz"
    prior = np.arange(5, dtype=np.float32)
    save_shard(path, rows, schema=13, offsets=np.array([0, 2, 3, 5]), p=prior)
    with np.load(path, allow_pickle=False) as archive:
        assert int(archive["schema"]) == 13
        np.testing.assert_array_equal(archive["offsets"], [0, 2, 3, 5])
        np.testing.assert_array_equal(archive["p"], prior)
        views = []
        for key, docs in (("x", states), ("a", sum(actions, []))):
            data, offsets = archive[key], archive[key + "o"]
            assert data.dtype == np.uint8 and offsets.dtype == np.int64
            assert data.tobytes() == b"".join(docs)
            np.testing.assert_array_equal(offsets, np.cumsum([0, *map(len, docs)]))
            views.extend(document_views(data, offsets))
    assert all(view.readonly for view in views)
    assert list(map(bytes, views)) == states + sum(actions, [])


@pytest.mark.parametrize("offsets", [[], [1, 3], [0, 2], [0, 3, 1, 3], [0, 4], [0., 3.]])
def test_invalid_document_offsets(offsets):
    with pytest.raises(ValueError, match="offsets"):
        document_views(np.zeros(3, dtype=np.uint8), np.array(offsets))


def test_bad_compressed_length_is_not_published(tmp_path):
    packed = CompressedBoard.pack(b"sample")
    with pytest.raises(ValueError, match="length"):
        save_shard(tmp_path / "temp.npz", [(CompressedBoard(5, packed.data), [b"X"])])
