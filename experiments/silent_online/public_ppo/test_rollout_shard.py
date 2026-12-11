import numpy as np
import pytest

from rollout_shard import CompressedBoard, document_views, save_shard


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
