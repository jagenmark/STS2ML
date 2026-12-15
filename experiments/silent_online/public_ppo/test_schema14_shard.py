"""Frozen little-endian v1 lane bytes. No simulator or tensor runtime."""
import hashlib

import pytest

from schema14_shard import decode_flat, encode


def frozen_frame(feature_id):
    import numpy as np
    from schema14_rows import Observation, Decision

    ids = np.array([3, feature_id, 9, 3, 5], dtype=np.int64)
    weights = np.array([1., 77., -0., 77., .125, 77., -.5, 77., 2., 77.], dtype=np.float32)[::2]
    packed = dict(history_age=np.array([[0, 0, 2, -1]], dtype=np.int64),
                  refs=np.array([[1, 0], [-1, -1]], dtype=np.int64),
                  _flat_pub=(ids, weights, np.array([2, 1, 1, 1], dtype=np.int32)),
                  _flat_act=(ids[:2], weights[:2], np.array([1, 1], dtype=np.int32), (2, 1)))
    obs = Observation(0, 0, 0, dict(macro=False, mode=0, packed=packed), {}, (), ())
    rows = [Decision(obs, 1, 3, -.75, .125, terminal=True)]
    return rows, dict(lane=0, manifest="test", last_version=3)


@pytest.mark.parametrize("feature_id,dtype,digest", [
    (65535, "uint16", "fc60e235d6a19cfbb69573d703d3e4b68a2db7ff0d49cd32e20c2f174d887ff7"),
    (65536, "int32", "6a9566cfe453d0757c03792a2dcecc5650d681af90399927c777e4cd0741084a"),
    (2147483647, "int32", "3da95946adb65023e328990715fc9e46a49c8f82ae8795f16f984033e7886b88"),
])
def test_direct_frame_matches_previous_writer(feature_id, dtype, digest):
    # Pre-change receipts include negative zero, strided weights, both history
    # groups, multiple bindings and alignment padding after the ID fields.
    wire = encode(*frozen_frame(feature_id))
    # Mode zero leaves the old flag byte intact. All bytes except
    # the protocol magic must match the original frozen frame.
    assert wire[:4] == b"S14D"
    assert hashlib.sha256(b"S14C" + wire[4:]).hexdigest() == digest
    shard, _ = decode_flat(wire, 0, 3, "test")
    assert shard.mode.tolist() == [0]
    assert str(shard.ids.dtype) == str(shard.act_ids.dtype) == dtype
    assert shard.ids[1] == shard.act_ids[1] == feature_id
    wire[-1] ^= 1
    with pytest.raises(ValueError, match="Corrupt lane shard"):
        decode_flat(wire, 0, 3, "test")


@pytest.mark.parametrize("feature_id", [0, -1, 2147483648])
def test_out_of_range_before_narrowing(feature_id):
    with pytest.raises(ValueError, match="Invalid packed feature ID"):
        encode(*frozen_frame(feature_id))
