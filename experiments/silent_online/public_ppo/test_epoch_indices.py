import numpy as np
import pytest
import torch

from ppo_learner import epoch_indices, fight_slices


@pytest.mark.parametrize("backfill,fights", [(0, 0), (1, 0), (0, 1), (0, 32), (31, 1), (16, 33), (17, 7)])
def test_epoch_indices_match_per_minibatch_gathers(backfill, fights):
    order = np.random.default_rng(625).permutation(48)
    live = order.reshape(6, 8)
    uploads = []

    def upload(array):
        uploads.append(array.size)
        return torch.as_tensor(array)

    batches, device = epoch_indices(live, backfill + fights, upload)
    assert uploads == [48 + backfill + fights]
    parts = np.array_split(np.arange(48, 48 + backfill + fights), len(live))
    for batch, on_device, expected, extra in zip(batches, device, live, parts, strict=True):
        ix = np.concatenate((expected, extra))
        np.testing.assert_array_equal(batch, ix)
        np.testing.assert_array_equal(on_device.numpy(), ix)
        positions = np.flatnonzero(ix >= 48 + backfill)
        spans = fight_slices(batch, len(expected), 48 + backfill)
        if not len(positions):
            assert spans is None
            continue
        where, labels = spans
        np.testing.assert_array_equal(np.arange(fights)[labels], ix[positions] - (48 + backfill))
        x = torch.arange(len(ix) * 3, dtype=torch.float32).reshape(-1, 3).requires_grad_()
        a = x[torch.as_tensor(positions)]
        b = x[where]
        assert torch.equal(a, b)
        assert torch.equal(torch.autograd.grad(a.square().sum(), x)[0],
                           torch.autograd.grad(b.square().sum(), x)[0])
