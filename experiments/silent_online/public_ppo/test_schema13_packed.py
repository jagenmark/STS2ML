"""CPU checks for the packed FP32 learner's transfer plan and gradients."""

import numpy as np
import pytest
import torch

from schema13_packed import project


@pytest.mark.parametrize("shape,residual", [
    ((7, 11), False), ((512, 11), True), ((533, 11), True), ((7, 91, 11), False),
])
def test_split_weight_matches_dense_gradient(shape, residual):
    rng = torch.Generator().manual_seed(483)

    def tensor(*dims):
        return torch.randn(*dims, generator=rng, dtype=torch.float64, requires_grad=True)

    x, w = tensor(*shape), tensor(shape[-1], 19)
    r = tensor(shape[0], 19) if residual else None
    expected = torch.addmm(r, x, w) if residual else x @ w
    actual = project(x, w, r)
    assert torch.equal(actual, expected)
    args = (x, w, r) if residual else (x, w)
    grad = tensor(*actual.shape[:-1], 38)[..., ::2].detach()
    for lhs, rhs in zip(torch.autograd.grad(actual, args, grad),
                        torch.autograd.grad(expected, args, grad), strict=True):
        torch.testing.assert_close(lhs, rhs, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("groups", [
    [("deck", 0)], [("deck", 4)], [("player", 2)],
    [("deck", 4), ("pile_attention", 0), ("player", 2), ("deck", 3)],
])
def test_pools_preserve_masks_empty_branches_and_repeated_rows(groups):
    from schema11_features import pooling_plan
    from schema13_features import ROLE_IDS
    from schema13_packed import pool_plan
    from schema13_torch import Net13

    roles = [ROLE_IDS[key] for name, count in groups for key in [name] + ["deck_card"] * count]
    offsets = np.cumsum([0] + [n + 1 for _, n in groups])
    ordinary = pooling_plan(np.asarray(roles), offsets)
    net = Net13(128, 4, layers=1)
    embedded = torch.randn(len(roles), 128, requires_grad=True)
    upstream = torch.randn(len(groups), 128)

    def compute(plan):
        tokens = net.board_tokens(embedded, None, None, tuple(map(torch.from_numpy, plan)))
        return tokens, *torch.autograd.grad(tokens, (embedded, net.pool_query), upstream)

    for actual, expected in zip(compute(pool_plan(ordinary)), compute(ordinary), strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)


def test_transfer_only_and_packed_torch_parity(monkeypatch):
    from ppo_learner import GenerationBatch10, pack_transfer
    from schema13_torch import Net13
    from test_schema13 import synthetic

    rows = [synthetic("shop"), synthetic("map_select", cards=()),
            synthetic("rest_site", cards=(1, 1, 3, 1), choices=17)]
    net = Net13(128, 4, layers=1)
    batch = GenerationBatch10(rows, "cpu", packed_attention=True)
    ix = np.array([2, 1, 0, 0])

    def check(fast):
        monkeypatch.setenv("PUBLIC_SCHEMA13_GPU_FAST", str(int(fast)))
        assert batch.collate(ix)[16].ndim == 1
        arrays = batch.collate(ix, transfer=True)
        assert arrays[16].ndim == 1 + fast
        raw, views = pack_transfer(arrays, pin_memory=False)
        args = [raw[start:start+n].view(dtype).view(shape) for start, n, dtype, shape in views]
        net.zero_grad(set_to_none=True)
        logits, value = net(*args)
        (logits[:, 1].sum() + value.sum()).backward()
        return logits, value, {name: p.grad for name, p in net.named_parameters()}

    ref, actual = check(False), check(True)
    for a, b in zip(ref[:2], actual[:2], strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ref[2], actual[2], atol=2e-5, rtol=2e-5)
    batch.packed_attention = False
    assert batch.collate(ix, transfer=True)[16].ndim == 1
