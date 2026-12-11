"""Regression checks for the training-only head and its separate Adam checkpoint."""
from types import SimpleNamespace

import torch

from online_prefight import head_loss, setup_head


def test_survival_target_and_checkpoint_round_trip():
    identity = torch.nn.Parameter(torch.randn(4, 8))
    net = SimpleNamespace(width=8, identity=identity)
    opt = torch.optim.Adam([identity], lr=0.001)
    setup_head(net, opt, {})
    ctx = torch.randn(2, 8, requires_grad=True)
    ids = torch.tensor([1, 3])
    dead = torch.tensor([0., 1.])
    hp = torch.tensor([0.6, 0.])
    loss = head_loss(opt.prefight, ctx, identity[ids], dead, hp)
    assert torch.equal(loss, head_loss(opt.prefight, ctx, identity[ids], dead, hp + dead))
    loss.backward()
    assert ctx.grad.abs().sum() > 0
    assert identity.grad.abs().sum() > 0
    opt.prefight_adam.step()
    restored = torch.optim.Adam([identity], lr=0.001)
    setup_head(net, restored, dict(prefight=opt.prefight.state_dict(), prefight_adam=opt.prefight_adam.state_dict()))
    assert torch.equal(head_loss(opt.prefight, ctx, identity[ids], dead, hp),
                       head_loss(restored.prefight, ctx, identity[ids], dead, hp))
    assert all(state["step"] == 1 for state in restored.prefight_adam.state.values())
