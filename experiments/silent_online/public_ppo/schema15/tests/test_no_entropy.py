from types import SimpleNamespace

import numpy as np
import pytest
import torch

from .. import fading, no_entropy
from ..packed_learner import ppo_loss


def test_entropy_only():
    critic = SimpleNamespace(labels=lambda x: torch.stack((x, 1-x), 1),
                             expectation=lambda x: x[:, 0])
    z = torch.tensor([[0.2, 0.6], [0.4, -0.3]], requires_grad=True)
    m = torch.tensor([False, True])
    y = torch.tensor([[-1., .4, .5, .2], [-.3, -.7, .1, .2]])
    def loss(**options):
        diag, parts = [], []
        l, r = ppo_loss(critic, z, (z.detach(), z.detach()), m, torch.tensor([0, 1]),
                        y, diag, temperature=.5, parts=parts, **options)
        return l, r, diag[0], parts
    a, b = loss(), loss(entropy_bonus=False)
    assert torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    assert torch.equal(a[3][0], b[3][0]) and not b[3][1].any()
    logs = (z / .5).log_softmax(1)
    expected = torch.tensor([.01, .05]) * (logs.exp() * logs).sum(1)
    torch.testing.assert_close(a[0] - b[0], expected)
    assert not torch.autograd.grad(b[3][1].sum(), z, retain_graph=True)[0].any()
    torch.testing.assert_close(torch.autograd.grad(b[0].sum(), z)[0],
                               torch.autograd.grad(a[3][0].sum(), z)[0])


def test_branch_contract(monkeypatch, tmp_path):
    monkeypatch.setattr(fading, "LOCK", tmp_path / "lock")
    fading.LOCK.write_text("test")
    arm = no_entropy.Arm.__new__(no_entropy.Arm)
    arm.beta0 = .3
    for v in (128, 129, 130, 192, 256):
        clock = dict(version=v, policy_updates=v - 2)
        parent = fading.Arm.contract(arm, clock)
        child = arm.contract(clock)
        if v > 128:
            assert child.pop("treatment") == no_entropy.treatment()
        assert child == parent
    with pytest.raises(ValueError):
        arm.contract(dict(version=257, policy_updates=255))


def test_episode_rewards():
    carry = {}
    a, b, c = dict(offset=0), dict(offset=1, practice=True), dict(offset=2)
    no_entropy.record_rewards({3: dict(reward=np.array([1., 9., .5]), episodes=[a,b])}, carry)
    no_entropy.record_rewards({3: dict(reward=np.array([.5, 0., 4.]), episodes=[c])}, carry)
    assert a["observed_return"] == 1 and "observed_return" not in b
    assert c["observed_return"] == 5 and c["observed_steps"] == 4
