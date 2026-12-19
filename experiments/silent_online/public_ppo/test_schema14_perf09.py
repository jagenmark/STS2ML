"""PERF-09 numerical and memory regression gates, with no simulator dependency."""
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from schema14_aux_heads import AuxHeads
from schema14_learner import _policy
from schema14_shard import FlatBatch, decode_flat, encode
from test_schema14_aux_heads import labels
from test_schema14_aux_integration import _factory, _rows
from test_schema14_shard import frozen_frame
from test_schema14_training import assert_identical


def test_flat_keeps_history_features_without_a_second_age_vector():
    shard, _ = decode_flat(encode(*frozen_frame(65535)), 0, 3, "test")
    expected = shard.hist_scale.copy()
    flat = FlatBatch([shard])
    assert getattr(flat, "ages", None) is None
    np.testing.assert_array_equal(flat.hist_scale, expected)
    assert (flat.base_cnt[0], flat.cmd_cnt[0], flat.enm_cnt[0]) == (2, 1, 1)
    flat.validate(3)


def test_target_policy_skips_only_entropy():
    menus = torch.tensor([[1., -torch.inf], [-3., .1]])
    actions = torch.tensor([0, 1])
    score, entropy = _policy(menus, actions)
    target, unused = _policy(menus, actions, entropy=False)
    assert_identical(target, score)
    assert unused is None and torch.isfinite(entropy).all()


@pytest.mark.parametrize("n", [1, 3, 256, 512])
def test_auxiliary_values_and_gradients_match_separate_columns(n):
    width = 256 if n >= 256 else 8
    heads = AuxHeads(width)
    x = torch.randn(n, width, requires_grad=True)
    chosen = torch.randn(n, 4 * width, requires_grad=True)
    y = labels().repeat((n + 2) // 3, 1)[:n]
    scale = torch.arange(1., 7.)
    w = y[:, ::2] * scale
    a, b, c = heads.fight(x), heads.short(chosen), heads.boss(chosen)
    ref = (
        w[:, 0] * F.binary_cross_entropy_with_logits(a[:, 0], y[:, 1], reduction="none")
        + w[:, 1] * F.smooth_l1_loss(a[:, 1], y[:, 3], reduction="none"),
        w[:, 2] * F.cross_entropy(b[:, :3], y[:, 5].long(), reduction="none")
        + w[:, 3] * F.smooth_l1_loss(b[:, 3], y[:, 7], reduction="none")
        + w[:, 4] * F.smooth_l1_loss(b[:, 4], y[:, 9], reduction="none"),
        w[:, 5] * F.cross_entropy(c, y[:, 11].long(), reduction="none"))
    actual = heads(x, chosen, y, scale)
    assert_identical(actual, ref)
    params = (x, chosen, *heads.parameters())

    def gradients(losses):
        return torch.autograd.grad(sum(loss.sum() for loss in losses), params)

    # Split backward can preserve -0 where adding two disjoint slices produced +0.
    torch.testing.assert_close(gradients(actual), gradients(ref), rtol=0, atol=0)


@pytest.mark.parametrize("field", ["returns", "continuation"])
def test_saturated_infinite_targets_still_fail(field):
    net = _factory()
    rows, _ = _rows()
    t = net.targets(rows, behavior_version=0, batch_size=8, gamma=1.,
                    combat_lambda=.95, macro_lambda=.95)
    invalid = replace(t, **{field: torch.full_like(t.returns, torch.inf)})
    with pytest.raises(ValueError, match="Nonfinite"):
        net.loss(rows, invalid, torch.arange(len(rows)))


@pytest.mark.parametrize("n", [1, 7, 512])
def test_joint_critic_matches_separate_rows(n):
    critic = _factory().critic
    a, b = [torch.randn(n, 56, requires_grad=True) for _ in range(2)]
    y, z = torch.randn(2, n)
    mask = torch.arange(n) % 3 == 0
    ref = critic.cross_entropy(a, y) + critic.cross_entropy(b, z).masked_fill(mask, 0)
    first, second = critic.cross_entropy(torch.cat((a, b)), torch.cat((y, z))).chunk(2)
    result = first + second.masked_fill(mask, 0)
    assert_identical(result, ref)
    assert_identical(torch.autograd.grad(result.sum(), (a, b)), torch.autograd.grad(ref.sum(), (a, b)))
