"""Small CPU probes of weighting, gradients, sampling and exact restart."""
import io
import json
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from schema14_aux_weights import WeightController


def _losses():
    a, b = params = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.zeros(2))
    ppo = a + b
    return params, ppo, (ppo * 10, ppo * -10, ppo * 0)


def _update(c, size=32, *, tasks=None):
    params, ppo, default = _losses()
    values = default if tasks is None else tasks(ppo)
    c.begin_update()
    for _ in range(size):
        c.combine(ppo, values, params)
    result = c.end_update()
    json.dumps(result, allow_nan=False)
    return result


def test_one_random_probe_per_block_with_independent_rng():
    def positions(seed, nblocks):
        c = WeightController(seed)
        selected = []
        params, ppo, tasks = _losses()
        c.begin_update()
        with patch.object(torch.autograd, "grad", wraps=torch.autograd.grad) as grad:
            for i in range(32 * nblocks):
                before = grad.call_count
                c.combine(ppo, tasks, params)
                calls = grad.call_count - before
                assert calls in (0, 4)
                if calls:
                    selected.append(i)
        m = c.end_update()
        assert m["aux_grad_samples"] == nblocks
        assert m["aux_microbatches"] == nblocks * 32
        assert [i // 32 for i in selected] == list(range(nblocks))
        return selected

    rng = torch.get_rng_state()
    chosen = positions(141, 12)
    assert torch.equal(torch.get_rng_state(), rng)
    assert len(set(i % 32 for i in chosen)) > 1
    assert positions(141, 12) == chosen != positions(140, 12)


def test_combination_and_read_only_probes_do_not_pollute_accumulation():
    c = WeightController(1)
    params, ppo, tasks = _losses()
    for p in params:
        p.grad = torch.full_like(p, 3.)
    c.begin_update()
    original = c.weights
    for _ in range(32):
        loss = c.combine(ppo, tasks, params)
        assert c.weights == original
    for p in params:
        torch.testing.assert_close(p.grad, torch.full_like(p, 3.))
    loss.sum().backward()
    for p in params:
        torch.testing.assert_close(p.grad, torch.full_like(p, 4.))
    m = c.end_update()
    assert m["aux_2_weight"] == original[0]
    assert m["aux_2_grad_norm"] == pytest.approx(m["aux_2_ppo_norm"] * 10)
    assert m["aux_2_cosine"] == pytest.approx(1.)
    assert m["aux_3_cosine"] == pytest.approx(-1.)
    assert m["aux_2_next_weight"] == pytest.approx(.10 / 3 / 10)
    assert m["aux_3_next_weight"] == pytest.approx(m["aux_2_next_weight"] / 10)
    assert m["aux_4_grad_samples"] == 0 and m["aux_4_cosine"] is None
    assert m["aux_4_next_weight"] == original[2]
    c.begin_update()
    params, ppo, tasks = _losses()
    loss = c.combine(ppo, tasks, params)
    torch.testing.assert_close(loss, ppo * (1 + 10 * c.weights[0] - 10 * c.weights[1]))
    loss.sum().backward()
    for p in params:
        torch.testing.assert_close(p.grad, torch.full_like(p, 1 + 10*c.weights[0] - 10*c.weights[1]))
    c.end_update()


def test_caps_missing_samples_and_recovery_after_large_conflicting_gradient():
    c = WeightController(2)
    for _ in range(15):
        m = _update(c, tasks=lambda p: (p * .01, p * .01, p * .01))
        assert m["aux_2_next_weight"] <= 1.25 * m["aux_2_weight"]
    assert c.weights == (.1, .1, .1)
    _update(c, tasks=lambda p: (p * 100, p * 100, p * 100))
    # The current sample contributes 10% to the EMA after warmup.
    smoothed = .9 * .01 + .1 * 100
    assert smoothed * sum(c.weights) == pytest.approx(.1)
    prev = c.weights
    m = _update(c, tasks=lambda p: (p * 0, p * 0, p * 0))
    assert m["aux_3_grad_samples"] == 0 and c.weights == prev
    _update(c, tasks=lambda p: (p, p, p))
    assert all(w <= 1.25 * prev[i] for i, w in enumerate(c.weights))


def test_zero_ppo_norm_skips_each_pair():
    c = WeightController(3)
    params, ppo, tasks = _losses()
    c.begin_update()
    for _ in range(32):
        c.combine(ppo * 0, tasks, params)
    old = c.weights
    assert c.end_update()["aux_2_grad_samples"] == 0
    assert old == c.weights


def test_exact_weights_only_resume_mid_block_and_ema():
    c = WeightController(42)
    first = _update(c, 45)
    buf = io.BytesIO()
    torch.save(c.state_dict(), buf)
    buf.seek(0)
    restored = WeightController(42)
    restored.load_state_dict(torch.load(buf, weights_only=True, map_location="cpu"))
    assert c.state_dict() == restored.state_dict()
    count = first["aux_grad_samples"]
    for size in [1] * 19 + [32, 96]:
        m = _update(c, size, tasks=lambda p: (p, p * 5, p * -3))
        assert m == _update(restored, size, tasks=lambda p: (p, p * 5, p * -3))
        count += m["aux_grad_samples"]
        assert c.state_dict() == restored.state_dict()
    assert count == 6
    assert 45 + 19 + 32 + 96 == c.microbatches


def test_nonfinite_probe_rejected_before_publication():
    c = WeightController(7)
    with pytest.raises(ValueError, match="Nonfinite"):
        _update(c, tasks=lambda p: (p, p * torch.nan, p))
    with pytest.raises(RuntimeError, match="partial"):
        c.state_dict()


def test_controller_rejects_bad_state_and_phase():
    c = WeightController(4)
    _update(c)
    state = c.state_dict()
    for field in (dict(seed=3), dict(microbatches=-1), dict(extra=0), dict(format=2),
                  dict(ema=(None,) * 3), dict(ema=((1., 1., float("nan")),) * 3),
                  dict(weights=(.5, .01, .01)), dict(weights=(.08, .08, .08))):
        with pytest.raises(ValueError):
            c.load_state_dict({**state, **field})
        assert c.state_dict() == state
    params, ppo, tasks = _losses()
    with pytest.raises(RuntimeError):
        c.combine(ppo, tasks, params)
    c.begin_update()
    with pytest.raises(RuntimeError):
        c.load_state_dict(state)
    with pytest.raises(RuntimeError):
        c.begin_update()
    with pytest.raises(ValueError):
        c.combine(ppo, tasks[:2], params)
    with pytest.raises(RuntimeError):
        c.end_update()


def _boss_blocks(c, blocks):
    """Make every selected probe within each block have the specified signal."""
    param = torch.nn.Parameter(torch.ones(()))
    c.begin_update()
    for rows, ppo_scale, boss_scale in blocks:
        x = param.expand(rows)
        for _ in range(32):
            c.combine(x * ppo_scale, (x * 0, x * 0, x * boss_scale), (param,))
    return c.end_update()


def test_sorted_cluster_and_uniform_boss_gradients_have_same_weight():
    dense, rare = WeightController(5), WeightController(5)
    distributed = _boss_blocks(dense, [(4, 1, 8)] * 8)
    clustered = _boss_blocks(rare, [(4, 1, 0)] * 7 + [(4, 1, 64)])
    assert clustered["aux_grad_samples"] == 8
    assert clustered["aux_4_grad_samples"] == 1
    assert distributed["aux_4_grad_samples"] == 8
    for m in (clustered, distributed):
        assert m["aux_4_ppo_norm"] == 1
        assert m["aux_4_grad_norm"] == 8
        assert m["aux_4_cosine"] == 1
        assert m["aux_4_next_weight"] == pytest.approx(.1 / 3 / 8)
    assert dense.state_dict() == rare.state_dict()

    # Missing all boss samples freezes history and weight. Then one hot
    # sample in eight should affect the EMA, without bypassing smoothing.
    state = rare.state_dict()
    _boss_blocks(rare, [(4, 1, 0)] * 8)
    assert state["ema"] == rare.state_dict()["ema"]
    assert state["weights"] == rare.weights
    restored = WeightController(5)
    restored.load_state_dict(rare.state_dict())
    spike = [(4, 1, 0)] * 7 + [(4, 1, 640)]
    m = _boss_blocks(rare, spike)
    assert _boss_blocks(restored, spike) == m
    assert m["aux_4_next_weight"] == pytest.approx(.1 / 3 / (.9 * 8 + .1 * 80))
    assert m["aux_4_next_weight"] > .1 / 3 / 80


def test_uneven_probe_lengths_weight_both_gradient_norms_by_rows():
    m = _boss_blocks(WeightController(8), [(7, 2, 0), (1, 1, -64)])
    assert m["aux_grad_rows"] == 8
    assert m["aux_4_ppo_norm"] == 15 / 8
    assert m["aux_4_grad_norm"] == 8
    assert m["aux_4_cosine"] == -1
    assert m["aux_4_next_weight"] == pytest.approx(.1 / 3 * .1 * 15 / 64)


def test_nonfinite_sample_with_zero_ppo_is_rejected():
    with pytest.raises(ValueError, match="Nonfinite"):
        _boss_blocks(WeightController(7), [(4, 0, float("inf")), (4, 1, 2)])


def test_nonoverlapping_signals_still_contribute_norms_without_cosine():
    c = WeightController(5)
    m = _boss_blocks(c, [(3, 1, 0), (1, 0, 24)])
    assert m["aux_4_grad_samples"] == 0
    assert m["aux_4_ppo_norm"] == .75 and m["aux_4_grad_norm"] == 6
    assert m["aux_4_cosine"] is None
    assert m["aux_4_next_weight"] == pytest.approx(.1 / 3 / 8)
