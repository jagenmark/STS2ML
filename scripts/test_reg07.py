"""CPU tests for the exact private learner and the optimizer boundary."""

import copy
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch
import reg07
from reg07_group import Group, audit_indices, check_resume, movement, validate

sys.path.insert(0, str(reg07.CODE))
from schema10_torch import EMA


@pytest.mark.parametrize("factor", [1, 4, 8])
def test_mean_then_clip(factor):
    torch.manual_seed(4)
    m = torch.nn.Linear(2, 1)
    expected = copy.deepcopy(m)
    opt = torch.optim.Adam(m.parameters())
    baseline = torch.optim.Adam(expected.parameters())
    ema = EMA(m)
    initial = copy.deepcopy(ema.shadow)
    group = Group(opt, ema, tuple(m.parameters()), factor)
    x = torch.randn(factor, 2) * 40
    expected(x).square().mean().backward()
    norm = torch.nn.utils.clip_grad_norm_(expected.parameters(), .5)
    baseline.step()
    for i, row in enumerate(x):
        assert group.backward(m(row).square().mean(), None, None) == (i == factor - 1)
        assert not opt.state and not ema.steps
    torch.testing.assert_close(group.clip(False), norm)
    group.step()
    assert group.steps == ema.steps == 1 and ema.decay == .999
    for name, p in m.named_parameters():
        torch.testing.assert_close(p, expected.get_parameter(name))
        torch.testing.assert_close(ema.shadow[name], initial[name].lerp(p.detach(), 1-.999**factor))


def test_integrity():
    m = torch.nn.Linear(2, 1)
    opt = torch.optim.Adam(m.parameters())
    ema = EMA(m)
    group = Group(opt, ema, tuple(m.parameters()), 4)
    for i in range(4):
        group.backward(m.weight.sum() + (float("inf") if i == 0 else 0), None, None)
    with pytest.raises(ValueError, match="Nonfinite"):
        group.clip(False)
    assert not opt.state and ema.steps == 0
    with pytest.raises(ValueError):
        validate(13, False, (), 1025, 1024, 4, ema)
    with pytest.raises(ValueError):
        check_resume({"reg07_factor": 4}, 8)
    with pytest.raises(ValueError):
        check_resume({"generation": 21619}, 4)
    check_resume({"generation": 21618}, 4)
    check_resume({"reg07_factor": 4}, 4)
    with pytest.raises(ValueError):
        reg07.instrument("ppo_timed.py", "unknown", 4)


def test_probe_spreads_across_lanes_without_advancing_numpy():
    state = np.random.get_state()
    indices = audit_indices(24576, 1024)
    np.testing.assert_equal(state, np.random.get_state())
    np.testing.assert_array_equal(indices, audit_indices(24576, 1024))
    np.testing.assert_array_equal(indices // 24, np.arange(1024))
    assert set(np.bincount(indices // 1024)) <= {42, 43, 44}
    np.testing.assert_array_equal(audit_indices(3, 5), np.arange(3))
    with pytest.raises(ValueError):
        audit_indices(0, 5)


def test_signed_value_return_has_value_units():
    lp = torch.zeros(2, 2).log_softmax(-1)
    both = torch.ones(2, dtype=torch.bool)
    start = lp, torch.zeros(2)
    actor = lp, torch.tensor([3., 4.])
    end = lp, -actor[1] / 2
    result = movement(actor, start, end, both, both)["combat"]
    rms = np.sqrt(12.5)
    assert result["value_projection"] == pytest.approx(-.5)
    assert result["value_return_rms"] == pytest.approx(-rms / 2)
    assert result["value_gap_rms"] == pytest.approx(rms)
    assert result["value_step_rms"] == pytest.approx(rms / 2)
    assert result["value_remaining_rms"] == pytest.approx(1.5 * rms)
    zero = movement(start, start, end, both, both)["combat"]
    assert zero["value_return_rms"] is zero["value_projection"] is None
    assert zero["value_gap_rms"] == 0


def test_direction():
    a = (torch.tensor([[.8, .2], [1., 0.]]).log(), torch.ones(2))
    b = (torch.tensor([[.2, .8], [1., 0.]]).log(), torch.zeros(2))
    result = movement(a, b, a, torch.tensor([True, False]), torch.tensor([True, False]))
    assert set(result) == {"combat"}
    assert result["combat"]["retraced"] == pytest.approx(1)
    assert result["combat"]["value_projection"] == 1
    assert result["combat"]["actor_kl_after"] == 0


def test_schema13_two_epochs():
    import numeric
    from online_prefight import setup_head
    from schema13_model import initialize
    from schema13_torch import Net13
    from test_schema13 import synthetic, load_net

    assert numeric.SCHEMA == 13
    torch.set_num_threads(1)
    source = (reg07.CODE / "ppo_learner.py").read_text(encoding="utf-8")
    pristine = {"__name__": "control"}
    exec(compile(source, "control", "exec"), pristine)
    n = 24
    rows = [synthetic(choices=3+i%2, combat=bool(i%2)) for i in range(n)]
    action = np.arange(n) % 3
    model = load_net(Net13, initialize(98, width=128, heads=4, layers=4))
    actor = copy.deepcopy(model)
    with torch.no_grad():
        actor.policy_in.mul_(3)
        batch = pristine["GenerationBatch10"](rows, "cpu")
        logp, v, macro = pristine["inspect_partition"](actor, batch.select(np.arange(n)), torch.from_numpy(action))
    target = np.zeros((n, 6), np.float32)
    mask = np.ones_like(target, dtype=bool)

    def prepared(*args, **kwargs):
        data = dict(value=v.numpy(), macro_v=macro.numpy(), macro_target=macro.numpy()+.2,
                    logp=logp.numpy(), action=action, combat=np.arange(n)%2 == 1, aux_target=target, aux_mask=mask,
                    reward=np.zeros(n), parts=np.zeros((n, 4)), next_v=np.zeros(n),
                    episode_aux=[(rows[0], target[0], mask[0])], done=np.zeros(n, bool),
                    fight_aux=[(rows[1], 1, np.float32(0), np.float32(.5))],
                    cut=np.zeros(n, bool), step_limit=np.zeros(n, bool))
        ad = np.linspace(-1., 1., n, dtype=np.float32)
        return rows, data, ad, ad * .9

    def run(ns):
        torch.manual_seed(5)
        ns.update(prepare=prepared, MINIBATCH=3)
        net = copy.deepcopy(model)
        opt = ns["adam_optimizer"](net.parameters())
        setup_head(net, opt, None)
        ema = EMA(net)
        result = ns["update"]({}, 42, net, opt, SimpleNamespace(last={}), np.random.default_rng(42),
                              ema=ema, diagnostics=True, behavior_net=actor,
                              rollout=SimpleNamespace(behavior_version=41, behavior_sha="example"))
        assert result["aux_backfill_rows"] == result["prefight_rows"] == 1
        assert all(int(s["step"]) == 2 for s in opt.prefight_adam.state.values()) and opt.prefight_adam.state
        return result, [*net.parameters(), *opt.prefight.parameters(), *ema.shadow.values()]

    control, reference = run(pristine)
    for factor in (1, 4, 8):
        private = {"__name__": "trial"}
        exec(compile(reg07.instrument("ppo_learner.py", source, factor), "private", "exec"), private)
        result, values = run(private)
        assert result["optimizer_steps"] == result["ema_steps"] == 16 // factor
        assert result["microbatches"] == 16
        assert result["minibatch_order_sha256"] == control["minibatch_order_sha256"]
        assert set(result["reg07_movement"]) == {"combat", "macro"}
        assert all(torch.isfinite(v).all() for v in values)
        if factor == 1:
            for a, b in zip(values, reference, strict=True):
                assert torch.equal(a, b)
            for name in control:
                assert result[name] == control[name], name
