"""Behavior correction and clipping reference are independent in the private trial."""
from copy import deepcopy

import numpy as np
import pytest

import critic_reference as ref


def test_importance_weight_preserves_the_unclipped_loss_and_gradient():
    torch = pytest.importorskip("torch")
    actor = np.log(np.array([.01, .58, .92, .4, .15, .55], np.float32))
    reference = np.log(np.array([.17, .42, .32, .4, .28, .5], np.float32))
    adv = np.array([3., 1., -1., 0., -3., 1.5], np.float32)
    source = deepcopy([actor, reference, adv])
    base, scaled, weight = ref.proximal_inputs(actor, reference, adv)
    before = torch.tensor(reference, requires_grad=True)
    for displacement in ([0.]*6, [.6, .05, -.5, .15, .3, -.7]):
        train = before+torch.tensor(displacement)
        r = (train-torch.tensor(base)).exp()
        a = torch.tensor(scaled)
        unscaled = torch.tensor(adv)
        original = (train-torch.tensor(actor)).exp()*unscaled
        torch.testing.assert_close(r*a, original)
        changed = torch.minimum(r*a, r.clamp(.8, 1.2)*a)
        explicit = torch.tensor(weight)*torch.minimum(r*unscaled, r.clamp(.8, 1.2)*unscaled)
        torch.testing.assert_close(changed, explicit)
        grad = torch.autograd.grad(changed.sum(), before, retain_graph=True)[0]
        expected = torch.autograd.grad(explicit.sum(), before, retain_graph=True)[0]
        torch.testing.assert_close(grad, expected)
        if not any(displacement):
            # The 17x row still has its original correction at the reference.
            torch.testing.assert_close(grad, original)
            assert grad[0].item() == pytest.approx(51.)
        else:
            assert grad[0].item() == grad[2].item() == 0.
    assert not np.shares_memory(base, reference)
    for actual, expected in zip((actor, reference, adv), source, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_same_reference_reduces_to_ordinary_ppo():
    lp = np.array([-1., -10., -.5, -.8, -14.5], dtype=np.float32)
    adv = np.array([.5, 1., -1., -1.5, 0.], dtype=np.float32)
    old, corrected, weight = ref.proximal_inputs(lp, lp, adv)
    np.testing.assert_array_equal(old, lp)
    np.testing.assert_array_equal(corrected, adv)
    np.testing.assert_array_equal(weight, np.ones_like(lp))


@pytest.mark.parametrize("old,new,adv", [
    ([-180.], [-1.], [1.]), ([-1.], [-180.], [1.]), ([1.], [-1.], [1.]),
    ([0.], [np.nan], [1.]), ([-1.], [-2.], [np.inf]), ([-1., -2.], [0.], [1.]),
])
def test_bad_corrections_fail_closed(old, new, adv):
    with pytest.raises(ValueError):
        ref.proximal_inputs(np.array(old), np.array(new), np.array(adv))


def test_comparison_requires_the_original_control_at_every_probe():
    learner = (np.zeros(256), np.tile([.7, .3], (256, 1)))
    actor = (np.ones(256), np.tile([.4, .6], (256, 1)))
    test = dict(behavior=actor, reference=learner)
    expected = ref.study.on_probes(actor, learner, test)
    out = ref.record_probe(actor, learner, test, expected)
    for r in out.values():
        assert r["behavior"]["retraced"] == pytest.approx(1.)
        assert r["reference"]["retraced"] == 0.
    expected["macro"]["behavior"]["mean"] += .001
    with pytest.raises(ValueError, match="control"):
        ref.record_probe(actor, learner, test, expected)


def test_inputs_are_pinned_to_the_behavior_labels():
    fields = {k: np.arange(4) for k in ("old", "action", "combat", "advantage",
                                       "behavior_target", "behavior_continuation")}
    h = ref.step.tensor_hash
    info = dict(optimizer="optimizer", order="permutation")
    ctrl = dict(info=dict(info, policy_inputs={k: h(fields[k]) for k in ("old", "action", "combat", "advantage")},
                          labels={"behavior": {k: h(fields["behavior_"+k]) for k in ("target", "continuation")}},
                          batch=1024), updates=[{}]*48)
    ref.verify_control(ctrl, info, fields)
    for k in fields:
        with pytest.raises(ValueError, match="control"):
            ref.verify_control(ctrl, info, dict(fields, **{k: fields[k][::-1]}))
    with pytest.raises(ValueError, match="control"):
        ref.verify_control(ctrl, dict(info, order="changed"), fields)
