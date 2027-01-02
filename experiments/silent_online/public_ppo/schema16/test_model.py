from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from . import model
from .observation import ACTION_INDEX, CONTEXT_INDEX, Decision, Frame, Lane
from .test_lane import battle, frame, prize
from .test_inventory import merchant, removals


def records():
    state = frame()
    fight = battle(state)
    reward = prize(fight)
    reward["cards"].append(dict(id="CARD.STRIKE_SILENT"))
    result = []
    for value, bias, mode in [
        (state, (0.1, -0.2), 1),
        (fight, None, 0),
        (reward, (0.1, 0, -0.2), 1),
        (merchant(), None, 1),
    ]:
        result.append(Lane.new_game().observe(Frame(value, mode=mode, bias=bias)))
    return tuple(result)


def assert_policy(a, b):
    for name in ("logits", "context", "features"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name


def test_encoding_missing_and_known_zero_and_contract_validation():
    rows = model._encode(({}, {"travel.hp": 0}, {"travel.hp": -2}), CONTEXT_INDEX)
    key = CONTEXT_INDEX["travel.hp"]
    assert rows[0, key] == rows[1, key] == 0
    assert rows[0, key + len(CONTEXT_INDEX)] == 0
    assert rows[1, key + len(CONTEXT_INDEX)] == 1
    assert rows[2, key] < 0 and torch.isfinite(rows).all()
    deck, combat, *_ = records()
    with pytest.raises(ValueError):
        replace(deck, context={"bogus": 1}).validate()
    for bad in (np.nan, np.inf, -np.inf, 1e100, -(10**500)):
        with pytest.raises(ValueError, match="nonfinite"):
            replace(deck, context={"travel.hp": bad}).validate()
        with pytest.raises(ValueError, match="nonfinite"):
            model.collate([replace(deck, context={"travel.hp": bad})])
    with pytest.raises(ValueError):
        Decision(combat.base, {}, ({},)).validate()
    with pytest.raises(ValueError):
        replace(deck, actions=()).validate()


@pytest.mark.parametrize("bf16", (False, True))
def test_exact_reference_step_zero_both_critics_rng_and_mode(bf16):
    decisions = records()
    base_rows = [d.base for d in decisions]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(33)
        old = model.reference.Model(bf16=bf16)
        rng = torch.get_rng_state()
        torch.random.default_generator.manual_seed(33)
        new = model.Model(bf16=bf16)
        assert torch.equal(rng, torch.get_rng_state())
        assert set(new.state_dict()) == set(old.state_dict()) | set(model.MODEL_NEW)
        for k, v in old.state_dict().items():
            assert torch.equal(v, new.state_dict()[k])
        with torch.no_grad():
            old.critic.fut_out.weight.fill_(0.002)
        model.lift(new, old.state_dict())
        private = (torch.arange(8).view(4, 2), torch.arange(8, 16).view(4, 2))
        with torch.no_grad():
            a, x = old(base_rows, private=private)
            b, y = new(decisions, private=private)
            for u, v in zip(a, b, strict=True):
                assert_policy(u, v)
            assert all(torch.equal(u, v) for u, v in zip(x, y, strict=True))
            no_private, z = new(decisions)
            assert not torch.equal(z[0], y[0])
            assert all(torch.equal(u.logits, v.logits) for u, v in zip(no_private, b, strict=True))


@pytest.mark.parametrize("bf16", (False, True))
def test_exact_packed_step_zero_legal_padding_and_auxiliary(bf16):
    decisions = records()
    private = (torch.arange(8).view(4, 2), torch.arange(8, 16).view(4, 2))
    base = model.staging.collate(
        [d.base for d in decisions], private=private, aux=torch.ones(4, 12)
    )
    mix = model.collate(decisions, private=private, aux=torch.ones(4, 12)).to("cpu")
    old = model.packed.PackedSchema15Model(bf16=bf16)
    new = model.lift(model.PackedModel(bf16=bf16), old.state_dict())
    with torch.no_grad():
        a, x = old(base)
        b, y = new(mix)
        assert_policy(a, b)
        assert torch.equal(base.public.legal, mix.public.legal)
        assert torch.isneginf(b.logits[~base.public.legal]).all()
        assert all(torch.equal(u, v) for u, v in zip(x, y, strict=True))
        assert torch.equal(b.probabilities, a.probabilities)
        left = old.auxiliary(a, base, torch.ones(6))
        right = new.auxiliary(b, mix, torch.ones(6))
        assert all(torch.equal(u, v) for u, v in zip(left, right, strict=True))
    with pytest.raises(TypeError):
        new(base)
    with pytest.raises(ValueError):
        model._attach(base, decisions[::-1])


@pytest.mark.parametrize("bf16", (False, True))
def test_inherited_target_pass_loss_and_gradients_at_zero(monkeypatch, bf16):
    """Use the original CPU objective on fixed labels. Never step an optimizer."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from schema15.packed_learner import ppo_loss, target_pass

    sample = records()
    options = dict(
        choices=[1, 0, 2, 0],
        aux=torch.ones(4, 12),
        private=(torch.arange(8).view(4, 2), torch.arange(8, 16).view(4, 2)),
    )
    base = model.staging.collate([d.base for d in sample], **options)
    mixed = model.collate(sample, **options)
    source = model.packed.PackedSchema15Model(bf16=bf16)
    current = model.lift(model.PackedModel(bf16=bf16), source.state_dict())
    target = target_pass(source, base)
    assert torch.equal(target, target_pass(current, mixed))
    labels = torch.stack(
        (
            target[:, 0],
            torch.tensor([0.1, -0.2, 0.5, -0.8]),
            torch.zeros(4),
            torch.ones(4),
            target[:, 0],
            target[:, 1],
        ),
        1,
    )

    def gradients(network, batch):
        policy, distributions = network(batch)
        ppo, ratio = ppo_loss(
            network.critic, policy.logits, distributions, batch.public.macro, batch.choices, labels
        )
        tasks = network.auxiliary(policy, batch, torch.ones(6))
        loss = ppo.mean() + sum(task.mean() for task in tasks)
        loss.backward()
        return loss.detach(), ratio.detach(), {k: p.grad for k, p in network.named_parameters()}

    old_loss, old_ratio, old = gradients(source, base)
    new_loss, new_ratio, new = gradients(current, mixed)
    assert torch.equal(old_loss, new_loss) and torch.equal(old_ratio, new_ratio)
    for k, value in old.items():
        if value is None:
            assert new[k] is None
        else:
            assert torch.equal(value, new[k]), k
    for name in model.MODEL_NEW:
        assert torch.isfinite(new[name]).all() and torch.count_nonzero(new[name])


def test_macro_context_and_score_receive_gradients_and_leave_combat_unchanged():
    decisions = records()
    batch = model.collate(decisions)
    reference = model.Model()
    learner = model.PackedModel()
    learner.load_state_dict(reference.state_dict(), strict=True)
    results, (values, _) = learner(batch)
    initial = results.logits.detach().clone()
    (-results.logits.log_softmax(1)[:, 0].mean()).backward()
    grads = {}
    for key, tensor in learner.actor.s16.named_parameters():
        assert torch.isfinite(tensor.grad).all() and tensor.grad.norm() > 0
        grads[key] = tensor.grad.clone()
    assert learner.actor.s16.context.grad[:, CONTEXT_INDEX["travel.hp"]].abs().sum() > 0
    assert learner.actor.s16.action.grad[ACTION_INDEX["path.forced_elite"]].abs().sum() > 0
    policies, _ = reference(decisions)
    (-torch.stack([p.logits.log_softmax(0)[0] for p in policies]).mean()).backward()
    for key, tensor in reference.actor.s16.named_parameters():
        torch.testing.assert_close(tensor.grad, grads[key], rtol=2e-4, atol=1e-6)
    with torch.no_grad():
        for key, tensor in learner.actor.s16.named_parameters():
            tensor.add_(grads[key], alpha=-0.5)
        reference.load_state_dict(learner.state_dict(), strict=True)
        changed, (new_values, _) = learner(batch)
        again, _ = reference(decisions)
        assert torch.equal(changed.logits[1], initial[1])
        assert torch.equal(new_values[1], values[1])
        assert not torch.equal(new_values[0], values[0])
        assert not torch.equal(changed.probabilities[0], initial.softmax(1)[0])
        for i, p in enumerate(again):
            torch.testing.assert_close(
                changed.logits[i][batch.public.legal[i]], p.logits, rtol=3e-5, atol=2e-6
            )
    learner.zero_grad(set_to_none=True)
    p, _ = learner(model.collate((decisions[1],)))
    p.logits.sum().backward()
    assert all(t.grad is None for t in learner.actor.s16.parameters())


def test_reused_s15_score_has_per_action_correction_after_bias():
    strike = dict(id="CARD.STRIKE_SILENT")
    decision = Lane().observe(Frame(removals([strike, strike]), bias=(0.125, -0.125)))
    key = "shop.spend"
    # Force an adversarial pair of identical S15 scores with different S16
    # data. The post-reuse correction must follow the original legal index.
    decision = replace(decision, actions=({key: 0}, {key: 10}))
    batch = model.collate([decision])
    b = replace(batch.public, score_source=torch.tensor([0, 0]))
    policy = model.PackedModel()
    with torch.no_grad():
        before = policy.policy(b)
        assert before.logits[0, 0] - before.logits[0, 1] == pytest.approx(0.25)
        policy.actor.s16.action[ACTION_INDEX[key], -1] = 15
        after = policy.policy(b)
        assert after.logits[0, 0] == before.logits[0, 0]
        assert after.logits[0, 1] > before.logits[0, 1]
        assert after.probabilities[0, 1] > before.probabilities[0, 1]
        assert torch.equal(before.context, after.context)


def test_lift_rejects_omitted_mixed_wrong_dtype_and_nonfinite():
    src = model.reference.Actor().state_dict()
    dst = model.Actor()
    for bad in (
        dict(src, cls=src["cls"].double()),
        dict(src, cls=src["cls"][:, :4]),
        dict(src, cls=src["cls"] * float("inf")),
        dst.state_dict(),
        {k: v for k, v in src.items() if k != "cls"},
    ):
        with pytest.raises(ValueError):
            model.lift(dst, bad)
