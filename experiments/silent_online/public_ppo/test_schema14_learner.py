"""Tiny CPU probes for the two clocks, lagged probabilities and live gradients."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
from schema14_heads import PublicPolicy
from schema14_learner import Decision, Learner, Observation, _policy


def observation(step, macro, *, lane=0, future=()):
    kinds = ("card", "skip") if macro else ("target", "potion", "end_turn")
    public = dict(records=[{"hp": 10 + step}], refs={}, macro=macro)
    actions = dict(records=[{"kind": k} for k in kinds], refs=[(-1, -1)] * len(kinds),
                   bindings=[{"kind": k, "args": []} for k in kinds])
    return Observation(lane, 4, step, public, actions, future, (0,) * len(future))


def collate(examples):
    return dict(macro=torch.tensor([p["macro"] for p, _ in examples]),
                hp=torch.tensor([[p["records"][0]["hp"]] for p, _ in examples]).float(),
                owner=torch.tensor([i for i, (_, m) in enumerate(examples) for _ in m["records"]]),
                action=torch.tensor([[i] for _, m in examples for i in range(len(m["records"]))]))


class TinyTrunk(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))
        self.passes = []

    def forward(self, batch):
        assert set(batch) == {"hp", "action", "macro", "owner"}
        self.passes.append((torch.is_grad_enabled(), len(batch["hp"])))
        context = batch["hp"] * self.scale
        x = context[batch["owner"]]
        candidates = torch.cat((batch["action"], x, x, x), dim=1)
        return dict(context=context, candidates=candidates)


class TinyValue(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1))

    def forward(self, context, macro, *, future_ids, future_slots):
        assert future_ids.shape == future_slots.shape
        v = context[:, 0] + future_ids.sum(1) + self.bias
        return v, torch.where(macro, v, v + 100)


def factory():
    return Learner(collate, TinyTrunk(), PublicPolicy(width=1), TinyValue())


def example_rows():
    return [
        Decision(observation(0, True), 1, 3, -0.5, 1),
        Decision(observation(1, False), 2, 3, -1.5, 2,
                 cut_successor=observation(2, False, future=(3, 4))),
        Decision(observation(0, False, lane=1), 0, 3, -1, 3),
        Decision(observation(1, True, lane=1), 0, 3, -0.8, 4, terminal=True),
    ]


def targets(model, rows):
    return model.targets(rows, behavior_version=3, batch_size=2, gamma=1,
                         combat_lambda=0.25, macro_lambda=0.75)


def test_current_prepass_cut_terminal_and_value_gradient():
    model, rows = factory(), example_rows()
    t = targets(model, rows)
    assert model.actor.trunk.passes == [(False, 2), (False, 2), (False, 1)]
    assert not any(v.requires_grad for v in vars(t).values())
    # Cut successor has V=19, continuation=119. Lane 1 ends at a macro terminal.
    assert t.returns.tolist() == [122, 21, 14, 4]
    assert t.continuation.tolist() == [0, 121, 14, 0]
    with torch.no_grad():
        model.critic.bias.add_(2)
    assert targets(model, rows).returns.tolist() == [124, 23, 16, 4]
    assert t.returns.tolist() == [122, 21, 14, 4]
    _, v, c = model([rows[1].observation])
    (v + c).sum().backward()
    assert model.actor.trunk.scale.grad.item() == 22


def test_ratio_uses_behavior_not_current_and_private_changes_only_value():
    model, rows = factory(), example_rows()
    t = targets(model, rows)
    obs = rows[0].observation
    logits, v, _ = model([obs, replace(obs, future_ids=(7,), future_slots=(0,))])
    torch.testing.assert_close(logits[0], logits[1])
    assert (v[1] - v[0]).item() == 7
    old = t.start_logp - torch.log(torch.tensor(2.0))
    changed = replace(t, behavior_logp=old, advantage=torch.tensor([1., -1., 1., -1.]))
    idx = torch.arange(4)
    loss, stats = model.loss(rows, changed, idx)
    baseline, _ = model.loss(rows, replace(changed, behavior_logp=t.start_logp), idx)
    assert stats["clip"].all()
    # Positive advantages clip at 1.2, negative advantages keep the full ratio.
    torch.testing.assert_close(loss - baseline, torch.tensor([-.2, 1., -.2, 1.]), atol=.001, rtol=0)


def test_two_independent_clocks_inside_one_segment():
    rows = [Decision(observation(i, i in (0, 3)), 0, 3, -1., 1., terminal=i == 3)
            for i in range(4)]
    t = targets(factory(), rows)
    # Combat at step 2 has delta 2. Macro at step 3 has delta -12.
    assert t.returns.tolist() == [7, 13.5, 14, 1]


@pytest.mark.parametrize("change", [
    dict(action=-1), dict(action=2), dict(behavior_version=4), dict(reward=float("nan")),
    dict(behavior_logp=float("inf")), dict(cut_successor=observation(1, False, lane=1)),
    dict(terminal=True, cut_successor=observation(1, False)),
])
def test_reject_bad_rows(change):
    rows = example_rows()
    rows[0] = replace(rows[0], **change)
    with pytest.raises(ValueError):
        targets(factory(), rows)


def test_no_implicit_cross_lane_link_or_missing_cut():
    rows = example_rows()
    with pytest.raises(ValueError, match="trajectory successor"):
        targets(factory(), [rows[0], *rows[2:]])
    with pytest.raises(ValueError, match="trajectory successor"):
        targets(factory(), rows[:1])


def test_padded_policy_matches_ragged_logits_and_gradients_including_forced():
    rows = example_rows()[:3]
    logits = torch.tensor([2., -1., 0., 1., -2., 4.], requires_grad=True)
    menus = logits.split([2, 3, 1])
    logp, entropy = _policy(menus, rows)
    logs = [menu.log_softmax(0) for menu in menus]
    expected = torch.stack([p[row.action] for p, row in zip(logs, rows, strict=True)])
    reference = torch.stack([-(p.exp() * p).sum() for p in logs])
    torch.testing.assert_close(logp, expected)
    torch.testing.assert_close(entropy, reference)
    actual_grad, = torch.autograd.grad((logp + entropy).sum(), logits)
    expected_grad, = torch.autograd.grad((expected + reference).sum(), logits)
    torch.testing.assert_close(actual_grad, expected_grad)
    assert logp[-1] == entropy[-1] == actual_grad[-1] == 0
