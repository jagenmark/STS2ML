"""S14-06 CPU routing and current-learner integration on miniature public menus."""

from dataclasses import replace
from functools import partial

import pytest

torch = pytest.importorskip("torch")

from schema14_heads import PublicPolicy, TrainingValue
from schema14_learner import Decision, Learner, Observation
from schema14_model import PublicTrunk
from schema14_private import SLOTS, from_initial_save
from schema14_tensor import build_vocab, collate_public
from schema14_value import ValueBranch


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(614)
        macro = dict(macro=True, records=[{"reward": "card"}], refs={("reward", 0): 0})
        combat = dict(macro=False, records=[{"hand": "card"}, {"enemy": "target"}, {"potion": "p"}],
                      refs={("hand", 0): 0, ("enemy", 0): 1, ("potion", 0): 2})

        def menu(kinds, refs):
            return dict(records=[{"kind": k} for k in kinds], refs=refs, bindings=kinds)

        reward = menu(["choose", "skip"], [(0, -1), (-1, -1)])
        turn = menu(["play", "use", "end"], [(0, 1), (2, 1), (-1, -1)])
        vocab = build_vocab([(macro, reward), (combat, turn)])
        learner = Learner(partial(collate_public, vocab=vocab),
                          PublicTrunk(len(vocab), width=8, layers=1, heads=2, ffn=16),
                          PublicPolicy(8), ValueBranch(5, SLOTS, 8))
        yield learner, [Observation(0, 2, 0, macro, reward, (1,), (0,)),
                        Observation(0, 2, 1, combat, turn, (1, 2), (0, 1))]


def test_reference_padding_and_public_fallback(model):
    learner, observations = model
    branch = learner.critic
    ctx = torch.randn(2, 8)
    macro = torch.tensor([True, False])
    ids = torch.tensor([[1, 0], [1, 2]])
    slots = torch.tensor([[0, 777], [0, 1]])
    with torch.no_grad():
        branch.fut_out.weight.normal_()
    ref = TrainingValue(5, SLOTS, 8)
    ref.load_state_dict({k: branch.state_dict()[k] for k in ref.state_dict()})
    value, cont = branch(ctx, macro, future_ids=ids, future_slots=slots)
    assert torch.equal(value, ref(ctx, macro, future_ids=ids, future_slots=slots))
    assert value[0] == cont[0] and value[1] != cont[1]
    fallback = branch.public_values(ctx, macro)
    for k in (0, 2):
        empty = branch(ctx, macro, future_ids=ids[:, :k] * 0, future_slots=slots[:, :k])
        torch.testing.assert_close(empty, fallback)
    with pytest.raises(ValueError):
        branch(ctx, macro, future_ids=ids.float(), future_slots=slots)
    with pytest.raises(ValueError):
        branch(ctx, macro, future_ids=ids, future_slots=slots[:1])
    record = from_initial_save(None, lane=0, trajectory=2, vocab=())
    learner([replace(o, **record.inputs(lane=o.lane, trajectory=o.trajectory)) for o in observations])


def test_private_sensitivity_and_public_isolation(model):
    learner, obs = model
    changed = [replace(o, future_ids=(3, 4, 3), future_slots=(0, 1, 2)) for o in obs]
    critic = learner.critic
    optimizer = torch.optim.Adam(critic.parameters(), lr=0.01)
    _, value, cont = learner(obs)
    torch.testing.assert_close((value, cont), learner(changed)[1:], rtol=0, atol=0)
    (value.sum() + cont[1]).backward()
    assert critic.fut_out.weight.grad.norm() > 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    def public(rows):
        batch = learner.collate([(o.public, o.actions) for o in rows])
        ctx, logits = learner.actor(batch)
        return batch, logits, ctx, critic.public_values(ctx, batch["macro"])

    original = public(obs)
    scores, value, cont = learner(obs)
    alternatives, v2, c2 = learner(changed)
    torch.testing.assert_close(public(changed), original, rtol=0, atol=0)
    torch.testing.assert_close(scores, alternatives, rtol=0, atol=0)
    assert (value != v2).all() and (cont != c2).all()
    assert all(k.startswith(("trunk.", "policy.")) for k in learner.actor.state_dict())
    cont[1].backward()
    assert critic.fut_emb.weight.grad[1:].norm() > 0 and critic.fut_slot.weight.grad.norm() > 0
    assert critic.fut_emb.weight.grad[0].count_nonzero() == 0


def test_mixed_continuation_does_not_train_decision_heads(model):
    learner, obs = model
    _, _, continuation = learner(obs)
    continuation[1].backward()
    assert learner.critic.continuation_mlp[-1].weight.grad.norm() > 0
    for head in (learner.critic.value_mlp, learner.critic.value_mlp_m):
        assert all(p.grad is None or not p.grad.count_nonzero() for p in head.parameters())


@pytest.mark.parametrize("row,output,active", [(0, 1, "value_mlp_m"), (1, 1, "value_mlp"),
                                               (1, 2, "continuation_mlp")])
def test_direct_gradients_and_adam_history(model, row, output, active):
    learner, obs = model
    optimizer = torch.optim.AdamW(learner.parameters(), lr=0.01)
    _, value, cont = learner(obs)
    (value.sum() + cont[1]).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    inactive = [p for name in ("value_mlp", "value_mlp_m", "continuation_mlp") if name != active
                for p in getattr(learner.critic, name).parameters()]
    saved = [(p.detach().clone(), {k: v.clone() for k, v in optimizer.state[p].items()})
             for p in inactive]
    learner([obs[row]])[output].square().sum().backward()
    grad = learner.actor.trunk.blocks[0].qkv.weight.grad
    assert grad.isfinite().all() and grad.norm() > 0
    assert all(p.grad is None for p in learner.actor.policy.parameters())
    assert all(p.grad.norm() > 0 for p in getattr(learner.critic, active).parameters())
    optimizer.step()
    for p, (weight, moments) in zip(inactive, saved, strict=True):
        assert p.grad is None and torch.equal(p, weight)
        assert moments and all(torch.equal(v, optimizer.state[p][k]) for k, v in moments.items())


@pytest.mark.parametrize("boundary", ["combat", "macro", "terminal"])
def test_cut_uses_actual_successor_and_both_clocks(model, boundary):
    learner, (macro, combat) = model
    with torch.no_grad():
        learner.critic.fut_out.weight.normal_()
    terminal = boundary == "terminal"
    successor = None if terminal else replace(combat if boundary == "combat" else macro,
                                              step=2, future_ids=(4,), future_slots=(3,))
    rows = [Decision(macro, 0, 5, -0.5, 1.0),
            Decision(combat, 1, 5, -1.0, 2.0, terminal=terminal, cut_successor=successor)]
    targets = learner.targets(rows, behavior_version=5, batch_size=1, gamma=1.0,
                              combat_lambda=0.8, macro_lambda=0.9)
    with torch.no_grad():
        v = c = torch.tensor(0.)
        if successor is not None:
            _, v, c = learner([successor])
            v, c = v[0], c[0]
            assert (v != c).item() == (boundary == "combat")
            assert c != learner([combat])[2][0]
    torch.testing.assert_close(targets.returns, torch.stack((3 + c, 2 + v)))
    torch.testing.assert_close(targets.continuation, torch.stack((torch.tensor(0.), 2 + c)))
    assert not targets.returns.requires_grad and not targets.continuation.requires_grad
    loss, _ = learner.loss(rows, targets, torch.tensor([1]))
    loss.sum().backward()
    assert learner.critic.continuation_mlp[-1].weight.grad.norm() > 0
    assert all(p.grad is None for p in learner.critic.value_mlp_m.parameters())
