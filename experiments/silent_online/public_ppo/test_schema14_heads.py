"""CPU-only checks of the isolated ARCH-11 head interface."""

import pytest

torch = pytest.importorskip("torch")
from schema14_heads import LearnerForward, PublicPolicy, TrainingValue


@pytest.fixture
def heads():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(14)
        yield PublicPolicy(16), TrainingValue(32, 8, 16), torch.randn(2, 16)


def test_private_path_only_moves_values(heads):
    actor, critic, ctx = heads
    macro = torch.tensor([False, True])
    candidates = ctx.repeat(1, 4)
    ids = torch.tensor([[1, 0], [3, 4]])
    slots = torch.tensor([[0, 0], [1, 2]])
    logits = actor(candidates, macro).detach()
    assert all(name.startswith("cand_mlp") for name in actor.state_dict())
    with pytest.raises(TypeError):
        actor(candidates, macro, future_ids=ids)

    def values(items):
        return critic(ctx, macro, future_ids=items, future_slots=slots)

    # A zero-initialized private projection starts neutral. Activate it with a real update.
    assert torch.equal(values(ids), values(ids + 1))
    opt = torch.optim.Adam(critic.parameters(), lr=0.01)
    values(ids).square().sum().backward()
    assert all(p.grad is None for p in actor.parameters())
    opt.step()
    assert (values(ids) != values(ids + 1)).all()
    assert torch.equal(logits, actor(candidates, macro))
    padded = critic(ctx, macro, future_ids=torch.nn.functional.pad(ids, (0, 1)),
                    future_slots=torch.nn.functional.pad(slots, (0, 1), value=5))
    torch.testing.assert_close(padded, values(ids))
    empty = critic(ctx, macro, future_ids=ids[:, :0], future_slots=slots[:, :0])
    torch.testing.assert_close(empty, values(torch.zeros_like(ids)))
    with pytest.raises(ValueError):
        values(ids[:1])


@pytest.mark.parametrize("combat_only", [True, False])
def test_inactive_heads_keep_weights_and_moments(heads, combat_only):
    actor, critic, ctx = heads
    opt = torch.optim.AdamW([*actor.parameters(), *critic.parameters()], lr=0.01)

    def update(macro):
        opt.zero_grad(set_to_none=True)
        z = actor(ctx.repeat(1, 4), macro)
        v = critic(ctx, macro, future_ids=torch.ones(2, 1, dtype=torch.long),
                   future_slots=torch.zeros(2, 1, dtype=torch.long))
        (z.sum() + v.sum()).backward()
        opt.step()

    update(torch.tensor([False, True]))
    inactive = ((actor.cand_mlp_m, critic.value_mlp_m) if combat_only
                else (actor.cand_mlp, critic.value_mlp))
    saved = [(p, p.detach().clone(), {k: t.clone() for k, t in opt.state[p].items()})
             for head in inactive for p in head.parameters()]
    update(torch.full((2,), not combat_only))
    for p, weight, moments in saved:
        assert p.grad is None and torch.equal(p, weight)
        assert moments and all(torch.equal(opt.state[p][k], t) for k, t in moments.items())


@pytest.mark.parametrize("macro_flag", [False, True])
def test_fresh_targets_and_live_critic_gradients(heads, macro_flag):
    _, critic, inputs = heads
    trunk = torch.nn.Sequential(
        torch.nn.TransformerEncoderLayer(16, 4, 32, dropout=0, batch_first=True),
        torch.nn.Flatten(start_dim=1),
    )
    learner = LearnerForward(trunk, critic)
    public = inputs[:, None, :]
    macro = torch.full((2,), macro_flag)
    private = dict(future_ids=torch.ones(2, 1, dtype=torch.long),
                   future_slots=torch.zeros(2, 1, dtype=torch.long))
    stale = learner.target_values(public, macro, **private)
    with torch.no_grad():
        trunk[0].norm2.bias.add_(1)
    targets = learner.target_values(public, macro, **private)
    assert not targets.requires_grad and not torch.allclose(stale, targets)
    snapshot = targets.clone()
    _, values = learner(public, macro, **private)
    torch.testing.assert_close(values, targets)
    opt = torch.optim.SGD(learner.parameters(), lr=0.1)
    (values - (targets + 1)).square().mean().backward()
    grad = trunk[0].self_attn.in_proj_weight.grad
    assert grad is not None and grad.isfinite().all() and grad.norm() > 0
    opt.step()
    assert torch.equal(targets, snapshot)
    assert not torch.allclose(learner(public, macro, **private)[1], targets)
    with torch.no_grad(), pytest.raises(RuntimeError, match="differentiable"):
        learner(public, macro, **private)


def test_selective_precision_preserves_cpu_and_checkpoint_keys(heads):
    from types import SimpleNamespace
    from schema14_heads import configure_heads
    from schema14_value import ValueBranch
    policy, _, ctx = heads
    learner = SimpleNamespace(actor=policy, critic=ValueBranch(32, 8, 16))
    flags = torch.tensor([False, True])
    x = ctx.repeat(1, 4)
    reference = policy(x, flags)
    keys = list(policy.state_dict())
    configure_heads(learner, True)
    assert list(policy.state_dict()) == keys
    assert policy.cand_mlp.bf16 and policy.cand_mlp_m.bf16
    assert learner.critic.value_mlp.bf16 and learner.critic.value_mlp_m.bf16
    assert learner.critic.continuation_mlp.bf16
    actual = policy(x, flags)
    assert torch.equal(actual, reference) and actual.dtype == torch.float32
    actual.sum().backward()
    assert all(t.grad is not None and t.grad.dtype == torch.float32 for t in policy.parameters())
    configure_heads(learner, False)
    assert not learner.critic.continuation_mlp.bf16
