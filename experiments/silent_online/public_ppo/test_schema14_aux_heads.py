"""CPU checks for learner-only losses and the mapping from rows to chosen moves."""
from dataclasses import replace
from functools import partial
import math

import pytest

torch = pytest.importorskip("torch")

from schema14_aux_heads import AuxHeads
from schema14_heads import PublicPolicy
from schema14_learner import Decision, Learner, Observation
from schema14_model import PublicTrunk
from schema14_packed import Encoder, GpuGeneration, compact, prefetch
from schema14_shard import FlatBatch, decode, decode_flat, encode
from schema14_tensor import build_vocab, collate_public
from schema14_value import ValueBranch


def labels():
    return torch.tensor([
        [0., 0, 0, 0,   0, 0, 0, 0,   0, 0,  0, 0],
        [1., 1, 1, .5,  1, 0, 1, -.5, 1, .5, 1, 2],
        [1., 0, 0, 0,   1, 2, 1, 1,   0, 0,  0, 0],
    ])


def test_separate_masks_and_effective_batch_scaling():
    heads = AuxHeads(2)
    for param in heads.parameters():
        torch.nn.init.zeros_(param)
    x = labels()
    scale = len(x) / x[:, ::2].sum(0)
    context, chosen = torch.randn(3, 2), torch.randn(3, 8)
    losses = heads(context, chosen, x, scale)
    assert all(loss.shape == (3,) and loss[0] == 0 for loss in losses)
    expected = torch.tensor([math.log(2) + .125, math.log(3) + (.125 + .5) / 2 + .125, math.log(3)])
    torch.testing.assert_close(torch.stack(losses).mean(dim=1), expected)
    # No renormalization on a short final split with no boss/HP-survival labels.
    pieces = [torch.stack(heads(context[i], chosen[i], x[i], scale))
              for i in (slice(0, 2), slice(2, 3))]
    torch.testing.assert_close(torch.cat(pieces, dim=1), torch.stack(losses))
    sum(loss.sum() for loss in losses).backward()
    torch.testing.assert_close(heads.fight[-1].bias.grad, torch.tensor([0., -1.5]))
    torch.testing.assert_close(heads.boss[-1].bias.grad, torch.tensor([1., 1., -2.]))
    with pytest.raises(ValueError):
        heads(context, chosen, x[:1], scale)
    with pytest.raises(ValueError):
        heads(context, chosen, x, scale.unsqueeze(0))


def test_no_extra_trunk_pass_and_no_private_features():
    from test_schema14_learner import example_rows, factory, targets

    model, rows = factory(), example_rows()
    frozen = set(model.actor.state_dict())
    model.aux_heads = AuxHeads(1)
    assert set(model.actor.state_dict()) == frozen
    t = targets(model, rows)
    order = torch.tensor([2, 1])
    aux = (labels()[[2, 1]], torch.ones(6))
    model.actor.trunk.passes.clear()
    _, _, tasks = model.loss(rows, t, order, aux=aux)
    assert model.actor.trunk.passes == [(True, 2)]
    context = torch.tensor([[10.], [11.]])
    chosen = torch.tensor([[0., 10., 10., 10.], [2., 11., 11., 11.]])
    torch.testing.assert_close(tasks, model.aux_heads(context, chosen, *aux))
    changed = [replace(r, observation=replace(r.observation, future_ids=(7,), future_slots=(0,)))
               for r in rows]
    _, _, new_tasks = model.loss(changed, t, order, aux=aux)
    torch.testing.assert_close(new_tasks, tasks)
    sum(loss.sum() for loss in tasks).backward()
    assert model.actor.trunk.scale.grad is not None
    assert all(p.grad is None for p in model.critic.parameters())
    assert all(p.grad is None for p in model.actor.policy.parameters())


def fixture(hl_gauss):
    pairs = []
    for i, count in enumerate([1, 3, 2]):
        public = dict(records=[dict(hp=20 - j) for j in range(count)], macro=i == 0, refs={}, mode=1)
        menu = dict(records=[dict(kind=f"play{j}") for j in range(count)],
                    bindings=list(range(count)), refs=[(j, -1) for j in range(count)])
        pairs.append((public, menu))
    vocab = build_vocab(pairs)
    rows = [Decision(Observation(0, 0, i, p, a, (1,), (0,)), j, 0, -.2, .5, terminal=i == 2)
            for i, ((p, a), j) in enumerate(zip(pairs, (0, 2, 1), strict=True))]
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(51)
        model = Learner(partial(collate_public, vocab=vocab),
                        PublicTrunk(len(vocab), 16, 1, 4, 32, mode_emb=True),
                        PublicPolicy(16), ValueBranch(3, 2, 16, hl_gauss=hl_gauss))
        model.aux_heads = AuxHeads(16)
    return model, rows


@pytest.mark.parametrize("hl_gauss", [False, True])
def test_shuffled_ragged_candidates_match_dense_packed_and_flat(hl_gauss):
    model, rows = fixture(hl_gauss)
    encoder = Encoder(model.vocab)
    compact_rows = [replace(r, observation=compact(r.observation, encoder(
        r.observation.public, r.observation.actions))) for r in rows]
    payload = encode(compact_rows, dict(lane=0, manifest="aux", last_version=0))
    packed, _ = decode(payload, 0, 0, "aux")
    flat = FlatBatch([decode_flat(payload, 0, 0, "aux")[0]])
    gpu = GpuGeneration(flat, torch.device("cpu"))
    idx = torch.tensor([2, 0, 1])
    prepared, = prefetch([r.observation for r in packed], torch.tensor([0, 2, 1]),
                         [idx], torch.device("cpu"))
    t = model.targets(rows, behavior_version=0, batch_size=3, gamma=1,
                      combat_lambda=.95, macro_lambda=.95)
    x = labels()[idx]
    aux = (x, len(x) / x[:, ::2].sum(0))
    reference = None
    for data, tensors in [(rows, None), (packed, None), (packed, prepared), (flat, gpu.slice(idx))]:
        checks = []
        ppo, stats = model.loss(data, t, idx, prepared=tensors, checks=checks)
        loss, got, tasks = model.loss(data, t, idx, prepared=tensors, checks=checks, aux=aux)
        assert torch.stack(checks).all()
        torch.testing.assert_close(loss, ppo, atol=0, rtol=0)
        torch.testing.assert_close(stats, got, atol=0, rtol=0)
        # Compare gradients as well as predictions through packed candidate references.
        grads = [torch.autograd.grad(task.mean(), tuple(model.actor.trunk.final_norm.parameters()),
                                     retain_graph=True) for task in tasks]
        assert all(g.norm() > 0 for pair in grads for g in pair)
        if reference is None:
            reference = tasks, grads
        else:
            torch.testing.assert_close((tasks, grads), reference, atol=2e-6, rtol=2e-5)


def test_fully_masked_tasks_give_finite_zero_gradients_and_legacy_ignores_heads():
    model, rows = fixture(True)
    idx = torch.tensor([0, 1, 2])
    t = model.targets(rows, behavior_version=0, batch_size=3, gamma=1,
                      combat_lambda=.95, macro_lambda=.95)
    masked = torch.zeros(3, 12), torch.zeros(6)
    _, _, tasks = model.loss(rows, t, idx, aux=masked)
    for task in tasks:
        assert torch.equal(task, torch.zeros_like(task))
        grads = torch.autograd.grad(task.mean(), tuple(model.actor.trunk.final_norm.parameters()),
                                    retain_graph=True)
        assert all(torch.count_nonzero(g) == 0 for g in grads)
    with torch.no_grad():
        model.aux_heads.boss[-1].weight.fill_(float("nan"))
    assert torch.isfinite(model.loss(rows, t, idx)[0]).all()
    with pytest.raises(ValueError, match="Nonfinite"):
        model.loss(rows, t, idx, aux=masked)
