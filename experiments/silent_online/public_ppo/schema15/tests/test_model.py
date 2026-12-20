from copy import deepcopy
from dataclasses import replace
from itertools import combinations, islice
from types import SimpleNamespace
import math

import pytest
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from ..model import Actor, AuxController, Model, OperandLinear, SHAPES, TILE, attention
from ..projection import Decision, project, record
from .fixtures import commands, event, fight, macro_states, selector, view


@pytest.fixture(scope="module", autouse=True)
def cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(515)
        yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def actor():
    return Actor().eval()


@pytest.mark.parametrize(
    "shape,encoder,actor_n,total",
    [
        (SHAPES[0], 2108416, 3786626, 4947060),
        (SHAPES[1], 2633728, 4311938, 5472372),
        (SHAPES[2], 3162624, 4840834, 6001268),
    ],
)
def test_exact_ledger(shape, encoder, actor_n, total):
    model = Model(shape, bf16=True)

    def count(m):
        return sum(p.numel() for p in m.parameters())

    assert (
        count(model.actor.blocks),
        count(model.actor),
        count(model.critic),
        count(model.aux_heads),
        count(model),
    ) == (encoder, actor_n, 1012136, 148298, total)
    expected = {"query", "kv", "read", "sibling.qkv", "sibling.proj", "combat.0", "macro.0"}
    expected.update(
        f"blocks.{i}.{n}" for i in range(shape[0]) for n in ("attn.qkv", "attn.proj", "fc1", "fc2")
    )
    assert {
        k for k, m in model.actor.named_modules() if isinstance(m, OperandLinear) and m.bf16
    } == expected
    d = view(fight())
    result = model.actor(d)
    assert result.logits.dtype == torch.float32 and torch.isfinite(result.logits).all()
    result.logits.sum().backward()
    assert model.actor.macro[0].weight.grad is None
    for layer in (
        model.actor.static_proj[0],
        model.actor.num_proj,
        model.actor.embedding,
        model.actor.sibling.qkv,
    ):
        assert layer.weight.grad.abs().max() > 0


def permute(d):
    # Reverse all storage orders, preserving semantic ranks and original references.
    def remap(i):
        return len(d.board) - 1 - i if i >= 0 else -1

    def reverse(row):
        return replace(
            row,
            target=remap(row.target) if row.target is not None else None,
            children=tuple(reverse(c) for c in reversed(row.children)),
        )

    return replace(
        d,
        board=tuple(reverse(c) for c in reversed(d.board)),
        menu=tuple(reverse(c) for c in reversed(d.menu)),
        bindings=d.bindings[::-1],
        refs=tuple((remap(i), remap(j)) for i, j in reversed(d.refs)),
        event_bias=d.event_bias[::-1],
    )


@torch.no_grad()
def test_calc_projection_actor(actor):
    from .test_combat import foe, state

    boss = state(dict(foe(1, 80, 10, 2), id="MONSTER.AEONGLASS"))
    for raw in [boss, fight(), event(), selector(), *macro_states()]:
        decision = view(raw, calculate=True)
        expected = actor(decision).logits
        assert torch.isfinite(expected).all()
        torch.testing.assert_close(
            actor(permute(decision)).logits.flip(0), expected, atol=2e-6, rtol=1e-5
        )


@torch.no_grad()
def test_permutations_singleton_mode_and_bias(actor):
    for state in [fight(), *macro_states()]:
        d = view(state)
        plain = actor(d)
        bias = torch.linspace(-0.5, 0.5, len(d.menu))
        d = replace(d, event_bias=tuple(bias.tolist()))
        torch.testing.assert_close(actor(d).logits, plain.logits + bias, atol=0, rtol=0)
        torch.testing.assert_close(
            actor(permute(d)).logits.flip(0), plain.logits + bias, atol=2e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            actor(replace(d, mode=0)).logits, plain.logits + bias, atol=0, rtol=0
        )
        assert not plain.features[:, 256:512][
            [i for i, pair in enumerate(d.refs) if pair[0] < 0]
        ].count_nonzero()
    forced = view(dict(decision="combat_play", hand=[], enemies=[], player={}))
    assert actor(forced).probabilities.item() == 1.0


@torch.no_grad()
def test_private_edits_and_reordered_decoded_inputs(actor):
    state = fight()
    menu = commands(state)
    baseline = project(state, menu)
    s = deepcopy(state)
    s.update(seed=123, private={"hidden": 10}, future_ids=[4], hidden_draw_order=[12])
    s["player_powers"].append(dict(visible=False, id="POWER.HIDDEN"))
    s["hand"][0]["instance_id"] = 991
    s["hand"][0]["stats"]["rng"] = 234
    assert project(s, menu) == baseline
    for key in ("hand", "enemies", "draw_pile", "player_powers"):
        s[key].reverse()
    for key in ("relics", "deck", "potions"):
        s["player"][key].reverse()
    torch.testing.assert_close(
        actor(project(s, menu[::-1])).logits.flip(0), actor(baseline).logits, atol=2e-6, rtol=1e-5
    )


@torch.no_grad()
def test_nonlinear_binding_swaps(actor):
    for role, original in [("context", fight()), ("option", event()), ("hand", fight())]:
        changed = deepcopy(original)
        if role == "context":
            ctx = changed["context"]
            ctx["boss"]["id"], ctx["second_boss_id"] = ctx["second_boss_id"], ctx["boss"]["id"]
        elif role == "option":
            values = changed["options"][0]["vars"]
            a, b = values
            values[a], values[b] = values[b], values[a]
        else:
            a, b = changed["hand"][0]["damage_by_target"]
            a["damage"], b["damage"] = b["damage"], a["damage"]
        d = view(original)
        i = next(i for i, row in enumerate(d.board) if row.role == role)
        base = actor.fuse(d)[i]
        assert (actor.fuse(view(changed))[i] - base).abs().max() > 1e-5
        torch.testing.assert_close(
            actor.fuse(permute(d))[len(d.board) - i - 1], base, atol=2e-6, rtol=1e-5
        )


@torch.no_grad()
def test_pool_groups_and_extras(actor):
    a = record("binding", relation="source")
    b = record("binding", relation="target")
    root = record("context", {"calc.hp_loss": 2}, children=[a, a, b])
    d = replace(view(dict(decision="combat_play", hand=[], enemies=[], player={})), board=(root,))
    parent, u, v, w, page = actor._base([root, *root.children])

    def g(x):
        return F.gelu(actor.fuse_norm(x))

    expected = actor.fuse_norm(parent + (g(u) + g(v)) / math.sqrt(2) + g(w) + g(page))
    torch.testing.assert_close(actor.fuse(d)[0], expected)


def test_tiled_forward_backward_parity():
    inputs = [torch.randn(93, 256, requires_grad=True) for _ in range(3)]

    def heads(x):
        return x.reshape(-1, 4, 64).transpose(0, 1)

    q, k, v = map(heads, inputs)
    ref = ((q @ k.transpose(1, 2) / 8).softmax(-1) @ v).transpose(0, 1).reshape(-1, 256)
    out = attention(*inputs)
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-5)
    grad = torch.randn_like(out)
    for a, b in zip(torch.autograd.grad(out, inputs, grad), torch.autograd.grad(ref, inputs, grad)):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)


class ScratchGuard(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.tiles = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (tuple, list)) else [out]:
            if not isinstance(t, torch.Tensor):
                continue
            if t.ndim >= 3 and t.shape[0] == 4:
                assert min(t.shape[-2:]) <= TILE
            if func == torch.ops.aten.bmm.default:
                self.tiles += 1
                assert max(t.shape[-2:]) <= TILE
        return out


def test_flat_pair_boundary():
    # 46 choose 2 exceeds the threshold. Construct a synthetic boundary menu
    # directly, leaving production legality and the sequential switch untouched.
    base = view(selector(2))
    board = base.board[:2] + tuple(
        record("selectable", {"upgrades": i}, identity="CARD.DINGY_DAGGER") for i in range(46)
    )
    pairs = tuple(islice(combinations(range(46), 2), 1024))
    commands = tuple(
        SimpleNamespace(kind="select_cards", args={"indices": f"{a},{b}"}) for a, b in pairs
    )
    row = record("select_cards", categories=[("selection_purpose", "duplicate")])
    d = Decision(
        board, (row,) * 1024, tuple((a + 2, b + 2) for a, b in pairs), commands, True, (0.0,) * 1024
    )
    actor = Actor()
    with ScratchGuard() as guard:
        result = actor(d)
        assert result.logits.shape == (1024,) and torch.isfinite(result.logits).all()
        result.logits.square().mean().backward()
    assert guard.tiles >= (1024 // TILE) ** 2
    assert torch.isfinite(actor.sibling.qkv.weight.grad).all()


def test_critic_gradients_and_cross_owner_isolation():
    model = Model()
    rows = [view(fight()), view(event())]
    ids = torch.tensor([[1, 2, 0], [4, 5, 8]])
    slots = torch.tensor([[3, 8, 0], [4, 5, 9]])
    critic = model.critic
    macro = torch.tensor([False, True])
    ctx = torch.randn(2, 256)
    with torch.no_grad():
        assert not critic.fut_out.weight.count_nonzero()
        public = critic(ctx, macro)
    opt = torch.optim.SGD(critic.parameters(), lr=0.01)
    for step in (1, 2):
        opt.zero_grad()
        pooled = critic.pool(ids, slots)
        pooled.retain_grad()
        z, c = critic(ctx, macro, pooled)
        assert z.shape == c.shape == (2, 56) and not c[1].count_nonzero()
        if step == 1:
            assert torch.equal(z, public[0])
        t = critic.labels(torch.tensor([2.0, -1.0]))
        torch.testing.assert_close(t.sum(-1), torch.ones(2))
        loss = -(z.log_softmax(-1) * t).sum() - (c[:1].log_softmax(-1) * t[:1]).sum()
        loss.backward()
        assert critic.fut_out.weight.grad.count_nonzero()
        assert bool(pooled.grad.count_nonzero()) == (step == 2)
        assert bool(critic.fut_emb.weight.grad.count_nonzero()) == (step == 2)
        opt.step()
    with torch.no_grad():
        p, a = model(rows, private=(ids, slots))
        q, b = model(rows, private=(ids + 1, slots))
        assert not torch.equal(a[0], b[0])
        assert all(torch.equal(x.logits, y.logits) for x, y in zip(p, q))
        assert torch.equal(p[0].logits, model([rows[0], view(selector())])[0][0].logits)
        losses = model.auxiliary(p, [0, 1], torch.ones(2, 12), torch.ones(6))
        assert len(losses) == 3 and all(torch.isfinite(x).all() for x in losses)


def test_multiplicative_controller_restart():
    def update(c):
        c.begin_update()
        p = torch.ones(2, requires_grad=True)
        for _ in range(32):
            result = c.combine(p, (p * 2, p * 0.5, p * -0.5), [p])
        metrics = c.end_update()
        return result.detach(), metrics

    c = AuxController(17)
    assert c.control.weights == (0.01,) * 3
    x, m = update(c)
    torch.testing.assert_close(x, torch.full_like(x, 1 + 0.02 / 64))
    assert m["aux_2_ppo_norm"] * 2 == m["aux_2_grad_norm"]
    assert c.control.weights[0] == 0.0125
    clone = AuxController(17)
    clone.load_state_dict(c.state_dict())
    a, ma = update(c)
    b, mb = update(clone)
    assert torch.equal(a, b) and ma == mb and c.state_dict() == clone.state_dict()
