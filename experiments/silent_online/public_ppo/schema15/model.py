"""Owner-at-a-time CPU reference. Only the actor consumes public record trees."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

if "." in __package__:
    from ..schema14_aux_heads import AuxHeads
    from ..schema14_aux_weights import WeightController
    from ..schema14_heads import TrainingValue
else:
    from schema14_aux_heads import AuxHeads
    from schema14_aux_weights import WeightController
    from schema14_heads import TrainingValue

from .manifest import VOCAB_SIZE, ID_DIM
from .projection import Decision
from .staging import scatter, stage

SHAPES = ((4, 256, 512), (4, 256, 768), (6, 256, 512))
TILE = 64


class _OnlineAttention(torch.autograd.Function):
    """Streaming softmax and recomputed tile gradients. Inputs [head, length, 64]."""

    @staticmethod
    def forward(ctx, q, k, v):
        output = torch.empty_like(q)
        stats = q.new_empty((*q.shape[:2], 1))
        for i, query in enumerate(q.split(TILE, 1)):
            span = slice(i * TILE, (i + 1) * TILE)
            maximum = torch.full_like(query[..., :1], -math.inf)
            total = torch.zeros_like(maximum)
            acc = torch.zeros_like(query)
            for key, value in zip(k.split(TILE, 1), v.split(TILE, 1)):
                scores = torch.bmm(query, key.transpose(1, 2)) * 0.125
                new_max = torch.maximum(maximum, scores.amax(-1, keepdim=True))
                adjust = (maximum - new_max).exp()
                weights = (scores - new_max).exp()
                total = total * adjust + weights.sum(-1, keepdim=True)
                acc = acc * adjust + torch.bmm(weights, value)
                maximum = new_max
            output[:, span] = acc / total
            stats[:, span] = maximum + total.log()
        ctx.save_for_backward(q, k, v, output, stats)
        return output

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, stats = ctx.saved_tensors
        dq, dk, dv = map(torch.zeros_like, (q, k, v))
        for i, query in enumerate(q.split(TILE, 1)):
            rows = slice(i * TILE, (i + 1) * TILE)
            g = grad[:, rows]
            delta = (g * out[:, rows]).sum(-1, keepdim=True)
            for j, (key, value) in enumerate(zip(k.split(TILE, 1), v.split(TILE, 1))):
                cols = slice(j * TILE, (j + 1) * TILE)
                p = (torch.bmm(query, key.transpose(1, 2)) * 0.125 - stats[:, rows]).exp()
                ds = p * (torch.bmm(g, value.transpose(1, 2)) - delta) * 0.125
                dq[:, rows] += torch.bmm(ds, key)
                dk[:, cols] += torch.bmm(ds.transpose(1, 2), query)
                dv[:, cols] += torch.bmm(p.transpose(1, 2), g)
        return dq, dk, dv


def attention(q, k, v):
    if (
        q.ndim != 2
        or k.ndim != 2
        or not len(k)
        or not len(q)
        or k.shape != v.shape
        or q.size(1) != k.size(1)
        or q.size(1) % 64
        or any(x.dtype != torch.float32 for x in (q, k, v))
    ):
        raise ValueError("Expected FP32 whole attention heads and nonempty spans")

    def heads(x):
        return x.reshape(len(x), -1, 64).transpose(0, 1)

    return _OnlineAttention.apply(heads(q), heads(k), heads(v)).transpose(0, 1).reshape_as(q)


class OperandLinear(nn.Linear):
    """Only allowlisted layers use BF16-rounded operands, FP32 accumulation and bias."""

    bf16 = False

    def forward(self, x):
        if not self.bf16:
            return super().forward(x)
        return F.linear(x.bfloat16().float(), self.weight.bfloat16().float(), self.bias)


class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qkv = OperandLinear(d, 3 * d)
        self.proj = OperandLinear(d, d)

    def forward(self, x):
        return self.proj(attention(*self.qkv(x).chunk(3, -1)))


class Block(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = Attention(d)
        self.norm2 = nn.LayerNorm(d)
        self.fc1 = OperandLinear(d, f)
        self.fc2 = OperandLinear(f, d)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


def scorer(d):
    return nn.Sequential(OperandLinear(4 * d, d), nn.GELU(), nn.Linear(d, 1))


@dataclass
class Policy:
    logits: torch.Tensor
    context: torch.Tensor
    features: torch.Tensor

    @property
    def probabilities(self):
        return self.logits.softmax(-1)


class Actor(nn.Module):
    def __init__(self, shape=SHAPES[0], *, bf16=False):
        super().__init__()
        if shape not in SHAPES:
            raise ValueError("Unsupported CPU control")
        layers, d, f = shape
        self.embedding = nn.Embedding(VOCAB_SIZE, ID_DIM, padding_idx=0)
        self.id_proj = nn.Linear(ID_DIM, d)
        self.num_proj = nn.Linear(128, d)
        self.static_proj = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, d))
        self.fuse_norm = nn.LayerNorm(d)
        self.history = nn.Linear(d, d)
        self.cls = nn.Parameter(torch.randn(1, d) * 0.02)
        self.mode = nn.Embedding(2, d)
        nn.init.zeros_(self.mode.weight)
        self.blocks = nn.ModuleList(Block(d, f) for _ in range(layers))
        self.final_norm = nn.LayerNorm(d)
        self.query = OperandLinear(4 * d, d)
        self.kv = OperandLinear(d, 2 * d)
        self.read = OperandLinear(d, d)
        self.sibling_norm = nn.LayerNorm(d)
        self.sibling = Attention(d)
        self.post_norm = nn.LayerNorm(d)
        self.combat = scorer(d)
        self.macro = scorer(d)
        for layer in self.modules():
            if isinstance(layer, OperandLinear):
                layer.bf16 = bf16

    def _base(self, rows):
        width = max(len(r.tags) for r in rows)
        tags = torch.tensor([r.tags + (0,) * (width - len(r.tags)) for r in rows])
        dense = scatter(stage(r.live for r in rows))
        x = self.id_proj(self.embedding(tags).sum(1)) + self.num_proj(
            torch.tensor(dense, dtype=torch.float32)
        )
        unique = {}
        positions = []
        gather = []
        for i, row in enumerate(rows):
            if row.prior is not None:
                positions.append(i)
                gather.append(unique.setdefault(row.prior, len(unique)))
        if unique:
            frozen = torch.tensor([p.row for p in unique], dtype=torch.float32)
            x = x.index_add(0, torch.tensor(positions), self.static_proj(frozen)[gather])
        return x

    def fuse(self, decision: Decision):
        """Fuse each semantic group separately. Extras always have unit weight."""
        decision.validate()
        roots = decision.board + decision.menu
        rows = []
        links = []

        def visit(row, depth, enemy):
            i = len(rows)
            rows.append(row)
            counts = Counter((c.role, c.relation) for c in row.children if not c.extra)
            edges = []
            links.append((depth, enemy, edges))
            for child in row.children:
                weight = 1.0 if child.extra else 1 / math.sqrt(counts[child.role, child.relation])
                edges.append((visit(child, depth + 1, enemy), weight))
            return i

        root_ids = [visit(row, 0, row.role == "enemy") for row in roots]
        base = self._base(rows)
        fused = {}
        for enemy in (True, False):
            for depth in (2, 1, 0):
                ids = [
                    i
                    for i, (level, first, _) in enumerate(links)
                    if level == depth and first == enemy
                ]
                if not ids:
                    continue
                x = base[ids]
                owners = []
                contributions = []
                for owner, i in enumerate(ids):
                    if rows[i].target is not None:
                        owners.append(owner)
                        contributions.append(fused[root_ids[rows[i].target]])
                    for j, weight in links[i][2]:
                        owners.append(owner)
                        contributions.append(F.gelu(fused[j]) * weight)
                if contributions:
                    x = x.index_add(0, torch.tensor(owners), torch.stack(contributions))
                fused.update(zip(ids, self.fuse_norm(x).unbind()))
        return torch.stack([fused[i] for i in root_ids])

    def forward(self, decision: Decision):
        with torch.autocast("cpu", enabled=False):
            return self._forward(decision)

    def _forward(self, decision):
        x = self.fuse(decision)
        actions = x[len(decision.board) :]
        history = ("history", "past_enemy")
        normal = [i for i, r in enumerate(decision.board) if r.role not in history]
        positions = {j: i + 1 for i, j in enumerate(normal)}
        board = [self.cls, x[normal]]
        for role in history:
            ids = [i for i, row in enumerate(decision.board) if row.role == role]
            if ids:
                ages = torch.tensor(
                    [abs(decision.board[i].fields["age"]) for i in ids], dtype=torch.float32
                )
                if (ages <= 0).any():
                    raise ValueError("Invalid history age")
                weights = (ages * len(ids)).rsqrt()
                board.append((F.gelu(self.history(x[ids])) * weights[:, None]).sum(0, keepdim=True))
        board = torch.cat(board)
        for block in self.blocks:
            board = block(board)
        board = self.final_norm(board)
        context = board[0] + self.mode.weight[decision.mode]
        refs = torch.tensor(
            [[positions[j] if j >= 0 else 0 for j in pair] for pair in decision.refs]
        )
        aligned = board[refs].masked_fill((refs == 0).unsqueeze(-1), 0).flatten(1)
        tail = torch.cat((aligned, context.expand(len(actions), -1)), 1)
        q = self.query(torch.cat((actions, tail), 1))
        k, v = self.kv(board[1:]).chunk(2, -1)
        b = actions + self.read(attention(q, k, v))
        action1 = self.post_norm(b + self.sibling(self.sibling_norm(b)))
        features = torch.cat((action1, tail), 1)
        head = self.macro if decision.macro else self.combat
        logits = head(features).squeeze(-1) + torch.tensor(decision.event_bias, dtype=torch.float32)
        return Policy(logits, context, features)


class Critic(TrainingValue):
    """Shared private codec, three explicit HL-Gauss heads, no private actor path."""

    def __init__(self):
        super().__init__(168, 1152, 256)
        self.value_combat = self.value_mlp
        self.value_macro = self.value_mlp_m
        del self.value_mlp, self.value_mlp_m
        self.value_combat[2] = nn.Linear(512, 56)
        self.value_macro[2] = nn.Linear(512, 56)
        self.continuation_combat = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 56))
        self.register_buffer("centers", -4 + (torch.arange(56) + 0.5) * 0.25)

    def labels(self, targets):
        cdf = torch.special.ndtr((self.centers[:-1] + 0.125 - targets[:, None]) / 0.1875)
        return torch.diff(
            cdf, prepend=torch.zeros_like(cdf[:, :1]), append=torch.ones_like(cdf[:, :1])
        )

    def expectation(self, logits):
        return logits.softmax(-1) @ self.centers

    def pool(self, ids, slots):
        if (
            ids.ndim != 2
            or slots.shape != ids.shape
            or ids.dtype != torch.long
            or slots.dtype != torch.long
        ):
            raise ValueError("Invalid private records")
        keep = (ids != 0).unsqueeze(-1)
        features = torch.cat((self.fut_emb(ids), self.fut_slot(slots)), -1)
        return (F.gelu(self.fut_in(features)) * keep).sum(1) / keep.sum(1).clamp_min(1)

    def forward(self, context, macro, pooled=None):
        private = torch.zeros_like(context) if pooled is None else self.fut_out(pooled)
        x = torch.cat((context, private), -1)
        if macro.dtype != torch.bool or macro.shape != (len(context),):
            raise ValueError("Invalid domains")
        value = x.new_zeros((len(x), 56))
        continuation = torch.zeros_like(value)
        if macro.any():
            value[macro] = self.value_macro(x[macro])
        if (~macro).any():
            value[~macro] = self.value_combat(x[~macro])
            continuation[~macro] = self.continuation_combat(x[~macro])
        return value, continuation


class Model(nn.Module):
    def __init__(self, shape=SHAPES[0], *, bf16=False):
        super().__init__()
        self.actor = Actor(shape, bf16=bf16)
        self.critic = Critic()
        self.aux_heads = AuxHeads(256)

    def forward(self, decisions, *, private=None):
        decisions = tuple(decisions)
        if not decisions:
            raise ValueError("Empty decision slice")
        policies = tuple(self.actor(d) for d in decisions)
        contexts = torch.stack([p.context for p in policies])
        domain = torch.tensor([d.macro for d in decisions], dtype=torch.bool)
        pooled = None if private is None else self.critic.pool(*private)
        return policies, self.critic(contexts, domain, pooled)

    def auxiliary(self, policies, choices, targets, scale):
        return self.aux_heads(
            torch.stack([p.context for p in policies]),
            torch.stack([p.features[i] for p, i in zip(policies, choices, strict=True)]),
            targets,
            scale,
        )


class AuxController:
    """Checkpoint the completed policy clock separately from the unscaled probes."""

    def __init__(self, seed):
        self.control = WeightController(seed)
        self.completed = 0

    def begin_update(self):
        self.control.begin_update()

    def combine(self, ppo, tasks, params):
        total = self.control.combine(ppo, tasks, params)
        return torch.lerp(ppo, total, min(1.0, (self.completed + 1) / 64))

    def end_update(self):
        metrics = self.control.end_update()
        self.completed += 1
        return metrics

    def state_dict(self):
        return dict(completed=self.completed, controller=self.control.state_dict())

    def load_state_dict(self, state):
        n = state["completed"]
        if type(n) is not int or n < 0 or n > state["controller"]["microbatches"]:
            raise ValueError("Invalid policy clock")
        self.control.load_state_dict(state["controller"])
        self.completed = n
