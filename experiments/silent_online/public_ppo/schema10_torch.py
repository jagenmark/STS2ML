"""ROCm learner architecture and checkpointable EMA for schema 10."""

from operator import matmul

import torch
import torch.nn.functional as F

from schema10_model import DEFAULT_LAYERS, configuration, shapes


def bf16_matmul(left, right):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        product = left @ right
    return product.float()


class PackedAttention(torch.autograd.Function):
    """Use ROCm's FP32 SDPA kernel with the lengths of the unpadded boards."""

    @staticmethod
    def forward(ctx, qkv, offsets, length):
        q, k, v = qkv.unbind(2)
        out, lse, seed, philox_offset, _, _ = torch.ops.aten._efficient_attention_forward(
            q, k, v, None, offsets, offsets, length, length, 0.0, 0, True
        )
        ctx.save_for_backward(q, k, v, offsets, out, lse, seed, philox_offset)
        ctx.length = length
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, offsets, out, lse, seed, philox_offset = ctx.saved_tensors
        dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(), q, k, v, None, out, offsets, offsets, ctx.length, ctx.length,
            lse, 0.0, seed, philox_offset, 0, False
        )
        return torch.stack((dq, dk, dv), dim=2), None, None


class Net10(torch.nn.Module):
    def __init__(self, width=None, heads=None, *, layers=DEFAULT_LAYERS):
        self._initialize(*configuration(width, heads), layers, shapes)

    def _initialize(self, width, heads, layers, shapes):
        super().__init__()
        self.width, self.heads = width, heads
        self.layers = layers
        for key, shape in shapes(self.width, layers).items():
            if "_scale" in key:
                weights = torch.ones(shape)
            elif "bias" in key or key == "policy_offset":
                weights = torch.zeros(shape)
            else:
                weights = torch.randn(shape) * 0.08
            self.register_parameter(key, torch.nn.Parameter(weights))

    def board_tokens(self, embedded, groups, pool, plan):
        return pool(embedded, groups)

    def forward(self, bi, bf, bg, b_index, b_mask, hi, hf, h_mask, ci, cf, cg, refs, c_index,
                valid, combat, prior, board_offsets=None, *, all_values=False, bf16=False, board_plan=()):
        packed = board_offsets is not None
        dense = bf16_matmul if bf16 else matmul

        def embed(ids, x):
            return (F.embedding(ids[..., 0], self.role) + F.embedding(ids[..., 1], self.identity)
                    + dense(x, self.fields)).tanh()

        def pool(h, segments):
            root = h[segments[:-1]]
            sums = torch.segment_reduce(h, "sum", offsets=segments)
            return root + (sums - root) / (segments.diff() - 1).clamp_min(1)[:, None]

        tokens = self.board_tokens(embed(bi, bf), bg, pool, board_plan)
        if not packed:
            tokens = tokens[b_index]
        width, heads = self.width, self.heads
        batch, length = b_index.shape
        for i in range(self.layers):
            x = F.layer_norm(tokens, (width,), getattr(self, f"attention_scale{i}"),
                             getattr(self, f"attention_bias{i}"))
            qkv = dense(x, getattr(self, f"qkv{i}"))
            if packed:
                attn = PackedAttention.apply(qkv.view(1, -1, 3, heads, width // heads),
                                             board_offsets, length).view_as(tokens)
            else:
                qkv = qkv.view(batch, length, 3, heads, width // heads)
                q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
                with torch.amp.autocast("cuda", enabled=False):
                    attn = F.scaled_dot_product_attention(q.float(), k.float(), v.float(),
                                                          attn_mask=b_mask[:, None, None, :])
                attn = attn.transpose(1, 2).reshape(tokens.shape)
            out = getattr(self, f"out{i}")
            tokens = torch.addmm(tokens, attn, out) if packed else tokens + dense(attn, out)
            x = F.layer_norm(tokens, (width,), getattr(self, f"mlp_scale{i}"),
                             getattr(self, f"mlp_bias{i}"))
            hidden = dense(x, getattr(self, f"up{i}")).relu()
            down = getattr(self, f"down{i}")
            tokens = torch.addmm(tokens, hidden, down) if packed else tokens + dense(hidden, down)
        tokens = F.layer_norm(tokens, (width,), self.final_scale, self.final_bias)
        if packed:
            gate = (tokens @ self.query).tanh().exp()[:, None]
            totals = torch.segment_reduce(torch.cat((tokens * gate, gate), 1), "sum", offsets=board_offsets)
            board = totals[:, :-1] / totals[:, -1:]
        else:
            gate = (tokens @ self.query).tanh().exp() * b_mask
            board = (tokens * gate[..., None]).sum(1) / gate.sum(1, keepdim=True)
        history = (embed(hi, hf) * h_mask[..., None]).sum(1) / h_mask.sum(1, keepdim=True).clamp_min(1)
        ctx = (dense(board, self.state) + dense(history, self.past)).tanh()
        owner, card, target = refs.unbind(1)
        candidate = pool(embed(ci, cf), cg)
        if packed:
            start = board_offsets[owner]
            linked_card = tokens.index_select(0, start + card.clamp_min(0))
            linked_target = tokens.index_select(0, start + target.clamp_min(0))
        else:
            linked_card = tokens[owner, card.clamp_min(0)]
            linked_target = tokens[owner, target.clamp_min(0)]
        x = torch.cat((candidate, linked_card * (card >= 0)[:, None],
                       linked_target * (target >= 0)[:, None], ctx[owner]), 1)
        hidden = (dense(x, self.policy_in) + self.policy_bias[:, None]).relu()
        scores = (hidden * self.policy_out[:, None]).sum(-1) + self.policy_offset[:, None]
        scores = torch.where(combat[owner], scores[1], scores[0])
        logits = torch.where(valid, scores[c_index] + prior, prior)
        values = ctx @ self.value.T + self.value_bias
        value = torch.where(combat, values[:, 1], values[:, 0])
        return (logits, value, values[:, 0]) if all_values else (logits, value)


class EMA:
    decay = 0.999

    def __init__(self, net, checkpoint=None):
        self.parameters = dict(net.named_parameters())
        self.steps = 0 if checkpoint is None else int(checkpoint["ema_steps"])
        self.shadow = {}
        for name, p in self.parameters.items():
            value = (p.detach() if checkpoint is None
                     else torch.as_tensor(checkpoint[f"ema__{name}"], device=p.device, dtype=p.dtype))
            if value.shape != p.shape:
                raise ValueError(f"Incompatible EMA tensor {name}")
            self.shadow[name] = value.clone()
        self._parameters = tuple(self.parameters.values())
        self._shadow = tuple(self.shadow.values())

    @torch.no_grad()
    def update(self):
        torch._foreach_lerp_(self._shadow, self._parameters, 1 - self.decay)
        self.steps += 1

    def export(self):
        import numpy as np

        return dict(ema_steps=np.array(self.steps),
                    **{f"ema__{name}": t.cpu().numpy() for name, t in self.shadow.items()})

    @torch.no_grad()
    def export_pair(self, net):
        """Copy the raw and EMA weights to the host in one transfer."""
        import numpy as np

        raw = dict(net.named_parameters())
        tensors = (*raw.values(), *self._shadow)
        data = torch.cat([t.flatten() for t in tensors]).cpu().numpy()
        sizes = np.cumsum([t.numel() for t in tensors[:-1]])
        arrays = [a.reshape(t.shape) for a, t in zip(np.split(data, sizes), tensors, strict=True)]
        return (dict(zip(raw, arrays[:len(raw)], strict=True)),
                dict(ema_steps=np.array(self.steps), **{
                    f"ema__{name}": a for name, a in zip(self.shadow, arrays[len(raw):], strict=True)
                }))

    def distance(self):
        with torch.no_grad():
            if self._shadow[0].is_cuda:
                delta = torch._foreach_sub(self._shadow, self._parameters)
                torch._foreach_mul_(delta, delta)
                return float(torch.stack([t.sum() for t in delta]).sum().sqrt())
            return float(torch.stack([(self.shadow[n] - p).square().sum()
                                      for n, p in self.parameters.items()]).sum().sqrt())
