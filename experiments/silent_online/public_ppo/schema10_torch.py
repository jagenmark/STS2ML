"""ROCm learner architecture and checkpointable EMA for schema 10."""

from operator import matmul

import torch
import torch.nn.functional as F

from schema10_model import DEFAULT_LAYERS, configuration, shapes


def bf16_matmul(left, right):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        product = left @ right
    return product.float()


class Net10(torch.nn.Module):
    def __init__(self, width=None, heads=None, *, layers=DEFAULT_LAYERS):
        super().__init__()
        self.width, self.heads = configuration(width, heads)
        self.layers = layers
        for key, shape in shapes(self.width, layers).items():
            if "_scale" in key:
                weights = torch.ones(shape)
            elif "bias" in key or key == "policy_offset":
                weights = torch.zeros(shape)
            else:
                weights = torch.randn(shape) * 0.08
            self.register_parameter(key, torch.nn.Parameter(weights))

    def forward(self, *inputs, all_values=False, bf16=False):
        (bi, bf, bg, b_index, b_mask, hi, hf, h_mask, ci, cf, cg, refs, c_index,
         valid, combat, prior) = inputs
        dense = bf16_matmul if bf16 else matmul

        def embed(ids, x):
            return (F.embedding(ids[..., 0], self.role) + F.embedding(ids[..., 1], self.identity)
                    + dense(x, self.fields)).tanh()

        def pool(h, segments):
            root = h[segments[:-1]]
            sums = torch.segment_reduce(h, "sum", offsets=segments)
            return root + (sums - root) / (segments.diff() - 1).clamp_min(1)[:, None]

        tokens = pool(embed(bi, bf), bg)[b_index]
        width, heads = self.width, self.heads
        batch, length, _ = tokens.shape
        for i in range(self.layers):
            x = F.layer_norm(tokens, (width,), getattr(self, f"attention_scale{i}"),
                             getattr(self, f"attention_bias{i}"))
            qkv = dense(x, getattr(self, f"qkv{i}")).view(batch, length, 3, heads, width // heads)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            with torch.amp.autocast("cuda", enabled=False):
                attn = F.scaled_dot_product_attention(q.float(), k.float(), v.float(),
                                                      attn_mask=b_mask[:, None, None, :])
            tokens = tokens + dense(attn.transpose(1, 2).reshape(tokens.shape), getattr(self, f"out{i}"))
            x = F.layer_norm(tokens, (width,), getattr(self, f"mlp_scale{i}"),
                             getattr(self, f"mlp_bias{i}"))
            tokens = tokens + dense(dense(x, getattr(self, f"up{i}")).relu(), getattr(self, f"down{i}"))
        tokens = F.layer_norm(tokens, (width,), self.final_scale, self.final_bias)
        gate = (tokens @ self.query).tanh().exp() * b_mask
        board = (tokens * gate[..., None]).sum(1) / gate.sum(1, keepdim=True)
        history = (embed(hi, hf) * h_mask[..., None]).sum(1) / h_mask.sum(1, keepdim=True).clamp_min(1)
        ctx = (dense(board, self.state) + dense(history, self.past)).tanh()
        owner, card, target = refs.unbind(1)
        candidate = pool(embed(ci, cf), cg)
        x = torch.cat((candidate, tokens[owner, card.clamp_min(0)] * (card >= 0)[:, None],
                       tokens[owner, target.clamp_min(0)] * (target >= 0)[:, None], ctx[owner]), 1)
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

    @torch.no_grad()
    def update(self):
        torch._foreach_lerp_(list(self.shadow.values()), list(self.parameters.values()), 1 - self.decay)
        self.steps += 1

    def export(self):
        import numpy as np

        return dict(ema_steps=np.array(self.steps),
                    **{f"ema__{name}": t.cpu().numpy() for name, t in self.shadow.items()})

    def distance(self):
        with torch.no_grad():
            return float(torch.stack([(self.shadow[n] - p).square().sum()
                                      for n, p in self.parameters.items()]).sum().sqrt())
