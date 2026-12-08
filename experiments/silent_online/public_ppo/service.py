from importlib import import_module

import numpy as np
import torch
from numeric import SCHEMA, CHUNK, WIDTH


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        shapes = dict(
            chunk=(CHUNK + 16, WIDTH),
            bias=(WIDTH,),
            state=(WIDTH, WIDTH),
            action=(WIDTH, WIDTH),
            value=(WIDTH,),
            value_bias=(),
        )
        if SCHEMA >= 8:
            from entity import WIDTH as d, VOCAB, FIELDS

            shapes = dict(
                role=(VOCAB, d),
                identity=(VOCAB, d),
                fields=(FIELDS + 3, d),
                query=(d,),
                past=(d, d),
                state=(d, d),
                action=(d, d),
                value=(d,),
                value_bias=(),
            )
        if SCHEMA == 9:
            shapes.update(card=(d, d), target=(d, d))
            for i in range(3):
                shapes.update(
                    {
                        f"qkv{i}": (d, 3 * d),
                        f"out{i}": (d, d),
                        f"up{i}": (d, 2 * d),
                        f"down{i}": (2 * d, d),
                    }
                )
        for k, shape in shapes.items():
            self.register_parameter(k, torch.nn.Parameter(torch.randn(shape) * 0.08))

    def forward(self, *inputs, segment_offsets=False):
        if SCHEMA >= 8:
            ids, x, sizes, links, counts, indexes, prior = inputs[:7]
            emb = torch.nn.functional.embedding
            h = (emb(ids[:, 0], self.role) + emb(ids[:, 1], self.identity) + x @ self.fields).tanh()
            gate = (h @ self.query).tanh().exp()
            # Contiguous ragged reductions avoid contention on long histories.
            boundaries = "offsets" if segment_offsets else "lengths"
            block_segments = {boundaries: sizes}
            doc_segments = {boundaries: counts}
            docs = torch.segment_reduce(h * gate[:, None], "sum", **block_segments)
            mass = torch.segment_reduce(gate, "sum", **block_segments)
            docs = torch.segment_reduce(docs[links], "sum", **doc_segments)
            docs = docs / torch.segment_reduce(mass[links], "sum", **doc_segments)[:, None]
            board = docs[: len(prior)]
            actions = docs[indexes] @ self.action
            if SCHEMA == 9:
                bi, bf, mask, addr = inputs[7:]
                tokens = (
                    emb(bi[..., 0], self.role) + emb(bi[..., 1], self.identity) + bf @ self.fields
                ).tanh()
                norm = torch.nn.functional.layer_norm
                width = tokens.shape[-1]
                for i in range(3):
                    q, k, v = (norm(tokens, (width,)) @ getattr(self, f"qkv{i}")).chunk(3, -1)
                    att = torch.nn.functional.scaled_dot_product_attention(
                        q[:, None], k[:, None], v[:, None], attn_mask=mask[:, None, None, :]
                    )
                    tokens = tokens + att[:, 0] @ getattr(self, f"out{i}")
                    tokens = tokens + (
                        norm(tokens, (width,)) @ getattr(self, f"up{i}")
                    ).relu() @ getattr(self, f"down{i}")
                tokens = norm(tokens, (width,))
                gate = (tokens @ self.query).tanh().exp() * mask
                board = (tokens * gate[..., None]).sum(1) / gate.sum(1, keepdim=True)
                batch = torch.arange(len(prior), device=prior.device)[:, None]
                for j, matrix in enumerate((self.card, self.target)):
                    idx = addr[..., j]
                    actions = actions + (tokens[batch, idx] @ matrix) * (idx >= 0)[..., None]
            ctx = (board @ self.state + docs[len(prior) : 2 * len(prior)] @ self.past).tanh()
            return (actions * ctx[:, None]).sum(-1) + prior, ctx @ self.value + self.value_bias
        x, owners, sizes, indexes, prior = inputs
        hidden = (x @ self.chunk + self.bias).tanh()
        docs = (
            hidden.new_zeros((len(sizes), hidden.shape[1])).index_add_(0, owners, hidden)
            / sizes[:, None]
        )
        ctx = (docs[: len(prior)] @ self.state).tanh()
        logits = ((docs[indexes] @ self.action) * ctx[:, None]).sum(-1) + prior
        return logits, ctx @ self.value + self.value_bias


if SCHEMA == 13:
    from schema13_torch import Net13 as Net
elif SCHEMA == 12:
    from schema12_torch import Net12

    Net = Net12
elif SCHEMA == 11:
    from schema11_torch import Net11

    Net = Net11
elif SCHEMA == 10:
    from schema10_torch import Net10

    Net = Net10


def weights(net):
    result = dict(
        schema=np.array(SCHEMA), **{k: p.detach().cpu().numpy() for k, p in net.named_parameters()}
    )
    if SCHEMA >= 10:
        model = import_module(f"schema{SCHEMA}_model")
        result.update(model.metadata(net.width, net.heads, net.layers))
    return result


def load(net, w):
    if int(w.get("schema", 0)) != SCHEMA:
        raise ValueError("Legacy checkpoint requires the frozen v1 actor")
    if SCHEMA >= 10:
        model = import_module(f"schema{SCHEMA}_model")
        if (model.checkpoint_configuration(w) != (net.width, net.heads)
                or int(w.get("layers", model.DEFAULT_LAYERS)) != net.layers):
            raise ValueError(f"Incompatible schema {SCHEMA} architecture")
        if SCHEMA >= 11:
            w = model.load_weights(w)
        net.load_state_dict({k: torch.from_numpy(w[k]) for k in net.state_dict()})
    else:
        net.load_state_dict({k: torch.from_numpy(w[k]) for k in w if k != "schema"})

