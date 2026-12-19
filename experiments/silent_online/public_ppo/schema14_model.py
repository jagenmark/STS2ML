"""Schema 14 differentiable public reference (S14-02). See schema14_tensor.

from schema14_heads import PublicPolicy
trunk = PublicTrunk(len(vocab), width=256, layers=4, heads=4, ffn=512)
policy = PublicPolicy(trunk.width)
out = trunk(batch)  # context [B,D], candidates [N,4D]
logits = policy(out["candidates"], batch["macro"][batch["owner"]])

Native layout (Torch Linear [out,in], all linears biased, LayerNorm eps 1e-5).
Sum feature.weight[id] * weight over the feature axis for records and
actions. Keep every current record, including each macro deck instance. Project
historical rows with a separate Linear and GELU, weighted by 1/sqrt(age * count)
within each nonempty group (commands, past enemies). Prepend learned cls [D] to public records, with no position encoding.
blocks.i each use pre-norm residual attention (norm1, qkv split Q,K,V,
scale by inverse sqrt of head width, mask invalid keys, proj), then pre-norm
residual FFN (norm2, fc1, exact GELU, fc2). final_norm over all outputs.
Context = normalized CLS plus the optional public episode mode. Gather normalized refs, filling missing refs with exact zeros.

For each action form x = cat(action, ref1, ref2, context). Single-head
query(x) reads all valid normalized public records excluding CLS via kv
(split K,V), scale D**-0.5. Replace the first D columns of x with
action + read(attention @ V). No private data, action priors or dropout.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _bf16_linear(layer, x):
    bias = layer.bias
    return F.linear(
        x.to(torch.bfloat16), layer.weight.to(torch.bfloat16),
        bias.to(torch.bfloat16) if bias is not None else None).float()


class _Block(nn.Module):
    def __init__(self, width, heads, ffn):
        super().__init__()
        self.heads = heads
        self.bf16 = False
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, ffn)
        self.fc2 = nn.Linear(ffn, width)

    def forward(self, x, valid):
        b, t, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-2, -1)) * (q.size(-1) ** -0.5)
        weights = scores.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1)
        mix = (weights @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.proj(mix)
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))

    def _project(self, layer, x):
        # Restrict reduced precision to CUDA/ROCm GEMMs. Attention, norms,
        # residuals, nonlinearities, output heads and optimizer stay FP32.
        if not self.bf16 or not x.is_cuda:
            return layer(x)
        return _bf16_linear(layer, x)

    def packed(self, x, valid, slots, offsets=None, *, max_len=None):
        # Only fallback attention sees a rectangular sequence. No padded
        # records enter layer norm, the linear projections or the FFN.
        d = x.size(1)
        projected = self._project(self.qkv, self.norm1(x))
        if (offsets is not None and x.is_cuda and torch.version.hip
                and x.dtype == torch.float32 and d // self.heads == 64):
            # Reuse the pinned ROCm autograd wrapper for FP32. Cumulative
            # sequence lengths are int32, including each CLS.
            from schema10_torch import PackedAttention
            t = max_len if max_len is not None else valid.size(1)
            qkv = projected.view(1, -1, 3, self.heads, d // self.heads)
            mix = PackedAttention.apply(qkv, offsets, t).reshape(-1, d)
        else:
            b, t = valid.shape
            qkv = projected.new_zeros((b*t, 3*d)).index_copy_(0, slots, projected)
            q, k, v = qkv.view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
            mix = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
            mix = mix.transpose(1, 2).reshape(b*t, d).index_select(0, slots)
        x = x + self._project(self.proj, mix)
        return x + self._project(self.fc2, F.gelu(self._project(self.fc1, self.norm2(x))))


class PublicTrunk(nn.Module):
    """Shared public transformer with a context-conditioned read per legal action."""

    def __init__(self, vocab_size, width=256, layers=4, heads=4, ffn=512, *, mode_emb=False):
        super().__init__()
        if (any(type(n) is not int or n <= 0 for n in (vocab_size, width, layers, heads, ffn))
                or vocab_size < 2 or width % heads):
            raise ValueError("Expected positive dimensions, a nonempty vocabulary and heads dividing width")
        self.width, self.layers, self.heads, self.ffn = width, layers, heads, ffn
        self.proj_bf16 = False
        self.dense_extension_start = None
        self.feature = nn.Embedding(vocab_size, width, padding_idx=0)
        self.cls = nn.Parameter(torch.randn(width))
        self.blocks = nn.ModuleList(_Block(width, heads, ffn) for _ in range(layers))
        self.final_norm = nn.LayerNorm(width)
        self.query = nn.Linear(4 * width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.read = nn.Linear(width, width)
        self.history = nn.Linear(width, width)
        # Supplying the initial weight avoids consuming RNG before policy/value initialization.
        self.mode_emb = nn.Embedding(2, width, _weight=torch.zeros(2, width)) if mode_emb else None

    def _context(self, context, batch):
        if self.mode_emb is None:
            return context
        mode = batch["mode"]
        if mode.dtype != torch.long or mode.shape != (len(context),):
            raise ValueError("Expected one mode per public context")
        return context + self.mode_emb(mode)

    def _proj(self, layer, x):
        if not self.proj_bf16 or not x.is_cuda:
            return layer(x)
        return _bf16_linear(layer, x)

    def _summarize(self, records, plan):
        flat = records.flatten(0, 1)
        projected = F.gelu(self._proj(self.history, flat.index_select(0, plan["history_src"])))
        weighted = projected * plan["history_scale"][:, None]
        padded = torch.cat((weighted, weighted.new_zeros((1, self.width))))
        pooled = padded[plan["history_pool"]].sum(1)
        short = flat.new_zeros((plan["short_valid"].numel(), self.width))
        short.index_copy_(0, plan["live_dst"], flat.index_select(0, plan["live_src"]))
        short.index_copy_(0, plan["history_dst"], pooled)
        return short.view(*plan["short_valid"].shape, self.width)

    def _embed(self, ids, weights):
        terms = self.feature(ids) * weights.unsqueeze(-1)
        if self.dense_extension_start is None:
            return terms.sum(-2)
        # Dense reference only. Interleaving numeric zeros changes PyTorch's
        # reduction tree. Preserve the baseline order AND its original pad width.
        extra = ids >= self.dense_extension_start
        keep = (ids != 0) & ~extra
        width = int(keep.sum(-1).max())
        order = (~keep).long().argsort(dim=-1, stable=True)[..., :width]
        old = terms.masked_fill(extra.unsqueeze(-1), 0)
        base = old.gather(-2, order.unsqueeze(-1).expand(*order.shape, self.width)).sum(-2)
        return base + terms.masked_fill(~extra.unsqueeze(-1), 0).sum(-2)

    def _attend(self, x, records, owner, valid, slots=None, grid=None):
        # The reference materializes one public memory per action. Native code
        # can tile by owner without changing either softmax denominator.
        q = self._proj(self.query, x)
        k, v = self._proj(self.kv, records).chunk(2, dim=-1)
        if slots is not None:
            # Use batched matrix products without copying each owner's memory
            # for every legal action. Discard unused queries before the read.
            tiled = q.new_zeros((grid.numel(), self.width)).index_copy_(0, slots, q)
            scores = torch.bmm(tiled.view(*grid.shape, self.width), k.transpose(1, 2))
            scores = scores * (self.width ** -0.5)
            weights = scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
            return self._proj(self.read, torch.bmm(weights, v).flatten(0, 1)[slots])
        scores = torch.bmm(k[owner], q.unsqueeze(-1)).squeeze(-1) * (self.width ** -0.5)
        weights = scores.masked_fill(~valid[owner], -torch.inf).softmax(-1)
        return self._proj(self.read, torch.bmm(weights.unsqueeze(1), v[owner]).squeeze(1))

    def _forward_packed_v2(self, batch):
        """Zero-churn packed forward: stay packed from embedding_bag through final_norm and kv."""
        d = self.width
        records = F.embedding_bag(
            batch["public_ids"], self.feature.weight, batch["public_offsets"],
            mode="sum", per_sample_weights=batch["public_weights"],
            include_last_offset=True)
        total_short = batch["total_short"]
        cls_dst = batch["cls_dst"]
        b = len(cls_dst)
        x = records.new_empty((total_short, d))
        x.index_copy_(0, cls_dst, self.cls.expand(b, -1))
        x.index_copy_(0, batch["live_dst"], records.index_select(0, batch["live_src"]))
        if "history_src" in batch:
            projected = F.gelu(self._proj(self.history, records.index_select(0, batch["history_src"])))
            weighted = projected * batch["history_scale"][:, None]
            pooled = weighted.new_zeros((len(batch["history_dst"]), d)).index_add_(
                0, batch["history_group"], weighted)
            x.index_copy_(0, batch["history_dst"], pooled)
        board_offsets = batch["board_offsets"]
        max_len = batch["max_short_len"]
        with_cls = batch.get("with_cls")
        short_slots = batch.get("short_slots")
        for block in self.blocks:
            x = block.packed(x, with_cls, short_slots, board_offsets, max_len=max_len)
        x = self.final_norm(x)
        context = self._context(x.index_select(0, cls_dst), batch)
        owner = batch["owner"]
        selected = x[batch["ref_pos"]].masked_fill(batch["ref_missing"].unsqueeze(-1), 0).flatten(1)
        action = F.embedding_bag(
            batch["action_ids"], self.feature.weight, batch["action_offsets"],
            mode="sum", per_sample_weights=batch["action_weights"],
            include_last_offset=True)
        tail = torch.cat((selected, context.index_select(0, owner)), dim=-1)
        # Project KV only on valid non-CLS records, never on padding.
        kv_packed = self._proj(self.kv, x.index_select(0, batch["non_cls_slots"]))
        q = self._proj(self.query, torch.cat((action, tail), dim=-1))
        short_valid = batch["short_valid"]
        kv_rect = kv_packed.new_zeros((short_valid.numel(), 2 * d)).index_copy_(
            0, batch["kv_slot"], kv_packed).view(*short_valid.shape, 2 * d)
        k, v = kv_rect.chunk(2, dim=-1)
        q_slots = batch.get("query_slot")
        if q_slots is not None:
            grid_shape = batch["query_grid_shape"]
            tiled = q.new_zeros((grid_shape[0] * grid_shape[1], d)).index_copy_(0, q_slots, q)
            scores = torch.bmm(tiled.view(*grid_shape, d), k.transpose(1, 2))
            scores = scores * (d ** -0.5)
            weights = scores.masked_fill(~short_valid[:, None, :], -torch.inf).softmax(-1)
            update = self._proj(self.read, torch.bmm(weights, v).flatten(0, 1)[q_slots])
        else:
            scores = torch.bmm(k[owner], q.unsqueeze(-1)).squeeze(-1) * (d ** -0.5)
            weights = scores.masked_fill(~short_valid[owner], -torch.inf).softmax(-1)
            update = self._proj(self.read, torch.bmm(weights.unsqueeze(1), v[owner]).squeeze(1))
        return dict(context=context, candidates=torch.cat((action + update, tail), dim=-1))

    def forward(self, batch):
        if "packed_v2" in batch:
            return self._forward_packed_v2(batch)
        valid, owner, refs = batch["valid"], batch["owner"], batch["refs"]
        if "public_offsets" in batch:
            records = F.embedding_bag(
                batch["public_ids"], self.feature.weight, batch["public_offsets"],
                mode="sum", per_sample_weights=batch["public_weights"],
                include_last_offset=True)
            if "record_slot" in batch:
                records = records.new_zeros((valid.numel(), self.width)).index_copy_(
                    0, batch["record_slot"], records)
            records = records.view(*valid.shape, self.width)
        else:
            records = self._embed(batch["public_ids"], batch["public_weights"])
        plan = batch
        if "short_valid" not in batch and "history_age" in batch:
            from schema14_tensor import history_plan
            plan = {key: value.to(records.device) for key, value in history_plan(
                valid.cpu().numpy(), batch["history_age"].cpu().numpy()).items()}
        if "short_valid" in plan:
            records = self._summarize(records, plan)
            valid = plan["short_valid"]
        state = torch.cat((self.cls.expand(len(records), 1, -1), records), dim=1)
        with_cls = F.pad(valid, (1, 0), value=True)
        if "state_slot" in batch:
            slots = plan.get("short_slots", batch["state_slot"])
            x = state.flatten(0, 1).index_select(0, slots)
            for block in self.blocks:
                x = block.packed(x, with_cls, slots, batch.get("board_offsets"))
            state = x.new_zeros((with_cls.numel(), self.width)).index_copy_(
                0, slots, self.final_norm(x)).view_as(state)
        else:
            for block in self.blocks:
                state = block(state, with_cls)
            state = self.final_norm(state)
        context, records = self._context(state[:, 0], batch), state[:, 1:]

        # The collator validates each reference against the unpadded owner.
        selected = records[owner[:, None], refs.clamp_min(0)]
        selected = selected.masked_fill((refs < 0).unsqueeze(-1), 0).flatten(1)
        if "action_offsets" in batch:
            action = F.embedding_bag(
                batch["action_ids"], self.feature.weight, batch["action_offsets"],
                mode="sum", per_sample_weights=batch["action_weights"],
                include_last_offset=True)
        else:
            action = self._embed(batch["action_ids"], batch["action_weights"])
        tail = torch.cat((selected, context[owner]), dim=-1)
        update = self._attend(torch.cat((action, tail), dim=-1), records, owner, valid,
                              batch.get("query_slot"), batch.get("query_grid"))
        return dict(context=context, candidates=torch.cat((action + update, tail), dim=-1))
