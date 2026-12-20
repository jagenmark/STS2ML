"""Read-only Schema 14 ARCH-16 replay and packed learner adapter for timing."""

from dataclasses import dataclass

import torch
from schema14_aux_heads import AuxHeads
from schema14_calc import vocabulary
from schema14_heads import PublicPolicy, configure_heads
from schema14_learner import PublicActor
from schema14_model import PublicTrunk
from schema14_packed import GpuGeneration
from schema14_rows import Decision, Observation
from schema14_shard import FlatBatch, decode_flat, encode
from schema14_value import ValueBranch
from torch import nn

from .benchmark import Control
from .model import Policy
from .packed_batch import PackedBatch


class _Capture:
    """Capture the exact output of the locked Phase 1 control projection."""

    def __init__(self, encoder):
        self.encoder = encoder

    def __getattr__(self, key):
        return getattr(self.encoder, key)

    def __call__(self, public, menu):
        self.batch = self.encoder(public, menu)
        return self.batch


def encode_replay(rows):
    control = Control()
    control.encoder = _Capture(control.encoder)
    result = []
    for row in rows:
        control(row)
        result.append(control.encoder.batch)
    return result


@dataclass(frozen=True)
class Public:
    tensors: dict
    positions: torch.Tensor
    routes: tuple
    action_routes: tuple
    legal: torch.Tensor
    macro: torch.Tensor
    sparse = None


class Generation:
    def __init__(self, records, decisions, choices, private, device):
        rows = []
        for i, (r, d, action) in enumerate(zip(records, decisions, choices, strict=True)):
            if bool(r["macro"][0]) != d.macro or len(r["refs"]) != len(d.menu) or any(d.event_bias):
                raise ValueError("Mismatched control or nonzero exploration")
            obs = Observation(
                0,
                i,
                0,
                dict(macro=d.macro, mode=d.mode, packed=r),
                dict(bindings=d.bindings),
                *(tuple(t[i].tolist()) for t in private),
            )
            rows.append(Decision(obs, int(action), 0, 0.0, 0.0, terminal=True))
        stream = dict(lane=0, last_version=0, manifest="isolated-microbenchmark")
        shard, _ = decode_flat(encode(rows, stream), 0, 0, stream["manifest"])
        self.generation = GpuGeneration(FlatBatch([shard]), device)

    def slice(self, indices, aux):
        x, meta = self.generation.slice(indices)
        positions = meta["positions"]
        public = Public(
            x,
            positions,
            (meta["row_combat"], meta["row_macro"]),
            (meta["candidate_combat"], meta["candidate_macro"]),
            positions < len(x["owner"]),
            x["macro"],
        )
        private = tuple(t.index_select(0, meta["private_owner"]) for t in meta["private"])
        return PackedBatch(public, meta["actions"], private, aux, None)


class ControlModel(nn.Module):
    def __init__(self):
        super().__init__()
        trunk = PublicTrunk(len(vocabulary()[0]), mode_emb=True)
        for block in trunk.blocks:
            block.bf16 = True
        self.actor = PublicActor(trunk, PublicPolicy())
        self.critic = ValueBranch(168, 1152, hl_gauss=True)
        self.aux_heads = AuxHeads(256)
        configure_heads(self, True)

    def policy(self, b):
        context, logits, features = self.actor(
            b.tensors, with_candidates=True, routes=b.action_routes
        )
        padded = torch.cat((logits, logits.new_full((1,), -torch.inf)))
        return Policy(padded[b.positions], context, features)

    def forward(self, batch, dense=None):
        b = batch.public
        p = self.policy(b)
        x = torch.cat((p.context, self.critic.encode_private(*batch.private)), 1)
        return p, self.critic._distributions(x, b.macro, b.routes)

    def auxiliary(self, policy, batch, scale):
        chosen = batch.public.positions.gather(1, batch.choices[:, None]).squeeze(1)
        return self.aux_heads(
            policy.context, policy.features.index_select(0, chosen), batch.aux, scale
        )
