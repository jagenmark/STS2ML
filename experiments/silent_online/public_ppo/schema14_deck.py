"""ARCH-09 offline CPU prototype on the existing Schema 13 wire and checkpoints."""

import numpy as np
import torch
import torch.nn.functional as F

import schema12_model
import schema13_features
import schema13_model
from schema13_model import RANK, normalize
from schema13_torch import Net13


class DeckNet(Net13):
    """Import one policy, keeping the gate outside the live schema and ABI."""

    def __init__(self, checkpoint, *, ema=False, source="context"):
        if source not in ("context", "candidate"):
            raise ValueError("Expected context or candidate")
        if "extended_deck" in schema13_features.ACTIVE:
            raise ValueError("Run ARCH-09 separately from the extended deck menus in ARCH-06")
        weights = schema13_model.load_weights(checkpoint, ema=ema)
        with torch.random.fork_rng(devices=[]):
            super().__init__(int(weights["width"]), int(weights["heads"]), layers=int(weights["layers"]))
        self.load_state_dict({k: torch.from_numpy(weights[k]) for k in self.state_dict()})
        # Distinct keys prevent a strict reload into the wrong experimental arm.
        self.source = source
        self.register_parameter(source + "_gate", torch.nn.Parameter(self.deck_q.new_zeros(self.deck_q.shape)))

    @property
    def gate(self):
        return getattr(self, self.source + "_gate")

    def _forward(self, *args, **kwargs):
        # The inherited trunk calls context() before deck_scores(), but its deck
        # callback has no ctx argument. Keep the two callbacks bound to this call
        # only. Never cache an activation or its gradient graph on the model.
        return Net13._forward(_DeckCall(self, args[11]), *args, **kwargs)

    def infer_numpy(self, rows, *, with_value=False, all_values=False, trace=None):
        """Independent untiled reference. Optionally collect legal choices and attention per deck."""
        weights = {k: v.detach().numpy() for k, v in self.named_parameters()}
        gate = self.gate.detach().numpy()
        arrays = schema13_features.collate(rows)
        refs = arrays[11]
        deck_rows, deck_map, owners, tiles, index = arrays[23:]
        ctx = None

        def context(z):
            nonlocal ctx
            ctx = np.tanh(z) + normalize(z) @ weights["ctx_skip"]
            return ctx

        def deck_score(embedded, candidate):
            result = np.zeros(len(candidate), np.float32)
            active = np.flatnonzero(index)
            groups = owners[(index[active] - 1) // tiles.shape[1]]
            scale = np.float32(RANK ** -0.5)
            for group, deck in enumerate(deck_map):
                choices = active[groups == group]
                row = refs[choices[0], 0]
                x = normalize(candidate[choices])
                q = x @ weights["deck_q"]
                feature = normalize(ctx[row : row + 1]) if self.source == "context" else x
                q = q + q * np.tanh(feature @ gate)
                cards = embedded[deck_rows[deck[deck > 0] - 1]]
                k, v = np.split(normalize(cards) @ weights["deck_kv"], 2, axis=1)
                scores = (q @ k.T) * scale
                mass = np.exp(scores - scores.max(1, keepdims=True))
                attention = mass / mass.sum(1, keepdims=True)
                result[choices] = ((q * (attention @ v)) @ weights["deck_out"]) * scale
                if trace is not None:
                    trace[row] = dict(choices=choices, attention=attention, direct=result[choices])
            return result

        return schema12_model._infer_arrays(
            weights, self.width, self.heads, self.layers, arrays[:23], weights["fields"],
            with_value=with_value, all_values=all_values, context=context, deck_score=deck_score)


class _DeckCall:
    """Per-forward adapter for the two hooks of the unchanged Net12/Net13 trunk."""

    def __init__(self, net, refs):
        self.net = net
        self.refs = refs

    def __getattr__(self, name):
        return getattr(self.net, name)

    def context(self, z, stats=None):
        self.ctx = self.net.context(z, stats)
        return self.ctx

    def deck_scores(self, embedded, candidate, deck_rows, deck_map, owners, tiles, residual_index):
        net = self.net
        if net.source == "context":
            # owners indexes compact decks, not batch rows. Every group's first
            # tile starts with a legal candidate whose refs identify the row.
            groups = torch.arange(len(deck_map), device=owners.device)
            first = torch.searchsorted(owners, groups)
            rows = self.refs[tiles[first, 0], 0]
            gates = (F.layer_norm(self.ctx[rows], (net.width,)) @ net.gate).tanh()

        kv = F.layer_norm(embedded[deck_rows], (net.width,)) @ net.deck_kv
        kv = F.pad(kv, (0, 0, 1, 0))
        chunks = []
        chunk_size = max(1, min(128, 16384 // deck_map.shape[1]))
        for start in range(0, len(tiles), chunk_size):
            take = slice(start, start + chunk_size)
            group = owners[take]
            cards = deck_map[group]
            k, v = kv[cards].chunk(2, dim=-1)
            x = F.layer_norm(candidate[tiles[take]], (net.width,))
            q = x @ net.deck_q
            gate = gates[group, None] if net.source == "context" else (x @ net.gate).tanh()
            q = q + q * gate
            scores = (q @ k.transpose(1, 2)) * RANK ** -0.5
            m = scores.masked_fill(cards[:, None] == 0, -torch.inf).softmax(-1) @ v
            chunks.append(((q * m) @ net.deck_out).flatten() * RANK ** -0.5)
        return F.pad(torch.cat(chunks), (1, 0))[residual_index]
