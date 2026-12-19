"""Learner-only weighting of objectives 2, 3 and 4 against a shared PPO gradient.

Use a separate, counter-based random stream for the final LayerNorm probes.
An update uses fixed weights. All probes stay on device until the update ends.
The budget is a target on sampled LayerNorm gradients, not a bound on the
full gradient or the subsequent Adam step.
"""

import hashlib
import math

import torch


_BLOCK = 32
_BUDGET = 0.10 / 3
_INITIAL = 0.01
_CAP = 0.10
_DECAY = 0.9
_EPS = 1e-12


def _offset(seed, block):
    # Every byte value occurs in exactly one of 32 equally sized buckets.
    key = f"s14-aux234-v1/{seed}/{block}".encode("ascii")
    return hashlib.blake2s(key, digest_size=1).digest()[0] % _BLOCK


@torch.no_grad()
def _summaries(probes, sampled_rows):
    """Compare norm per sampled row. Only directional cosines need nonzero pairs."""
    if not probes:
        return [[0, 0., 0., 0.]] * 3
    g = torch.stack(probes).float()
    norms = torch.linalg.vector_norm(g, dim=2)
    unit = g / norms.clamp_min(_EPS).unsqueeze(-1)
    cosine = (unit[:, :1] * unit[:, 1:]).sum(-1).clamp(-1, 1)
    ppo, aux = norms[:, :1], norms[:, 1:]
    valid = (ppo > _EPS) & (aux > _EPS)
    counts = valid.sum(0)
    # Label rarity was already handled by the Adam-batch denominator. Include
    # zero-task probes here or concentrating a task in 1/8 of the sorted slices
    # would inflate its measured gradient by 8x. Probe gradients use loss.sum()
    # so the same denominator also handles short final slices.
    means = norms.sum(0) / sampled_rows
    alignment = (cosine * valid).sum(0) / counts.clamp_min(1)
    result = torch.stack((counts, means[0].expand(3), means[1:], alignment), dim=1).tolist()
    if not all(math.isfinite(x) for row in result for x in row):
        raise ValueError("Nonfinite auxiliary gradient probe")
    return result


def _adapt(previous, history, sample):
    if min(sample[1:3]) <= _EPS:
        return previous, history
    # Norms can still be informative if PPO and task signals are disjoint.
    # Preserve the last alignment in that case, starting from neutral.
    cosine = sample[3] if sample[0] else (history[2] if history else 0.)
    observed = (sample[1], sample[2], cosine)
    if history is None:
        history = observed
    else:
        history = tuple(_DECAY * old + (1 - _DECAY) * new for old, new in zip(history, observed))
    ppo, aux, cosine = history
    # Damp persistent conflicts. Retain a learning signal even at cosine -1.
    # Use the smoothed ratio alone. A noisy observation of a rare task must
    # not impose its instantaneous ratio on the next update.
    budget = _BUDGET * max(0.1, 1 + min(0., cosine))
    target = budget * ppo / aux
    return min(target, previous * 1.25, _CAP), history


class WeightController:
    """Track one weight per task. Checkpoint only at completed PPO boundaries."""

    def __init__(self, seed):
        if type(seed) is not int:
            raise ValueError("Expected integer auxiliary seed")
        self.seed = seed
        self.microbatches = 0
        self.weights = (_INITIAL,) * 3
        self._ema = (None,) * 3
        self._probes = None

    def begin_update(self):
        if self._probes is not None:
            raise RuntimeError("Auxiliary update already started")
        self._probes = []
        self._sampled_rows = 0
        self._start = self.microbatches
        self._offset = _offset(self.seed, self.microbatches // _BLOCK)

    def combine(self, ppo, tasks, params):
        """Return the unchanged per-row PPO term plus weighted masked losses."""
        if self._probes is None:
            raise RuntimeError("No active auxiliary update")
        if ppo.ndim != 1 or not len(ppo) or len(tasks) != 3 or any(t.shape != ppo.shape for t in tasks):
            raise ValueError("Expected three per-row auxiliary losses")
        block, pos = divmod(self.microbatches, _BLOCK)
        if pos == 0 and self.microbatches != self._start:
            self._offset = _offset(self.seed, block)
        if pos == self._offset:
            # autograd.grad leaves the optimizer's accumulated .grad untouched.
            rows = []
            for loss in (ppo, *tasks):
                grads = torch.autograd.grad(loss.sum(), params, retain_graph=True)
                rows.append(torch.cat([grad.reshape(-1) for grad in grads]))
            self._probes.append(torch.stack(rows))
            self._sampled_rows += len(ppo)
        self.microbatches += 1
        total = ppo
        for weight, task in zip(self.weights, tasks):
            total = torch.add(total, task, alpha=weight)
        return total

    def end_update(self):
        if self._probes is None or self.microbatches == self._start:
            raise RuntimeError("No completed auxiliary microbatches")
        result = dict(aux_grad_samples=len(self._probes), aux_grad_rows=self._sampled_rows,
                      aux_microbatches=self.microbatches - self._start)
        weights, histories = [], []
        for i, sample in enumerate(_summaries(self._probes, self._sampled_rows)):
            weight = self.weights[i]
            new, history = _adapt(weight, self._ema[i], sample)
            weights.append(new)
            histories.append(history)
            key = f"aux_{i+2}_"
            result[key + "weight"] = weight
            result[key + "next_weight"] = new
            result[key + "grad_samples"] = int(sample[0])
            result[key + "ppo_norm"] = sample[1] if self._sampled_rows else None
            result[key + "grad_norm"] = sample[2] if self._sampled_rows else None
            result[key + "cosine"] = sample[3] if sample[0] else None
        self.weights, self._ema = tuple(weights), tuple(histories)
        self._probes = None
        return result

    def state_dict(self):
        if self._probes is not None:
            raise RuntimeError("Cannot checkpoint a partial auxiliary update")
        return dict(format=1, seed=self.seed, microbatches=self.microbatches,
                    weights=self.weights, ema=self._ema)

    def load_state_dict(self, state):
        if self._probes is not None:
            raise RuntimeError("Cannot overwrite a partial auxiliary update")
        if (type(state) is not dict or state.keys() != self.state_dict().keys()
                or type(state["format"]) is not int or state["format"] != 1
                or type(state["seed"]) is not int or state["seed"] != self.seed
                or type(state["microbatches"]) is not int or state["microbatches"] < 0
                or any(type(state[k]) is not tuple or len(state[k]) != 3 for k in ("weights", "ema"))):
            raise ValueError("Invalid auxiliary controller state")
        for weight, entry in zip(state["weights"], state["ema"]):
            if type(weight) is not float or not 0 < weight <= _CAP:
                raise ValueError("Invalid auxiliary weight")
            if entry is None and weight == _INITIAL:
                continue
            if (not state["microbatches"] or type(entry) is not tuple or len(entry) != 3
                    or any(type(x) is not float or not math.isfinite(x) for x in entry)
                    or min(entry[:2]) <= _EPS or not -1 <= entry[2] <= 1
                    or weight * entry[1] > _BUDGET * entry[0] * (1 + 1e-12)):
                raise ValueError("Invalid auxiliary gradient history")
        self.microbatches = state["microbatches"]
        self.weights, self._ema = state["weights"], state["ema"]
