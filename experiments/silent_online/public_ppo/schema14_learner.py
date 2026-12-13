"""ARCH-11 CPU PPO on encoded public menus and separate training-only records.

Pass a frozen-vocabulary collator (e.g. partial(collate_public, vocab=vocab)),
PublicTrunk, PublicPolicy and ValueBranch to Learner. Only actor.state_dict()
belongs on the sampling side. A collection consists of contiguous trajectory
segments. End each segment with terminal=True or a concrete cut_successor.
Selected indices refer to the original local binding order, including duplicates.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from schema10_credit import standardize
from schema14_credit import split_advantages


@dataclass(frozen=True)
class Observation:
    lane: int
    trajectory: int
    step: int
    public: dict
    actions: dict
    future_ids: tuple[int, ...]
    future_slots: tuple[int, ...]

    def follows(self, other):
        return (self.lane, self.trajectory, self.step) == (
            other.lane, other.trajectory, other.step + 1)


@dataclass(frozen=True)
class Decision:
    observation: Observation
    action: int
    behavior_version: int
    behavior_logp: float
    reward: float
    terminal: bool = False
    cut_successor: Observation | None = None


@dataclass(frozen=True)
class Targets:
    behavior_logp: torch.Tensor
    start_logp: torch.Tensor
    value: torch.Tensor
    advantage: torch.Tensor
    returns: torch.Tensor
    continuation: torch.Tensor


class PublicActor(nn.Module):
    """Public-only weights and packed logits. No private inputs or value heads."""

    def __init__(self, trunk, policy):
        super().__init__()
        self.trunk = trunk
        self.policy = policy

    def forward(self, batch):
        out = self.trunk(batch)
        logits = self.policy(out["candidates"], batch["macro"][batch["owner"]])
        return out["context"], logits


def _validate(rows, behavior_version):
    """Check links before any forward. Return successor indices and extra cut rows."""
    seen, ended, successors, extra = set(), set(), [], []
    for i, row in enumerate(rows):
        obs = row.observation
        key = obs.lane, obs.trajectory, obs.step
        if (key in seen or key[:2] in ended
                or any(type(x) is not int or x < 0 for x in key)):
            raise ValueError("Invalid or duplicate lane/trajectory/step")
        seen.add(key)
        if row.behavior_version != behavior_version:
            raise ValueError("Unexpected behavior version")
        if not (math.isfinite(row.behavior_logp) and row.behavior_logp <= 0
                and math.isfinite(row.reward)):
            raise ValueError("Invalid behavior logp or reward")
        if type(row.action) is not int or not 0 <= row.action < len(obs.actions["bindings"]):
            raise ValueError("Invalid local action index")
        if row.terminal:
            ended.add(key[:2])
            if row.cut_successor is not None:
                raise ValueError("Terminal rows must not have a successor")
            successors.append(i)  # masked to zero below
        elif row.cut_successor is not None:
            if not row.cut_successor.follows(obs):
                raise ValueError("Mismatched cut successor")
            successors.append(len(rows) + len(extra))
            extra.append(row.cut_successor)
        elif i + 1 < len(rows) and rows[i + 1].observation.follows(obs):
            successors.append(i + 1)
        else:
            raise ValueError("Missing or mismatched trajectory successor")
    return successors, extra


class Learner(nn.Module):
    def __init__(self, collate, trunk, policy, critic):
        super().__init__()
        self.collate = collate
        self.actor = PublicActor(trunk, policy)
        self.critic = critic

    def forward(self, observations):
        """One shared public computation, followed by the private value branch."""
        counts = []
        for obs in observations:
            n = len(obs.actions["bindings"])
            if not n or n != len(obs.actions["records"]) or n != len(obs.actions["refs"]):
                raise ValueError("Missing or misaligned legal actions")
            if len(obs.future_ids) != len(obs.future_slots):
                raise ValueError("Misaligned private records")
            counts.append(n)
        batch = self.collate([(o.public, o.actions) for o in observations])
        macro = batch["macro"]
        owner = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
        if (batch["owner"].dtype != torch.long or not torch.equal(batch["owner"], owner)
                or macro.dtype != torch.bool
                or not torch.equal(macro, torch.tensor([o.public["macro"] for o in observations]))):
            raise ValueError("Collator changed candidate ownership or decision domain")
        context, logits = self.actor(batch)
        if torch.is_grad_enabled() and not context.requires_grad:
            raise RuntimeError("PPO requires differentiable public context")
        ids = pad_sequence([torch.tensor(o.future_ids, dtype=torch.long) for o in observations],
                           batch_first=True)
        slots = pad_sequence([torch.tensor(o.future_slots, dtype=torch.long) for o in observations],
                             batch_first=True)
        value, continuation = self.critic(context, macro, future_ids=ids, future_slots=slots)
        if (logits.shape != owner.shape or value.shape != macro.shape
                or continuation.shape != macro.shape
                or not torch.equal(continuation[macro], value[macro])):
            raise ValueError("Invalid actor or value branch outputs")
        if not all(torch.isfinite(x).all() for x in (logits, value, continuation)):
            raise ValueError("Nonfinite learner outputs")
        return logits.split(counts), value, continuation

    @torch.no_grad()
    def targets(self, rows, *, behavior_version, batch_size, gamma, combat_lambda, macro_lambda):
        """Use raw learner t once, including private records at nonterminal cuts."""
        successor, extra = _validate(rows, behavior_version)
        obs = [row.observation for row in rows] + extra
        scores, values, continuations = [], [], []
        for start in range(0, len(obs), batch_size):
            menus, v, c = self(obs[start:start + batch_size])
            scores.extend(menu.log_softmax(0)[rows[i].action]
                          for i, menu in enumerate(menus, start) if i < len(rows))
            values.append(v)
            continuations.append(c)
        v, c = torch.cat(values), torch.cat(continuations)
        combat = torch.tensor([not o.public["macro"] for o in obs])
        terminal = torch.tensor([row.terminal for row in rows])
        cut = [row.terminal or row.cut_successor is not None for row in rows]
        n = len(rows)
        advantage, continuation = split_advantages(
            [row.reward for row in rows], v[:n].numpy(), v[successor].masked_fill(terminal, 0).numpy(),
            terminal.numpy(), cut, combat[:n].numpy(), combat[successor].numpy(),
            c[:n].numpy(), c[successor].masked_fill(terminal, 0).numpy(),
            gamma=gamma, combat_lambda=combat_lambda, macro_lambda=macro_lambda)
        return Targets(
            torch.tensor([row.behavior_logp for row in rows], dtype=torch.float32),
            torch.stack(scores), v[:n], torch.from_numpy(standardize(advantage, combat[:n].numpy())),
            v[:n] + torch.from_numpy(advantage), torch.from_numpy(continuation))

    def loss(self, rows, targets, indices):
        """Fresh PPO graph for these rows. Return per-decision losses for accumulation."""
        selected = [rows[i] for i in indices]
        menus, value, continuation = self([row.observation for row in selected])
        logs = [menu.log_softmax(0) for menu in menus]
        logp = torch.stack([p[row.action] for p, row in zip(logs, selected, strict=True)])
        entropy = torch.stack([-(p.exp() * p).sum() for p in logs])
        macro = torch.tensor([row.observation.public["macro"] for row in selected])
        delta = logp - targets.behavior_logp[indices]
        ratio = delta.exp()
        adv = targets.advantage[indices]
        objective = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
        mse = (value - targets.returns[indices]).square()
        aux = (continuation - targets.continuation[indices]).square().masked_fill(macro, 0)
        loss = -objective + 0.5 * (mse + aux) - torch.where(macro, 0.05, 0.01) * entropy
        if not torch.isfinite(loss).all() or not torch.isfinite(ratio).all():
            raise ValueError("Nonfinite PPO loss or ratio")
        with torch.no_grad():
            drift = logp - targets.start_logp[indices]
            # Actions were sampled by behavior, so reweight the learner-start KL.
            weight = (targets.start_logp[indices] - targets.behavior_logp[indices]).exp()
            stats = dict(macro=macro, choice=torch.tensor([len(p) > 1 for p in logs]),
                         entropy=entropy.detach(), clip=(ratio < .8) | (ratio > 1.2),
                         behavior_kl=delta.expm1() - delta,
                         start_kl=weight * (drift.expm1() - drift),
                         value_drift=(value - targets.value[indices]).abs())
        return loss, stats
