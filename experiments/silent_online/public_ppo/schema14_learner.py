"""ARCH-11 PPO on encoded public menus and separate training-only records.

Pass a frozen-vocabulary collator (e.g. partial(collate_public, vocab=vocab)),
PublicTrunk, PublicPolicy and ValueBranch to Learner. Only actor.state_dict()
belongs on the sampling side. A collection consists of contiguous trajectory
segments. End each segment with terminal=True or a concrete cut_successor.
Selected indices refer to the original local binding order, including duplicates.
Collation and trajectory credit run on CPU. Packed inputs, private IDs, selected
log probabilities, fixed PPO targets and fresh graphs follow the model device.
"""

from dataclasses import dataclass
from functools import partial
import math

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from schema10_credit import standardize
from schema14_credit import split_advantages
from schema14_rows import Decision, Observation
from schema14_value import V_MIN, V_MAX, WEIGHT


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

    def forward(self, batch, *, with_candidates=False, **routing):
        out = self.trunk(batch)
        logits = self.policy(out["candidates"], batch["macro"][batch["owner"]], **routing)
        if with_candidates:
            return out["context"], logits, out["candidates"]
        return out["context"], logits


def _policy(menus, rows, *, entropy=True):
    """One batched normalization for ragged legal menus. Exclude padding from entropy."""
    logits = (menus if isinstance(menus, torch.Tensor)
              else pad_sequence(menus, batch_first=True, padding_value=-torch.inf))
    logs = logits.log_softmax(1)
    actions = rows if isinstance(rows, torch.Tensor) else torch.tensor(
        [row.action for row in rows], device=logs.device)
    chosen = logs.gather(1, actions[:, None]).squeeze(1)
    if not entropy:
        return chosen, None
    # Replace -inf before multiplying by zero to keep both loss and gradients finite.
    entropy = -(logs.exp() * logs.masked_fill(logits.isneginf(), 0)).sum(1)
    return chosen, entropy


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
        if isinstance(collate, partial) and "vocab" in collate.keywords:
            # Keep the scored IDs independent of later edits to the caller's mapping.
            collate = partial(collate, vocab=dict(collate.keywords["vocab"]))
        self.collate = collate
        self.actor = PublicActor(trunk, policy)
        self.critic = critic

    @property
    def vocab(self):
        """Frozen ID map for collate_public. Injected vocabulary-free fixtures use None."""
        return self.collate.keywords.get("vocab") if isinstance(self.collate, partial) else None

    def forward(self, observations, *, padded=False, with_logits=False, with_features=False):
        """One shared public computation, followed by the private value branch."""
        counts = []
        packed = "packed" in observations[0].public
        for obs in observations:
            n = len(obs.actions["bindings"])
            if packed:
                if not n or n != len(obs.public["packed"]["refs"]):
                    raise ValueError("Invalid packed action count")
            elif not n or n != len(obs.actions["records"]) or n != len(obs.actions["refs"]):
                raise ValueError("Missing or misaligned legal actions")
            if len(obs.future_ids) != len(obs.future_slots):
                raise ValueError("Misaligned private records")
            counts.append(n)
        if packed:
            from schema14_packed import gather
            batch = gather(observations, sparse=next(self.parameters()).is_cuda)
        else:
            batch = self.collate([(o.public, o.actions) for o in observations])
        macro = batch["macro"]
        owner = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
        if (batch["owner"].dtype != torch.long or not torch.equal(batch["owner"], owner)
                or macro.dtype != torch.bool
                or not torch.equal(macro, torch.tensor([o.public["macro"] for o in observations]))):
            raise ValueError("Collator changed candidate ownership or decision domain")
        device = next(self.parameters()).device
        batch = {key: tensor.to(device) for key, tensor in batch.items()}
        macro = batch["macro"]
        public = self.actor(batch, with_candidates=with_features)
        context, logits = public[:2]
        if packed:
            from schema14_packed import event_offsets
            offsets = event_offsets(observations)
            if offsets is not None:
                logits = logits.float() + offsets.to(device)
        if torch.is_grad_enabled() and not context.requires_grad:
            raise RuntimeError("PPO requires differentiable public context")
        def private_column(values):
            size = max(map(len, values))
            return torch.tensor([tuple(v) + (0,) * (size - len(v)) for v in values],
                                dtype=torch.long)
        ids = private_column([o.future_ids for o in observations])
        slots = private_column([o.future_slots for o in observations])
        outputs = self.critic(context, macro, future_ids=ids.to(device), future_slots=slots.to(device),
                              **({"with_logits": True} if with_logits else {}))
        value, continuation = outputs[:2]
        if (logits.shape != owner.shape or value.shape != macro.shape
                or continuation.shape != macro.shape
                or not ((continuation == value) | ~macro).all()):
            raise ValueError("Invalid actor or value branch outputs")
        if not (torch.isfinite(logits).all() & torch.isfinite(value).all()
                & torch.isfinite(continuation).all()):
            raise ValueError("Nonfinite learner outputs")
        if with_features:
            outputs = (*outputs, (context, public[2]))
        if padded and packed:
            # One gather and backward instead of a chain of per-menu copies.
            width = max(counts)
            lengths = torch.tensor(counts)
            columns = torch.arange(width)[None, :]
            positions = (lengths.cumsum(0) - lengths)[:, None] + columns
            positions.masked_fill_(columns >= lengths[:, None], len(logits))
            padded_logits = torch.cat((logits, logits.new_full((1,), -torch.inf)))
            return padded_logits[positions.to(device)], *outputs
        return logits.split(counts), *outputs

    def _prepared(self, prepared, checks, *, with_logits=False, with_features=False):
        batch, aux = prepared
        macro = batch["macro"]
        public = self.actor(batch, with_candidates=with_features,
                            routes=(aux["candidate_combat"], aux["candidate_macro"]))
        context, logits = public[:2]
        if torch.is_grad_enabled() and not context.requires_grad:
            raise RuntimeError("PPO requires differentiable public context")
        if "event_bias" in aux:
            logits = logits.float() + aux["event_bias"]
        if "private_encoded" in aux:
            private = dict(private_encoded=aux["private_encoded"])
        else:
            priv = aux["private"]
            ids, slots = priv if isinstance(priv, tuple) else priv.unbind()
            private = dict(future_ids=ids, future_slots=slots)
        if with_logits:
            private["with_logits"] = True
        outputs = self.critic(context, macro, private_owner=aux["private_owner"],
                              routes=(aux["row_combat"], aux["row_macro"]), **private)
        value, continuation = outputs[:2]
        if (logits.shape != batch["owner"].shape or value.shape != macro.shape
                or continuation.shape != macro.shape):
            raise ValueError("Invalid actor or value branch outputs")
        checks.append(((continuation == value) | ~macro).all() &
                      torch.isfinite(torch.cat((logits, value, continuation))).all())
        padded = torch.cat((logits, logits.new_full((1,), -torch.inf)))
        if with_features:
            outputs = (*outputs, (context, public[2]))
        return padded[aux["positions"]], *outputs

    @torch.no_grad()
    def targets(self, rows, *, behavior_version, batch_size, gamma, combat_lambda, macro_lambda,
                packed=False, gpu_gen=None):
        """Use raw learner t once, including private records at nonterminal cuts."""
        if gpu_gen is not None:
            flat = gpu_gen.flat
            successor = flat.validate(behavior_version)
            n = flat.n_decisions
            device = gpu_gen.device
            order = torch.from_numpy(flat.short_size).argsort(stable=True)
            # Encode all unique episodes in the generation ONCE under no_grad.
            priv_all = self.critic.encode_private(gpu_gen.private_ids, gpu_gen.private_slots)
            priv_idx_g = torch.from_numpy(flat.private_idx).to(device, dtype=torch.long, non_blocking=True)
            t_batch = batch_size  # caller selects the target pass memory budget
            scores, values, continuations, checks = [], [], [], []
            for idx_cpu in order.split(t_batch):
                idx_g = idx_cpu.to(device, non_blocking=True)
                prepared = gpu_gen.slice(idx_cpu, private_owner_gpu=priv_idx_g[idx_g],
                                         private_encoded=priv_all)
                menus, v, c = self._prepared(prepared, checks)
                scores.append(_policy(menus, prepared[1]["actions"], entropy=False)[0])
                values.append(v)
                continuations.append(c)
                del prepared, menus
            if not torch.stack(checks).all():
                raise ValueError("Invalid learner targets")
            inverse = order.argsort().to(device)
            scores_all = torch.cat(scores)[inverse][:n]
            v_gpu = torch.cat(values)[inverse]
            c_gpu = torch.cat(continuations)[inverse]
            v, c = torch.stack((v_gpu, c_gpu)).cpu()
            combat = ~flat.macro
            terminal = flat.terminal
            v_np = v.numpy()
            c_np = c.numpy()
            # FlatBatch supplies an integer index array. Advanced indexing
            # already makes independent buffers for terminal masking.
            v_next = v_np[successor]
            v_next[terminal] = 0.0
            c_next = c_np[successor]
            c_next[terminal] = 0.0
            advantage, continuation = split_advantages(
                flat.reward, v_np[:n], v_next, terminal, flat.cut,
                combat[:n], combat[successor], c_np[:n], c_next,
                gamma=gamma, combat_lambda=combat_lambda, macro_lambda=macro_lambda)
            return Targets(
                torch.from_numpy(flat.behavior_logp).to(device=device, dtype=torch.float32),
                scores_all, v_gpu[:n],
                torch.from_numpy(standardize(advantage, combat[:n])).to(device),
                (v[:n] + torch.from_numpy(advantage)).to(device),
                torch.from_numpy(continuation).to(device))
        successor, extra = _validate(rows, behavior_version)
        obs = [row.observation for row in rows] + extra
        scores, values, continuations = [], [], []
        if packed:
            from schema14_packed import prefetch
            lengths = torch.tensor([o.public["packed"]["short_size"] for o in obs])
            order = lengths.argsort(stable=True)
            actions = torch.tensor([r.action for r in rows] + [0] * len(extra))
            device = next(self.parameters()).device
            checks = []
            for prepared in prefetch(obs, actions, order.split(batch_size), device):
                menus, v, c = self._prepared(prepared, checks)
                scores.append(_policy(menus, prepared[1]["actions"], entropy=False)[0])
                values.append(v)
                continuations.append(c)
            if not torch.stack(checks).all():
                raise ValueError("Invalid learner targets")
            inverse = order.argsort().to(device)
            scores = [torch.cat(scores)[inverse][:len(rows)]]
            values = [torch.cat(values)[inverse]]
            continuations = [torch.cat(continuations)[inverse]]
        else:
            for start in range(0, len(obs), batch_size):
                menus, v, c = self(obs[start:start + batch_size], padded=True)
                selected = rows[start:start + batch_size]
                if selected:
                    scores.append(_policy(menus[:len(selected)], selected, entropy=False)[0])
                values.append(v)
                continuations.append(c)
        device = values[0].device
        # Transfer only the two detached bootstrap columns for the shared NumPy GAE.
        v, c = torch.stack([torch.cat(values), torch.cat(continuations)]).cpu()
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
            torch.tensor([row.behavior_logp for row in rows], dtype=torch.float32, device=device),
            torch.cat(scores), v[:n].to(device),
            torch.from_numpy(standardize(advantage, combat[:n].numpy())).to(device),
            (v[:n] + torch.from_numpy(advantage)).to(device), torch.from_numpy(continuation).to(device))

    def loss(self, rows, targets, indices, *, prepared=None, checks=None, aux=None):
        """Fresh PPO graph for these rows. Return per-decision losses for accumulation."""
        distributional = getattr(self.critic, "hl_gauss", False)
        if prepared is None:
            selected = [rows[i] for i in indices.tolist()]
            outputs = self([row.observation for row in selected], padded=True,
                           with_logits=distributional, with_features=aux is not None)
            menus, value, continuation = outputs[:3]
            indices = indices.to(value.device)
            logp, entropy = _policy(menus, selected)
            macro = torch.tensor([row.observation.public["macro"] for row in selected], device=value.device)
            choice = torch.tensor([len(r.observation.actions["bindings"]) > 1 for r in selected],
                                  device=value.device)
            if aux is not None:
                # The candidate array is the concatenation of the local menus.
                chosen = []
                offset = 0
                for row in selected:
                    chosen.append(offset + row.action)
                    offset += len(row.observation.actions["bindings"])
                chosen = torch.tensor(chosen, device=value.device)
        else:
            outputs = self._prepared(prepared, checks, with_logits=distributional,
                                     with_features=aux is not None)
            menus, value, continuation = outputs[:3]
            batch, meta = prepared
            indices, choice, macro = meta["indices"], meta["choice"], batch["macro"]
            logp, entropy = _policy(menus, meta["actions"])
            if aux is not None:
                chosen = meta["positions"].gather(1, meta["actions"][:, None]).squeeze(1)
        behavior = targets.behavior_logp[indices]
        delta = logp - behavior
        ratio = delta.exp()
        adv = targets.advantage[indices]
        objective = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
        returns, remaining = targets.returns[indices], targets.continuation[indices]
        if distributional:
            v_logits, c_logits = outputs[3]
            # Both heads normalize along the same 56 bins, independently per row.
            main, continuation_loss = self.critic.cross_entropy(
                torch.cat((v_logits, c_logits)), torch.cat((returns, remaining))).chunk(2)
            continuation_loss = continuation_loss.masked_fill(macro, 0)
            critic_loss = WEIGHT * (main + continuation_loss)
        else:
            mse = (value - returns).square()
            continuation_loss = (continuation - remaining).square().masked_fill(macro, 0)
            critic_loss = 0.5 * (mse + continuation_loss)
        loss = -objective + critic_loss - torch.where(macro, 0.05, 0.01) * entropy
        checked = [loss, ratio]
        if distributional:
            # Infinite targets also yield finite, saturated CDFs.
            checked.extend((returns, remaining))
        if aux is not None:
            context, candidates = outputs[-1]
            task_losses = self.aux_heads(context, candidates.index_select(0, chosen), *aux)
            checked.extend(task_losses)
        # One reduction per microbatch, with the same checks before every Adam step.
        with torch.no_grad():
            finite = torch.isfinite(torch.cat(checked)).all()
        if checks is not None:
            checks.append(finite)
        elif not finite:
            raise ValueError("Nonfinite PPO loss or ratio")
        with torch.no_grad():
            start = targets.start_logp[indices]
            drift = logp - start
            # Actions were sampled by behavior, so reweight the learner-start KL.
            weight = (start - behavior).exp()
            stats = dict(macro=macro, choice=choice,
                         entropy=entropy.detach(), clip=(ratio < .8) | (ratio > 1.2),
                         behavior_kl=delta.expm1() - delta,
                         start_kl=weight * (drift.expm1() - drift),
                         value_drift=(value - targets.value[indices]).abs())
            if distributional:
                stats.update(hl_gauss_loss=main + continuation_loss,
                             value_outside=(returns < V_MIN) | (returns > V_MAX),
                             continuation_outside=(remaining < V_MIN) | (remaining > V_MAX))
        if aux is not None:
            return loss, stats, task_losses
        return loss, stats
