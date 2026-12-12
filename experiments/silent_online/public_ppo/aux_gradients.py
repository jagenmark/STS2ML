"""AUX-01. Observe one isolated CPU learner update on disposable frozen inputs.

No actor, model loading, training launcher, disk publication or global patches.
The order prediction uses a private RNG copy and is checked against the receipt.
"""

from contextlib import ExitStack
from copy import deepcopy
import hashlib
from statistics import mean

import numpy as np
import torch

from online_prefight import head_loss
import ppo_learner as learner
from schema12_aux import AUX_WEIGHTS


def plan(shards, order):
    """Match prepare() in actor order. Retain labels only, never training boards."""
    if order.ndim != 3 or len(order) != 2:
        raise ValueError("Expected two epochs")
    live = order.shape[1] * order.shape[2]
    if any(not np.array_equal(np.sort(epoch.ravel()), np.arange(live)) for epoch in order):
        raise ValueError("Expected two permutations of the full rollout")
    extra = [s for s in shards if "backfill_mask" in s]
    fights = [s for s in shards if "pf_x" in s]

    def concat(items, field):
        return torch.from_numpy(np.concatenate([s[field] for s in items]))

    targets, masks = concat(shards, "aux_target"), concat(shards, "aux_mask")
    if len(targets) != live or masks.shape != targets.shape or masks.shape[1] != 6:
        raise ValueError("Incorrect live label count")
    if extra:
        targets = torch.cat((targets, concat(extra, "backfill_target")))
        masks = torch.cat((masks, concat(extra, "backfill_mask")))
    start = len(targets)
    n = 0
    if fights:
        ids = concat(fights, "pf_id").long()
        deaths = concat(fights, "pf_dead")
        hp = concat(fights, "pf_hp")
        n = len(ids)
        if not (len(deaths) == len(hp) == n) or not ((deaths == 0) | (deaths == 1)).all():
            raise ValueError("Invalid pre-fight labels")
    for epoch in order:
        indices, _ = learner.epoch_indices(epoch, start-live+n, torch.from_numpy)
        for ix in indices:
            batch = order.shape[-1]
            spans = learner.fight_slices(ix, batch, start)
            pf = None
            if spans:
                _, positions = spans
                pf = (ids[positions], deaths[positions], hp[positions])
                if not np.array_equal(ix[spans[0]], start+np.arange(n)[positions]):
                    raise ValueError("Misaligned pre-fight suffix")
            base = ix[ix < start]
            yield batch, targets[base], masks[base], pf


def breakdown(outputs, net, opt, batch):
    """Keep the per-head denominator common to the live and delayed numerators."""
    size, targets, masks, pf = batch
    prediction = outputs[4]
    fights = 0 if pf is None else len(pf[0])
    if len(prediction) != len(targets)+fights:
        raise ValueError("Unexpected forward layout")
    hp, damage, floor, boss, win = AUX_WEIGHTS.values()
    weights = prediction.new_tensor([hp, damage/2, damage/2, floor, boss, win])
    counts = masks.sum(0)
    delayed = masks[size:].sum(0)
    stats = dict(known=counts.tolist(), backfill_known=delayed.tolist(), backfill=len(masks)-size,
                 backfill_weight=(weights*delayed/counts.clamp_min(1)).tolist(), fights=fights,
                 survivors=0, risk_per_row=0., hp_per_survivor=0.)
    terms = {}
    for name, sl in (("live", slice(None, size)), ("backfill", slice(size, len(masks)))):
        if len(masks[sl]):
            partial = weights * (masks[sl].sum(0) / counts.clamp_min(1))
            terms[name] = learner.schema12_aux_loss(prediction[sl], targets[sl], masks[sl], partial)
    if pf is not None:
        ids, deaths, health = pf
        survivors = int((deaths == 0).sum())
        stats.update(survivors=survivors, risk_per_row=.01/fights,
                     hp_per_survivor=.01/survivors if survivors else 0.)
        terms["prefight"] = head_loss(opt.prefight, outputs[5][-fights:], net.identity[ids], deaths, health)
    return terms, stats


def norm(tensors):
    return float(torch.linalg.vector_norm(torch.stack([t.detach().norm() for t in tensors]))) if tensors else 0.


class Trace:
    """Forward diagnostics never write .grad. The actual optimizer supplies the clip and Adam observations."""

    def __init__(self, net, opt, batches):
        self.net, self.opt, self.batches = net, opt, iter(batches)
        self.steps = []
        self.pending = None
        self.params = dict(net.named_parameters())
        if any(p.device.type != "cpu" or p.dtype != torch.float32
               for p in (*self.params.values(), *opt.prefight.parameters())):
            raise ValueError("Use a private FP32 CPU copy")

    def forward(self, net, args, kwargs, outputs):
        if not kwargs.get("training_heads") or not torch.is_grad_enabled():
            return
        if self.pending is not None:
            raise ValueError("Unexpected extra training forward")
        terms, row = breakdown(outputs, net, self.opt, next(self.batches))
        total = {}
        for label in ("live", "backfill", "prefight"):
            gradients = {}
            if label in terms:
                grads = torch.autograd.grad(terms[label], tuple(self.params.values()),
                                            allow_unused=True, retain_graph=True)
                gradients = {k: g.detach() for k, g in zip(self.params, grads, strict=True) if g is not None}
                for key, g in gradients.items():
                    total[key] = total[key] + g if key in total else g
            row[label+"_grad"] = norm(list(gradients.values()))
            row[label+"_shared"] = norm([g for k, g in gradients.items() if k not in ("aux_weight", "aux_bias")])
        row.update(aux_grad=norm(list(total.values())), aux_loss=float(sum(terms.values()).detach()))
        self.pending = row
        self.preclip = []
        self.skip_aux = total.get("ctx_skip")

    def accumulate(self, parameter):
        # Post-accumulate hooks run only on the real backward, never autograd.grad.
        if self.pending is not None:
            self.preclip.append(parameter.grad.detach().norm())

    def before(self, opt, args, kwargs):
        row = self.pending
        if row is None or not self.preclip:
            raise ValueError("Step without captured backward")
        row["total_preclip"] = float(torch.stack(self.preclip).norm())
        row["total_clipped"] = norm([p.grad for p in self.params.values() if p.grad is not None])
        row["head_grad"] = norm([p.grad for p in opt.prefight.parameters() if p.grad is not None])
        self.previous = self.net.ctx_skip.detach().clone()

    def after(self, opt, args, kwargs):
        delta = self.net.ctx_skip.detach() - self.previous
        self.pending["ctx_skip_step"] = float(delta.norm())
        if self.skip_aux is not None:
            # First-order change along the actual Adam step on this shared tensor only.
            self.pending["ctx_skip_aux_dot_step"] = float((self.skip_aux * delta).sum())
        self.steps.append(self.pending)
        self.pending = self.previous = self.skip_aux = None

    def install(self, stack):
        stack.enter_context(self.net.register_forward_hook(self.forward, with_kwargs=True))
        for p in self.params.values():
            stack.enter_context(p.register_post_accumulate_grad_hook(self.accumulate))
        stack.enter_context(self.opt.register_step_pre_hook(self.before))
        stack.enter_context(self.opt.register_step_post_hook(self.after))


def summarize(steps, order, receipt):
    digest = hashlib.sha256(order.astype("<i4").tobytes()).hexdigest()
    if (len(steps) != len(order)*order.shape[1] or len(steps) != receipt["optimizer_steps"]
            or digest != receipt["minibatch_order_sha256"]
            or not np.isclose(max(s["total_preclip"] for s in steps), receipt["gradient_norm_max"], rtol=1e-5)
            or not np.isclose(steps[-1]["aux_grad"], receipt["aux_grad_norm"], rtol=2e-4, atol=1e-6)
            or not np.isclose(mean(s["aux_loss"] for s in steps), receipt["aux_loss"], rtol=1e-5, atol=1e-6)):
        raise ValueError("Trace disagrees with learner receipt")
    epochs = []
    width = order.shape[1]
    for start in range(0, len(steps), width):
        rows = steps[start:start+width]
        if (sum(s["fights"] for s in rows) != receipt["prefight_rows"]
                or sum(s["backfill"] for s in rows) != receipt["aux_backfill_rows"]
                or sum(s["fights"]-s["survivors"] for s in rows) != receipt["prefight_deaths"]):
            raise ValueError("Label count mismatch")
        epochs.append(dict(active=sum(s["fights"] > 0 for s in rows),
                           mean_risk_weight=mean(s["risk_per_row"]*s["fights"] for s in rows),
                           mean_hp_weight=mean(s["hp_per_survivor"]*s["survivors"] for s in rows),
                           mean_aux_grad=mean(s["aux_grad"] for s in rows),
                           mean_prefight_shared=mean(s["prefight_shared"] for s in rows),
                           last_aux_grad=rows[-1]["aux_grad"]))
    return dict(version=receipt["version"], behavior_sha=receipt["behavior_sha"],
                order_sha256=digest, epochs=epochs, steps=steps)


def trace_frozen_update(prefetched, gen, net, opt, seen, rng, *, ema, rollout):
    """Consume private, materialized actor futures and advance only disposable CPU copies."""
    n = learner.LANES * learner.HORIZON
    if (learner.SCHEMA != 13 or learner.GAMMA != 1 or n != 24*learner.MINIBATCH or not hasattr(opt, "prefight")
            or torch.get_num_threads() != 1 or rollout.behavior_version != gen-1):
        raise ValueError("Require one CPU thread and the frozen lagged Schema 13 configuration")
    replica = deepcopy(rng)
    order = np.stack([replica.permutation(n).reshape(24, learner.MINIBATCH) for _ in range(2)])
    shards = [prefetched[i].result() for i in sorted(prefetched)]
    batches = list(plan(shards, order))
    del shards
    trace = Trace(net, opt, batches)
    with ExitStack() as stack:
        trace.install(stack)
        receipt = learner.update(dict(prefetched), gen, net, opt, seen, rng, ema=ema,
                                 diagnostics=False, rollout=rollout)
    return summarize(trace.steps, order, receipt)
