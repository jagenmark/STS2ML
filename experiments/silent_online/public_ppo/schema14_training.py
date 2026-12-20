"""Isolated Schema 14 CPU or CUDA/ROCm collection updates and boundary checkpoints.

Construct ScratchTraining with a zero-argument Learner factory and a stable
manifest identifier covering architecture, public vocabulary and private codec.
Use behavior (public weights only) to collect rows. At startup both versions are
zero. Subsequently learner t consumes rows from actor t-1 and publishes its own
pre-update raw actor for the following collection. Stage increases are explicit.

The factory and collator must be deterministic apart from CPU Torch initialization.
Gradient probes use their own private clock, independent of shuffling. Store external sampler
positions and RNG in streams as tensors or primitive data. Practice and replay
start empty and are never sampled here. Save checkpoint() with torch.save and
pass torch.load(..., weights_only=True, map_location="cpu") to resume(). Build
the same factory using the saved vocab. Format 2 binds the complete ID mapping.

The default device is CPU with no accelerator probe. In a released GPU window
use device="cuda" for a required accelerator or "auto" for availability-based
fallback. Never retry a failed step on a different device. Resume a clean CPU
snapshot instead. Set micro_rows on resume to fit memory while retaining the
effective batch. Floating-point results may differ across devices or batch shapes.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os

import torch

from schema14_update_stats import UpdateStats
from schema14_value import value_spec


def target_batch_size(micro, flat, device_type):
    if flat and device_type == "cuda" and os.getenv("STS2_S14_LOW_MEMORY") != "1":
        return max(micro, 1024)
    return micro


def _release_before_upload(free, inactive):
    """Release unused device slabs before a large target pass under host pressure."""
    return (inactive >= 10 * 2**30 or
            (inactive >= 4 * 2**30 and free.get("commit", 99) < 12) or
            (inactive >= 6 * 2**30 and
             (free.get("ram", 99) < 6 or free.get("commit", 99) < 11)))


def _device(device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    result = torch.device(device)
    if result.type not in ("cpu", "cuda"):
        raise ValueError("Expected cpu, cuda (including ROCm) or auto")
    return result


def _snapshot(data):
    """Make independent CPU copies without staging a full second snapshot on GPU."""
    if isinstance(data, torch.Tensor):
        return data.detach().to("cpu", copy=True)
    if isinstance(data, dict):
        return {key: _snapshot(value) for key, value in data.items()}
    if isinstance(data, (tuple, list)):
        return type(data)(_snapshot(item) for item in data)
    return deepcopy(data)


def _vocab_digest(manifest, vocab):
    """Also check the ID mapping when the factory is built from the snapshot itself."""
    data = json.dumps([manifest, vocab], sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Plan:
    initial_rows: int = 24_576
    effective_rows: int = 4096
    micro_rows: int = 1024
    initial_rate: float = 2e-4
    half_life: float = 10_000_000
    gamma: float = 1.0
    combat_lambda: float = 0.95
    macro_lambda: float = 0.95

    def __post_init__(self):
        if (any(type(n) is not int for n in (self.initial_rows, self.effective_rows, self.micro_rows))
                or not 0 < self.micro_rows <= self.effective_rows <= self.initial_rows
                or self.initial_rows % self.effective_rows):
            raise ValueError("Invalid collection or minibatch size")
        if not (0 < self.initial_rate < math.inf and 0 < self.half_life < math.inf):
            raise ValueError("Invalid rate or EMA half-life")
        if not all(0 <= x <= 1 for x in (self.gamma, self.combat_lambda, self.macro_lambda)):
            raise ValueError("Invalid discount or GAE clock")

    def schedule(self, stage):
        if type(stage) is not int or stage not in (0, 1, 2):
            raise ValueError("Unknown scratch stage")
        rows = self.initial_rows * 2**stage
        return rows, self.initial_rate / 2**stage, 2 * rows // self.effective_rows


def _diagnostics(batches, practice):
    """Sampled PPO diagnostics across both epochs, excluding forced policy choices."""
    data = {key: torch.cat([b[key] for b in batches]).cpu() for key in batches[0]}
    result = {}
    combat = ~data["macro"]
    if "kl_delta" in data:
        # A rare action can have finite PPO ratio but exp(logp - start) > FP32.
        # Use the equivalent weighted expression away from zero to avoid 0 * inf.
        delta = data["kl_delta"].double()
        drift = data["kl_drift"].double()
        weight = data["kl_log_weight"].double().exp()
        data["behavior_kl"] = delta.expm1() - delta
        large = drift > 1
        small = drift.masked_fill(large, 0)
        data["start_kl"] = torch.where(large, delta.exp() - weight * (1 + drift),
                                       weight * (small.expm1() - small))
        result["kl_large_drift_rows_both_epochs"] = int((drift > 88.72).sum())
    if "hl_gauss_loss" in data:
        result.update(hl_gauss_loss=float(data["hl_gauss_loss"].mean()),
                      value_outside_rows=int(data["value_outside"].sum()) // 2,
                      continuation_outside_rows=int(data["continuation_outside"][combat].sum()) // 2)
    for domain, mask in (("macro", data["macro"]), ("combat", combat),
                         ("full_combat", combat & ~practice), ("practice_combat", combat & practice)):
        choice = mask & data["choice"]
        result[domain + "_choices"] = int(choice.sum()) // 2
        for key in ("entropy", "clip", "behavior_kl", "start_kl", "value_drift"):
            group = data[key][mask if key == "value_drift" else choice]
            result[domain + "_" + key] = float(group.double().mean()) if len(group) else None
    return result


def _apply_ext_emb_boost(weight, before, start_row, max_boost, target_norm):
    """Self-tapering post-step boost for zero-initialized extension embedding rows.

    Rows at norm=0 receive max_boost * delta, tapering linearly to 1.0 * delta
    once norm >= target_norm. Unused rows (delta == 0) stay exact zero, and
    baseline rows (< start_row) and Adam moments are untouched.
    """
    with torch.no_grad():
        rows = weight[start_row:]
        delta = rows - before
        norms = before.norm(dim=1, keepdim=True)
        taper = (1.0 - norms / target_norm).clamp(0.0, 1.0)
        scale = 1.0 + (max_boost - 1.0) * taper
        rows.copy_(before + delta * scale)


class ScratchTraining:
    def __init__(self, factory, *, seed, manifest, plan=Plan(), device="cpu", aux234=False):
        if not isinstance(manifest, str) or not manifest:
            raise ValueError("Missing Schema 14 manifest")
        self.seed, self.manifest, self.plan = seed, manifest, plan
        self.stage = self.version = self.decisions = self.optimizer_steps = 0
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            # Keep scoring deterministic even during differentiable PPO passes.
            self.learner = factory().eval()
        if any(t.device.type != "cpu" for t in self.learner.state_dict().values()):
            raise ValueError("Scratch factory must initialize on CPU")
        self._vocab = deepcopy(self.learner.vocab)
        self.behavior = _snapshot(self.learner.actor.state_dict())
        self.learner.to(_device(device))
        self.device = next(self.learner.parameters()).device
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.optimizer = torch.optim.Adam(self.learner.parameters(), lr=plan.initial_rate, eps=1e-5)
        self.ema = deepcopy(self.learner.state_dict())
        self.streams = {}
        self.queues = {"practice": [], "replay": []}
        self._partial = False
        self.ext_emb_boost = None
        self.aux = None
        if aux234 is not False:
            from schema14_aux_training import Auxiliary
            self.aux = Auxiliary(self, aux234)

    @property
    def aux234(self):
        return self.aux is not None

    @property
    def behavior_version(self):
        return max(0, self.version - 1)

    def advance_stage(self):
        """Apply one reviewed rollout doubling and rate halving without resetting Adam."""
        _, rate, _ = self.plan.schedule(self.stage + 1)
        self.stage += 1
        self.optimizer.param_groups[0]["lr"] = rate

    def configure_polish(self, *, effective_rows=None, half_life=None):
        """Update minibatch accumulation and EMA half-life without resetting Adam."""
        updates = {}
        if effective_rows is not None:
            updates["effective_rows"] = effective_rows
        if half_life is not None:
            updates["half_life"] = half_life
        if updates:
            self.plan = replace(self.plan, **updates)

    @torch.no_grad()
    def _smooth(self, rows):
        decay = 2 ** (-rows / self.plan.half_life)
        state = self.learner.state_dict()
        if not torch.stack([torch.isfinite(t).all() for t in state.values()]).all():
            raise ValueError("Nonfinite updated weights")
        fp_ema, fp_cur = [], []
        for name, current in state.items():
            if current.is_floating_point():
                fp_ema.append(self.ema[name])
                fp_cur.append(current)
            else:
                self.ema[name].copy_(current)
        if fp_ema:
            torch._foreach_lerp_(fp_ema, fp_cur, 1 - decay)
        return decay

    def update(self, rows, *, guard=None, behavior_snapshot=None, low_memory=False, aux_targets=None):
        """Consume exactly one fresh collection. Discard a failed partial update."""
        if self._partial:
            raise RuntimeError("Reload a clean checkpoint after a partial update")
        if self._vocab != self.learner.vocab:
            raise ValueError("Frozen vocabulary changed")
        plan = self.plan
        count, rate, steps = plan.schedule(self.stage)
        if len(rows) != count or self.optimizer.param_groups[0]["lr"] != rate:
            raise ValueError("Collection size or Adam rate differs from scratch stage")
        version = self.behavior_version
        cache_releases = 0
        if guard is not None:
            free = guard()
            if self.device.type == "cuda" and isinstance(free, dict):
                inactive = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
                if _release_before_upload(free, inactive):
                    torch.cuda.empty_cache()
                    cache_releases += 1
        from schema14_shard import FlatBatch
        is_flat = isinstance(rows, FlatBatch)
        if self.aux234 != (aux_targets is not None):
            raise ValueError("Expected auxiliary targets exactly when aux234 is enabled")
        from schema14_rows import decision_mode
        practice = (torch.from_numpy(rows.mode[:count]) == 0 if is_flat else
                    torch.tensor([decision_mode(r.observation.public) == 0 for r in rows]))
        aux = None
        if self.aux234:
            import numpy as np
            from schema14_aux_training import AuxUpdate
            macro = (np.asarray(rows.macro[:count], dtype=bool) if is_flat else
                     np.array([r.observation.public["macro"] for r in rows], dtype=bool))
            aux = AuxUpdate(self, aux_targets, macro, practice.numpy())
        gpu_gen = None
        if is_flat:
            from schema14_packed import GpuGeneration, _GpuPool
            pool = getattr(self, "_gpu_pool", None)
            if pool is None or pool.device != self.device:
                pool = self._gpu_pool = _GpuPool(self.device)
            gpu_gen = GpuGeneration(rows, self.device, pool=pool)
            packed = False
        else:
            packed = self.device.type == "cuda" and "lengths" in rows[0].observation.public.get("packed", {})
        low_limit = 128 if os.getenv("STS2_S14_MICRO") == "128" else 256
        target_rows = (min(low_limit, plan.micro_rows) if low_memory and is_flat else
                       target_batch_size(plan.micro_rows, is_flat, self.device.type))
        targets = self.learner.targets(
            rows, behavior_version=version, batch_size=target_rows, gamma=plan.gamma,
            combat_lambda=plan.combat_lambda, macro_lambda=plan.macro_lambda,
            packed=packed, gpu_gen=gpu_gen)
        self._partial = True
        if aux is not None:
            aux.controller.begin_update()
        self.behavior = (behavior_snapshot if behavior_snapshot is not None
                         else _snapshot(self.learner.actor.state_dict()))
        stats, norms = [], []
        losses = []
        lengths = None
        if is_flat:
            import numpy as np
            lengths = torch.from_numpy(rows.short_size[:count])
            # On CUDA, accumulate the exact same 4,096-row Adam batch in larger microbatches
            # (default 512) to halve Windows WDDM/HIP kernel launch overhead without altering
            # effective batch size, Adam steps, or contract manifest.
            fwd_micro = plan.micro_rows
            if self.device.type == "cuda":
                req = int(os.getenv("STS2_S14_MICRO", "512"))
                if low_memory:
                    fwd_micro = min(low_limit, fwd_micro)
                elif req > fwd_micro and plan.effective_rows % req == 0:
                    fwd_micro = req
        elif packed:
            from schema14_packed import prefetch
            observations = [r.observation for r in rows]
            actions = torch.tensor([r.action for r in rows])
            lengths = torch.tensor([r.observation.public["packed"]["short_size"] for r in rows])
        ordered_practice = []

        def loss_for(indices, tensors, checks):
            if aux is not None:
                return aux.loss(self.learner, rows, targets, indices, tensors, checks)
            return self.learner.loss(rows, targets, indices, prepared=tensors, checks=checks)

        probes = UpdateStats(self.learner, sample_weights=not low_memory and self.version % 8 == 0)
        try:
            for _ in range(2):
                order = torch.randperm(count, generator=self.rng)
                for batch in order.split(plan.effective_rows):
                    if guard is not None:
                        free = guard()
                        if (self.device.type == "cuda" and isinstance(free, dict)
                                and (free.get("ram", 99) < 4.8 or free.get("commit", 99) < 8.5
                                     or (not cache_releases and free.get("commit", 99) < 10.5
                                         and torch.cuda.memory_reserved(self.device)
                                         - torch.cuda.memory_allocated(self.device) >= 3 * 2**30))):
                            torch.cuda.empty_cache()
                            cache_releases += 1
                    if lengths is not None:
                        # Preserve every Adam batch and its weight. Only regroup the
                        # microbatches to reduce padded transformer sequence length.
                        batch = batch[lengths[batch].argsort(stable=True)]
                    if aux is not None:
                        aux.start_batch(batch)
                    ordered_practice.append(practice[batch])
                    self.optimizer.zero_grad(set_to_none=True)
                    splits = batch.split(fwd_micro if is_flat else plan.micro_rows)
                    checks = []
                    if is_flat:
                        # Exact chain-rule caching: encode each unique episode's private
                        # record ONCE per Adam step instead of repeating across microbatches.
                        ep_ids = gpu_gen.private_idx_cpu[batch.numpy()]
                        uniq_ep, inv_ep = np.unique(ep_ids, return_inverse=True)
                        uniq_g = torch.from_numpy(uniq_ep).to(self.device, dtype=torch.long, non_blocking=True)
                        inv_g = torch.from_numpy(inv_ep).to(self.device, dtype=torch.long, non_blocking=True)
                        priv_all = self.learner.critic.encode_private(
                            gpu_gen.private_ids[uniq_g], gpu_gen.private_slots[uniq_g])
                        priv_leaf = priv_all.detach().requires_grad_(True) if priv_all.requires_grad else priv_all
                        inv_splits = inv_g.split(fwd_micro)
                        for indices, micro_inv in zip(splits, inv_splits, strict=True):
                            tensors = gpu_gen.slice(indices, private_owner_gpu=micro_inv,
                                                    private_encoded=priv_leaf)
                            loss, metrics = loss_for(indices, tensors, checks)
                            if loss.shape != indices.shape or loss.device != self.device:
                                raise ValueError("Expected one loss per decision on the learner device")
                            mean = loss.sum() / len(batch)
                            mean.backward()
                            losses.append(mean.detach())
                            stats.append(metrics)
                            # Drop the packed input and spent graph before building
                            # the next slice. The private leaf survives the entire step.
                            del tensors, mean, loss
                        if priv_all.requires_grad and priv_leaf.grad is not None:
                            priv_all.backward(priv_leaf.grad)
                        del priv_all, priv_leaf
                    else:
                        prepared = (prefetch(observations, actions, splits, self.device) if packed
                                    else [None] * len(splits))
                        for indices, tensors in zip(splits, prepared, strict=True):
                            loss, metrics = loss_for(indices, tensors, checks)
                            if loss.shape != indices.shape or loss.device != self.device:
                                raise ValueError("Expected one loss per decision on the learner device")
                            # A short last microbatch must contribute in proportion to its rows.
                            mean = loss.sum() / len(batch)
                            mean.backward()
                            losses.append(mean.detach())
                            stats.append(metrics)
                    if aux is not None:
                        aux.before_step()
                    probes.before_clip()
                    norm = torch.nn.utils.clip_grad_norm_(
                        self.learner.parameters(), 0.5, error_if_nonfinite=False)
                    checked = torch.where(torch.stack(checks).all(), norm, torch.nan).item()
                    if not math.isfinite(checked):
                        raise ValueError("Nonfinite or invalid PPO outputs, loss, ratio or gradient norm")
                    norms.append(checked)
                    boost = self.ext_emb_boost
                    before_ext = None
                    if boost is not None:
                        start_row, max_boost, target_norm = boost
                        feat_w = self.learner.actor.trunk.feature.weight
                        if feat_w.size(0) > start_row:
                            before_ext = feat_w[start_row:].detach().clone()
                    self.optimizer.step()
                    if before_ext is not None:
                        _apply_ext_emb_boost(feat_w, before_ext, start_row, max_boost, target_norm)
        finally:
            del gpu_gen
        if len(norms) != steps:
            raise RuntimeError("Optimizer step count differs from effective batch plan")
        extra = {"aux234": aux.finish()} if aux is not None else {}
        decay = self._smooth(count)
        self.decisions += count
        self.optimizer_steps += len(norms)
        self.version += 1
        self._partial = False
        return dict(version=self.version, behavior_version=version, policy_lag=self.version - 1 - version,
                    stage=self.stage, rate=rate, rows=count, decisions=self.decisions,
                    learner_cache_releases=cache_releases,
                    device=str(self.device), micro_rows=fwd_micro if is_flat else plan.micro_rows,
                    target_rows=target_rows,
                    effective_rows=plan.effective_rows, optimizer_steps=len(norms),
                    steps_per_million=steps * 1e6 / count, ema_decay=decay,
                    gamma=plan.gamma, combat_lambda=plan.combat_lambda, macro_lambda=plan.macro_lambda,
                    loss=sum(torch.stack(losses).tolist()) / len(norms), peak_grad_norm=max(norms),
                    clipped_steps=sum(norm > 0.5 for norm in norms), grad_norm_steps=norms,
                    **extra, **probes.finish(), **_diagnostics(stats, torch.cat(ordered_practice)))

    def checkpoint(self):
        """Snapshot at a completed collection boundary without sharing mutable tensors."""
        if self._partial:
            raise RuntimeError("Cannot checkpoint a partial update")
        if self._vocab != self.learner.vocab:
            raise ValueError("Frozen vocabulary changed")
        extra = (dict(value_head=value_spec()) if getattr(self.learner.critic, "hl_gauss", False)
                 else {})
        if self.aux234:
            extra["aux234"] = self.aux.state_dict()
        return _snapshot(dict(
            schema=14, format=2, manifest=self.manifest, vocab=self._vocab,
            vocab_digest=_vocab_digest(self.manifest, self._vocab),
            seed=self.seed, plan=asdict(self.plan),
            stage=self.stage, rate=self.optimizer.param_groups[0]["lr"], version=self.version,
            decisions=self.decisions, optimizer_steps=self.optimizer_steps,
            raw=self.learner.state_dict(), ema=self.ema, optimizer=self.optimizer.state_dict(),
            behavior=self.behavior, behavior_version=self.behavior_version,
            rng=self.rng.get_state(), streams=self.streams, queues=self.queues, **extra))

    @classmethod
    def resume(cls, factory, state, *, manifest, device="cpu", micro_rows=None, aux234=False):
        if (state.get("schema"), state.get("format"), state.get("manifest")) != (14, 2, manifest):
            raise ValueError("Incompatible Schema 14 checkpoint or manifest")
        if ("vocab" not in state
                or state.get("vocab_digest") != _vocab_digest(manifest, state["vocab"])):
            raise ValueError("Invalid frozen vocabulary digest")
        plan = Plan(**state["plan"])
        if micro_rows is not None:
            plan = replace(plan, micro_rows=micro_rows)
        saved_aux = "aux234" in state
        if saved_aux and aux234 is False:
            raise ValueError("Auxiliary checkpoint requires explicit aux234 opt-in")
        run = cls(factory, seed=state["seed"], manifest=manifest, plan=plan, device=device,
                  aux234=aux234 if saved_aux else False)
        if saved_aux:
            run.aux.load_state_dict(state["aux234"])
        expected = value_spec() if getattr(run.learner.critic, "hl_gauss", False) else None
        if ("value_head" in state) != (expected is not None) or state.get("value_head") != expected:
            raise ValueError("Incompatible Schema 14 value head")
        if state["vocab"] != run._vocab:
            raise ValueError("Incompatible frozen vocabulary")
        run.version, run.stage = state["version"], state["stage"]
        run.decisions, run.optimizer_steps = state["decisions"], state["optimizer_steps"]
        count, rate, _ = plan.schedule(run.stage)
        if (any(type(n) is not int or n < 0 for n in (run.version, run.decisions, run.optimizer_steps))
                or not run.version * plan.initial_rows <= run.decisions <= run.version * count
                or run.decisions % plan.initial_rows
                or run.behavior_version != state["behavior_version"] or state["rate"] != rate
                or state["optimizer"]["param_groups"][0]["lr"] != rate
                or bool(run.optimizer_steps) != bool(state["optimizer"]["state"])
                or not (run.optimizer_steps * (4096 if plan.effective_rows == 8192 else plan.effective_rows)
                        <= 2 * run.decisions <= run.optimizer_steps * plan.effective_rows)):
            raise ValueError("Inconsistent scratch checkpoint counters, lag or rate")
        # Strict loads validate shadow and actor keys/shapes against the same factory.
        run.learner.load_state_dict(state["ema"])
        for name, tensor in run.learner.state_dict().items():
            run.ema[name].copy_(tensor)
        run.learner.actor.load_state_dict(state["behavior"])
        run.behavior = _snapshot(state["behavior"])
        run.learner.load_state_dict(state["raw"])
        # Adam casts moments to each parameter device and keeps its step counters on CPU.
        run.optimizer.load_state_dict(_snapshot(state["optimizer"]))
        if not saved_aux and aux234 is not False:
            # Upgrade a legacy learner after strict restoration, never the source file.
            from schema14_aux_training import Auxiliary
            run.aux = Auxiliary(run, aux234)
        run.rng.set_state(state["rng"].cpu())
        run.streams, run.queues = _snapshot(state["streams"]), _snapshot(state["queues"])
        return run
