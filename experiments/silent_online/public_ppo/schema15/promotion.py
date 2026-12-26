"""Promoted S15 learner, phase LR schedule, canonical checkpoint migration, and publish/restore.

Addresses the full promoted checkpoint and training-step contract separately
from SCRATCH-01 so live SCRATCH-01 sources and contracts stay untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch

from .macro_credit import DEFAULT_MACRO_CRITIC_LAMBDA, decoupled_targets, scale_optimizer_lr
from .manifest import HERE, execution_fingerprint, manifest_hash
from .milestone_aux import (
    DelayedMilestoneBuffer,
    ExtendedAuxController,
    MILESTONES,
    TOTAL_BUDGET,
    attach_milestone_head,
    clear_unlabeled_milestone_grads,
    milestone_aux_only_loss,
    milestone_scale,
)
from .model import SHAPES
from .normuon import Hybrid
from .overlap_runner import (
    COMPATIBLE_RESUME_EXECUTION_FINGERPRINTS,
    COMPATIBLE_RESUME_NATIVE_DIGESTS,
    ROWS,
    bundle,
    digest,
    state_fingerprint,
    training_sources,
    write_json,
)
from .packed_learner import Learner, aux_scale, ppo_loss, untimed
from .packed_model import PackedSchema15Model


PROMOTION_FORMAT = 2
EMA_EXCLUDED_PREFIXES = ("aux_heads.", "milestone_head.")
_REQUIRED_SOURCE_COMPONENTS = frozenset({"raw", "optimizer", "controller", "ema"})


def ema_shadow(model):
    """Build inference EMA shadow excluding learner-only aux and milestone heads."""
    return {
        k: v.clone()
        for k, v in model.state_dict().items()
        if not k.startswith(EMA_EXCLUDED_PREFIXES)
    }


def promotion_sources():
    """Bind stock training sources plus the additive promotion modules."""
    base = dict(training_sources())
    for name in ("macro_credit.py", "milestone_aux.py", "promotion.py"):
        base[name] = hashlib.sha256((HERE / name).read_text(encoding="utf8").encode()).hexdigest()
    return base


def _validate_bank_state(bank_state, version: int, practice_lanes: int):
    """Validate curriculum bank state against SCRATCH-01 fresh-only or real schema14_curriculum.Bank."""
    if practice_lanes == 0:
        expected = dict(generation=int(version), practice_lanes=0)
        if bank_state != expected:
            raise ValueError(f"Unexpected fresh-only bank state: {bank_state!r}")
        return bank_state
    from schema14_curriculum import Bank

    bank = Bank(bank_state, version)
    return bank.checkpoint()


@dataclass(frozen=True)
class PhaseConfig:
    """Checkpointed phase hyperparameters owned by ``PromotedLearner``."""

    phase: int = 1
    lr: float = 2e-4
    normuon_ratio: float = 1.0
    effective_rows: int = 4096
    rows_per_update: int = ROWS
    macro_critic_lambda: float = DEFAULT_MACRO_CRITIC_LAMBDA
    entropy_combat: float = 0.01
    entropy_macro: float = 0.05
    practice_lanes: int = 0

    def __post_init__(self):
        if type(self.phase) is not int or self.phase < 1:
            raise ValueError("Invalid phase index")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("Invalid phase LR")
        if not math.isfinite(self.normuon_ratio) or self.normuon_ratio <= 0:
            raise ValueError("Invalid NorMuon ratio")
        if type(self.rows_per_update) is not int or self.rows_per_update < 1:
            raise ValueError("Invalid rows_per_update")
        if (
            type(self.effective_rows) is not int
            or self.effective_rows < 1
            or (2 * self.rows_per_update) % self.effective_rows
        ):
            raise ValueError("effective_rows must evenly divide 2 * rows_per_update")
        if not math.isfinite(self.macro_critic_lambda) or not 0.0 <= self.macro_critic_lambda <= 1.0:
            raise ValueError("Invalid macro_critic_lambda")
        if not (0.0 <= self.entropy_combat <= 1.0 and 0.0 <= self.entropy_macro <= 1.0):
            raise ValueError("Invalid entropy coefficients")
        if type(self.practice_lanes) is not int or not 0 <= self.practice_lanes <= 24:
            raise ValueError("Invalid practice lane count")

    @property
    def normuon_lr(self):
        return float(self.lr) * float(self.normuon_ratio)

    @property
    def steps_per_update(self):
        return (2 * self.rows_per_update) // self.effective_rows

    def to_dict(self):
        return dict(
            phase=self.phase,
            lr=float(self.lr),
            normuon_ratio=float(self.normuon_ratio),
            effective_rows=self.effective_rows,
            rows_per_update=self.rows_per_update,
            macro_critic_lambda=float(self.macro_critic_lambda),
            entropy_combat=float(self.entropy_combat),
            entropy_macro=float(self.entropy_macro),
            practice_lanes=self.practice_lanes,
        )

    @classmethod
    def from_dict(cls, d):
        return cls(
            phase=int(d["phase"]),
            lr=float(d["lr"]),
            normuon_ratio=float(d["normuon_ratio"]),
            effective_rows=int(d["effective_rows"]),
            rows_per_update=int(d.get("rows_per_update", ROWS)),
            macro_critic_lambda=float(d["macro_critic_lambda"]),
            entropy_combat=float(d["entropy_combat"]),
            entropy_macro=float(d["entropy_macro"]),
            practice_lanes=int(d["practice_lanes"]),
        )


class PromotedLearner(Learner):
    """Promoted S15 learner executing real 4-task PPO+AUX+Milestone updates and phase LR control."""

    def __init__(
        self,
        model,
        *,
        phase: PhaseConfig | None = None,
        seed=15,
        temperature=1.0,
        total_budget=TOTAL_BUDGET,
        milestone_init_seed=515,
        buffer_kwargs=None,
    ):
        self.phase = phase or PhaseConfig()
        if not hasattr(model, "milestone_head"):
            attach_milestone_head(model, width=256, init_seed=milestone_init_seed)
        super().__init__(
            model,
            seed=seed,
            optimizer="normuon",
            normuon_lr=self.phase.normuon_lr,
            kickstart=False,
            temperature=temperature,
        )
        self.controller = ExtendedAuxController(seed, n_tasks=4, total_budget=total_budget)
        self.milestone_buffer = DelayedMilestoneBuffer(**(buffer_kwargs or {}))
        self.ema5m = ema_shadow(model)
        self.base_optimizer_steps = 0
        self.expected_base_optimizer_steps = 0
        self.promoted_base_optimizer_steps = 0
        self.milestone_optimizer_steps = 0
        self.promoted_from_version = 0
        self._update_steps = 0
        self._apply_phase_lr()

    def _apply_phase_lr(self):
        return scale_optimizer_lr(
            self.optimizer, self.phase.lr, normuon_ratio=self.phase.normuon_ratio
        )

    def set_phase(self, phase: PhaseConfig):
        """Transition cleanly to a new phase LR / effective_rows without losing moments."""
        self.phase = phase
        return self._apply_phase_lr()

    def targets(self, predictions, behavior, rewards, terminal, cuts, macro, successor):
        """Compute decoupled PPO + macro critic return targets using ``phase.macro_critic_lambda``."""
        return decoupled_targets(
            predictions,
            behavior,
            rewards,
            terminal,
            cuts,
            macro,
            successor,
            macro_critic_lambda=self.phase.macro_critic_lambda,
        )

    def begin_update(self):
        super().begin_update()
        self._update_steps = 0
        self._apply_phase_lr()

    def step(
        self,
        batches,
        *,
        milestone_targets=None,
        delayed=None,
        timer=untimed,
    ):
        """Execute a full 4-task effective-batch update (PPO + 3 AUX-02 + 4th MilestoneHead).

        - ``milestone_targets``: optional sequence of ``[B, 8]`` tensors aligned
          with ``batches`` (defaults to ``getattr(batch, "milestone", None)`` or
          all-masked zeros when absent).
        - ``delayed``: optional ``(public_batches, delayed_targets)`` tuple for
          auxiliary-only delayed backfill (recomputes current public contexts,
          never enters PPO/critic losses, and records normalized delayed probes).
        """
        batches = tuple(batches)
        if not batches:
            raise ValueError("Empty effective batch")
        labels = torch.cat([b.aux for b in batches])
        if len(labels) != self.phase.effective_rows:
            raise ValueError(
                f"Expected {self.phase.effective_rows} effective rows, got {len(labels)}"
            )
        scale = aux_scale(labels)

        if milestone_targets is None:
            m_list = [
                getattr(b, "milestone", b.aux.new_zeros((len(b.aux), 8))) for b in batches
            ]
        else:
            m_list = list(milestone_targets)
            if len(m_list) != len(batches):
                raise ValueError("milestone_targets length mismatch")
        m_all = torch.cat(m_list)
        m_scale = milestone_scale(m_all)
        has_inline_milestone = bool((m_scale > 0).any())
        has_delayed_milestone = False

        custom_entropy = not (
            math.isclose(self.phase.entropy_combat, 0.01, abs_tol=1e-12)
            and math.isclose(self.phase.entropy_macro, 0.05, abs_tol=1e-12)
        )

        self.optimizer.zero_grad(set_to_none=True)
        checks = []
        bf16_cached = []
        for layer in self._bf16_layers:
            if layer.weight.is_cuda:
                layer._bf16_w = layer.weight.detach().bfloat16()
                bf16_cached.append(layer)
        try:
            for batch, m_tgt in zip(batches, m_list, strict=True):
                with timer("scatter"):
                    dense = batch.public.sparse.scatter() if batch.public.sparse is not None else None
                with timer("forward"):
                    policy, distributions = self.model(batch, dense)
                    ppo, ratio = ppo_loss(
                        self.model.critic,
                        policy.logits,
                        distributions,
                        batch.public.macro,
                        batch.choices,
                        batch.targets,
                        self.diagnostics,
                        False,
                        temperature=self.temperature,
                        entropy_bonus=not custom_entropy,
                    )
                    if custom_entropy:
                        scaled = policy.logits if self.temperature == 1.0 else policy.logits / self.temperature
                        logs = scaled.log_softmax(1)
                        ent = -(logs.exp() * logs.masked_fill(scaled.isneginf(), 0)).sum(1)
                        ppo = ppo - torch.where(
                            batch.public.macro, self.phase.entropy_macro, self.phase.entropy_combat
                        ) * ent
                    tasks3 = self.model.auxiliary(policy, batch, scale)
                    m_task = self.model.milestone_head(policy.context, m_tgt, m_scale)
                    tasks = (*tasks3, m_task)
                with timer("probes"):
                    loss = self.controller.combine(ppo, tasks, self.probe_params)
                    self.losses.append(loss.detach().mean())
                    ok = loss.isfinite().all() & ratio.isfinite().all() & batch.targets.isfinite().all()
                    for t in tasks:
                        ok = ok & t.isfinite().all()
                    checks.append(ok)
                with timer("backward"):
                    (loss.sum() / len(labels)).backward()
                del dense, policy, distributions, loss, ppo, tasks, tasks3, m_task, ratio

            if delayed is not None:
                delayed_batches, delayed_targets = delayed
                if len(delayed_batches) != len(delayed_targets):
                    raise ValueError("Delayed batches and targets length mismatch")
                ramp = min(1.0, (self.controller.completed + 1) / 64)
                step_fraction = 1.0 / self.phase.steps_per_update
                for d_pub, d_tgt in zip(delayed_batches, delayed_targets, strict=True):
                    if len(d_tgt) == 0:
                        continue
                    d_dense = d_pub.sparse.scatter() if d_pub.sparse is not None else None
                    d_policy = self.model.policy(d_pub, d_dense)
                    d_loss, d_rows = milestone_aux_only_loss(
                        self.model.milestone_head,
                        d_policy.context,
                        d_tgt,
                        weight=self.controller.weights[3],
                        ramp=ramp,
                    )
                    if d_loss is not None:
                        has_delayed_milestone = True
                        self.controller.record_delayed_probe(
                            d_rows, self.probe_params, step_fraction=step_fraction
                        )
                        checks.append(d_loss.isfinite().all())
                        d_loss.backward()
                    del d_dense, d_policy, d_loss, d_rows
        finally:
            for layer in bf16_cached:
                layer._bf16_w = None

        has_milestone = has_inline_milestone or has_delayed_milestone
        with timer("adam"):
            if not torch.stack(checks).all():
                raise ValueError("Nonfinite loss, ratio, or labels")
            clear_unlabeled_milestone_grads(self.model, has_milestone)
            norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 0.5, error_if_nonfinite=True
            )
            self.optimizer.step()
        self.base_optimizer_steps += 1
        self._update_steps += 1
        if has_milestone:
            self.milestone_optimizer_steps += 1
        self.norms.append(norm.detach())
        return norm

    def end_update(self):
        if self._update_steps != self.phase.steps_per_update:
            raise ValueError(
                f"Expected {self.phase.steps_per_update} optimizer steps in update, got {self._update_steps}"
            )
        stats = self.controller.end_update()
        self.expected_base_optimizer_steps += self.phase.steps_per_update
        return stats


def promoted_components(learner: PromotedLearner, ema):
    return dict(
        raw=learner.model.state_dict(),
        optimizer=learner.optimizer.state_dict(),
        controller=learner.controller.state_dict(),
        ema=ema,
        ema5m=learner.ema5m,
        milestone_buffer=learner.milestone_buffer.state_dict(),
    )


def _exact_step(raw):
    """Return exact integer optimizer step without silent float truncation (rejects e.g. 96.5)."""
    if type(raw) is int:
        return raw
    if isinstance(raw, torch.Tensor) and raw.ndim == 0:
        val = raw.item()
        if type(val) is int:
            return val
        if type(val) is float and math.isfinite(val) and val.is_integer():
            return int(val)
    if type(raw) is float and math.isfinite(raw) and raw.is_integer():
        return int(raw)
    raise ValueError(f"Non-integral optimizer step: {raw!r}")


def promoted_clocks(learner: PromotedLearner, micro: int, *, allow_synthetic_rows: bool = False):
    state = learner.controller.state_dict()
    v = state["completed"]
    opt = learner.optimizer
    milestone_params = set(learner.model.milestone_head.parameters())
    rows_per_update = learner.phase.rows_per_update
    if not allow_synthetic_rows and (rows_per_update != ROWS or micro not in (256, 512)):
        raise ValueError("Production promoted checkpoints require rows_per_update=98304 and micro in (256, 512)")
    if (
        v != learner.version
        or learner.kickstart
        or learner.warmed
        or micro < 1
        or (2 * rows_per_update) % micro
        or type(opt) is not Hybrid
        or len(opt.param_groups) != 2
        or not math.isclose(opt.param_groups[0]["lr"], learner.phase.lr, rel_tol=0.0, abs_tol=1e-12)
        or opt.param_groups[0]["eps"] != 1e-5
        or not math.isclose(opt.param_groups[1]["lr"], learner.phase.normuon_lr, rel_tol=0.0, abs_tol=1e-12)
        or not math.isclose(opt.param_groups[1]["lr_scale"], learner.phase.normuon_lr / 5e-5, rel_tol=0.0, abs_tol=1e-12)
        or opt.param_groups[1].get("beta") != 0.8
        or not opt.param_groups[1].get("rms_matched")
        or state["controller"]["microbatches"] * micro != v * 2 * rows_per_update
        or learner.base_optimizer_steps != learner.expected_base_optimizer_steps
        or not (
            0
            <= learner.milestone_optimizer_steps
            <= learner.base_optimizer_steps - learner.promoted_base_optimizer_steps
        )
    ):
        raise ValueError("Invalid promoted learner clock")

    for p in learner.model.parameters():
        st = opt.state.get(p)
        actual = 0 if not st else _exact_step(st.get("step", 0))
        expected = learner.milestone_optimizer_steps if p in milestone_params else learner.base_optimizer_steps
        if actual != expected:
            raise ValueError(f"Optimizer step mismatch: expected {expected}, got {actual}")

    return dict(
        version=v,
        policy_updates=v,
        warmups=0,
        promoted_from_version=learner.promoted_from_version,
        promoted_base_optimizer_steps=learner.promoted_base_optimizer_steps,
        base_optimizer_steps=learner.base_optimizer_steps,
        expected_base_optimizer_steps=learner.expected_base_optimizer_steps,
        milestone_optimizer_steps=learner.milestone_optimizer_steps,
        phase=learner.phase.to_dict(),
        aux_ramp=min(1, v / 64),
    )


def publish_promoted(
    folder: Path,
    shape,
    micro: int,
    learner: PromotedLearner,
    ema,
    streams,
    bank_state,
    *,
    allow_synthetic_rows: bool = False,
):
    """Publish a canonical format-2 promoted checkpoint with verified component hashes and receipt."""
    from .native_actor import DLL

    folder.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    clock = promoted_clocks(learner, micro, allow_synthetic_rows=allow_synthetic_rows)
    version = clock["version"]
    if not shape or set(streams) != set(range(24 if version else 0)):
        raise ValueError("Wrong publication shape or streams")
    validated_bank = _validate_bank_state(bank_state, version, learner.phase.practice_lanes)

    path = folder / f"v{version}.pt"
    receipt = path.with_suffix(".json")
    if path.exists() or receipt.exists():
        raise FileExistsError(path)

    state = promoted_components(learner, ema)
    hashes = {k: state_fingerprint(v) for k, v in state.items()}
    contract = dict(
        schema=15,
        format=PROMOTION_FORMAT,
        training_sources=promotion_sources(),
        optimizer="normuon",
        kickstart=False,
        shape=list(shape),
        micro=micro,
        manifest=manifest_hash(),
        execution_fingerprint=execution_fingerprint(),
        bundle=bundle.SIGNATURE,
        native=digest(DLL),
        clock=clock,
        hashes=hashes,
        promotion=dict(
            milestones=list(MILESTONES),
            total_aux_budget=learner.controller.total_budget,
            macro_critic_lambda=learner.phase.macro_critic_lambda,
        ),
    )
    streams_json = json.dumps(streams, allow_nan=False, separators=(",", ":"))
    bank_json = json.dumps(validated_bank, allow_nan=False, separators=(",", ":"))
    payload = dict(
        state,
        contract=contract,
        streams=streams_json,
        bank=bank_json,
        rng=torch.get_rng_state(),
    )
    temp = path.with_suffix(".partial")
    with temp.open("xb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    temp.rename(path)
    result = dict(
        contract=contract,
        sha256=digest(path),
        bytes=path.stat().st_size,
        seconds=perf_counter() - started,
    )
    write_json(receipt, result)
    write_json(folder / "latest.json", dict(version=version, receipt=digest(receipt)))
    return result


def restore_promoted(
    folder: Path,
    shape,
    micro: int,
    learner: PromotedLearner,
    ema,
    *,
    allow_synthetic_rows: bool = False,
):
    """Verify and restore a format-2 promoted checkpoint including canonical optimizer, buffer, and bank."""
    from .native_actor import DLL

    started = perf_counter()
    latest = json.loads((folder / "latest.json").read_bytes())
    version = latest["version"]
    if type(version) is not int or version < 0:
        raise ValueError("Invalid promoted checkpoint version")
    path = folder / f"v{version}.pt"
    receipt = path.with_suffix(".json")
    if digest(receipt) != latest["receipt"]:
        raise ValueError("Invalid promoted receipt digest")
    info = json.loads(receipt.read_bytes())
    if digest(path) != info["sha256"]:
        raise ValueError("Invalid promoted checkpoint digest")

    payload = torch.load(path, map_location="cpu", weights_only=True)
    contract = payload["contract"]
    expected_components = set(promoted_components(learner, ema))
    if (
        contract != info["contract"]
        or contract.get("training_sources") != promotion_sources()
        or contract.get("optimizer") != "normuon"
        or contract.get("kickstart", False)
        or contract["schema"] != 15
        or contract["format"] != PROMOTION_FORMAT
        or contract["shape"] != list(shape)
        or contract["micro"] != micro
        or contract["manifest"] != manifest_hash()
        or contract.get("execution_fingerprint")
        not in ({execution_fingerprint()} | COMPATIBLE_RESUME_EXECUTION_FINGERPRINTS)
        or contract["bundle"] != bundle.SIGNATURE
        or contract["native"] not in ({digest(DLL)} | COMPATIBLE_RESUME_NATIVE_DIGESTS)
        or contract["clock"]["version"] != version
        or set(contract["hashes"]) != expected_components
        or payload["ema"].keys() != ema.keys()
        or payload["ema5m"].keys() != learner.ema5m.keys()
    ):
        raise ValueError("Incompatible promoted checkpoint")

    clock = contract["clock"]
    learner.set_phase(PhaseConfig.from_dict(clock["phase"]))
    learner.promoted_from_version = int(clock["promoted_from_version"])
    learner.promoted_base_optimizer_steps = int(clock["promoted_base_optimizer_steps"])
    learner.base_optimizer_steps = int(clock["base_optimizer_steps"])
    learner.expected_base_optimizer_steps = int(clock["expected_base_optimizer_steps"])
    learner.milestone_optimizer_steps = int(clock["milestone_optimizer_steps"])

    learner.model.load_state_dict(payload["raw"], strict=True)
    learner.optimizer.load_state_dict(payload["optimizer"])
    learner.controller.load_state_dict(payload["controller"])
    learner.milestone_buffer.load_state_dict(payload["milestone_buffer"])
    torch.set_rng_state(payload["rng"])
    for k, t in ema.items():
        t.copy_(payload["ema"][k])
    for k, t in learner.ema5m.items():
        t.copy_(payload["ema5m"][k])

    hashes = {k: state_fingerprint(v) for k, v in promoted_components(learner, ema).items()}
    if (
        hashes != contract["hashes"]
        or promoted_clocks(learner, micro, allow_synthetic_rows=allow_synthetic_rows) != clock
    ):
        raise ValueError("Restored promoted tensors or clocks differ")

    streams = {int(k): v for k, v in json.loads(payload["streams"]).items()}
    if set(streams) != set(range(24 if version else 0)) or any(
        s["lane"] != i for i, s in streams.items()
    ):
        raise ValueError("Missing or reordered streams")
    bank_state = _validate_bank_state(
        json.loads(payload["bank"]), version, learner.phase.practice_lanes
    )
    return (
        bank_state,
        streams,
        dict(hashes=hashes, clock=clock, seconds=perf_counter() - started),
    )


def _verify_source_checkpoint(source_folder: Path, shape, micro: int, *, expected_practice_lanes: int = 0):
    """Strictly verify source format-1 S15/SCRATCH-01 checkpoint contract, hashes, sources, and bank."""
    from .native_actor import DLL

    latest = json.loads((source_folder / "latest.json").read_bytes())
    version = latest["version"]
    if type(version) is not int or version < 0:
        raise ValueError("Invalid source checkpoint version")
    path = source_folder / f"v{version}.pt"
    receipt = path.with_suffix(".json")
    if digest(receipt) != latest["receipt"]:
        raise ValueError("Invalid source receipt digest")
    info = json.loads(receipt.read_bytes())
    if digest(path) != info["sha256"]:
        raise ValueError("Invalid source checkpoint digest")

    payload = torch.load(path, map_location="cpu", weights_only=True)
    contract = payload["contract"]
    src_sources = contract.get("training_sources")
    expected_repo_sources = training_sources()
    if (
        contract != info["contract"]
        or contract["schema"] != 15
        or contract["format"] != 1
        or contract.get("optimizer") != "normuon"
        or "kickstart" not in contract
        or contract["kickstart"] is not False
        or type(src_sources) is not dict
        or any(src_sources.get(k) != v for k, v in expected_repo_sources.items())
        or contract["shape"] != list(shape)
        or contract["micro"] != micro
        or contract["manifest"] != manifest_hash()
        or contract.get("execution_fingerprint")
        not in ({execution_fingerprint()} | COMPATIBLE_RESUME_EXECUTION_FINGERPRINTS)
        or contract["bundle"] != bundle.SIGNATURE
        or contract["native"] not in ({digest(DLL)} | COMPATIBLE_RESUME_NATIVE_DIGESTS)
    ):
        raise ValueError("Incompatible source checkpoint")

    src_clock = contract.get("clock")
    if (
        type(src_clock) is not dict
        or src_clock.get("version") != version
        or src_clock.get("policy_updates") != version
        or src_clock.get("warmups") != 0
        or type(src_clock.get("optimizer_steps")) is not int
        or src_clock["optimizer_steps"] < 0
    ):
        raise ValueError("Invalid source checkpoint clock")

    contract_hashes = contract.get("hashes")
    if type(contract_hashes) is not dict or not _REQUIRED_SOURCE_COMPONENTS.issubset(contract_hashes):
        raise ValueError("Missing mandatory source component hashes")
    if ("ema5m" in payload) != ("ema5m" in contract_hashes):
        raise ValueError("Inconsistent source ema5m presence and hash table")
    for comp_name, expected_hash in contract_hashes.items():
        if comp_name not in payload or state_fingerprint(payload[comp_name]) != expected_hash:
            raise ValueError(f"Corrupt source component: {comp_name}")

    # Cross-check source clock LR, optimizer steps, and controller microbatches against serialized state.
    src_ctrl = payload["controller"]
    if (
        type(src_ctrl) is not dict
        or src_ctrl.get("completed") != version
        or src_ctrl.get("controller", {}).get("microbatches", -1) * micro != version * 2 * ROWS
    ):
        raise ValueError("Source controller clock mismatch")

    src_opt = payload["optimizer"]
    src_groups = src_opt.get("param_groups")
    if (
        "lr" not in src_clock
        or "normuon_lr" not in src_clock
        or type(src_clock["lr"]) not in (int, float)
        or type(src_clock["normuon_lr"]) not in (int, float)
        or type(src_groups) is not list
        or len(src_groups) != 2
        or not src_groups[1].get("rms_matched")
        or float(src_clock["lr"]) != float(src_groups[0]["lr"])
        or float(src_clock["normuon_lr"]) != float(src_groups[1]["lr"])
        or float(src_groups[1]["lr_scale"]) != float(src_groups[1]["lr"]) / 5e-5
    ):
        raise ValueError("Source optimizer LR or Hybrid group mismatch")

    expected_steps = src_clock["optimizer_steps"]
    all_pids = [pid for g in src_groups for pid in g["params"]]
    if version > 0:
        for pid in all_pids:
            st = src_opt["state"].get(pid)
            if not st or "step" not in st or _exact_step(st["step"]) != expected_steps:
                raise ValueError("Source optimizer step count mismatch")
    elif src_opt["state"] and any(_exact_step(st.get("step", 0)) != 0 for st in src_opt["state"].values()):
        raise ValueError("Nonzero source optimizer steps at version 0")

    streams = {int(k): v for k, v in json.loads(payload["streams"]).items()}
    if set(streams) != set(range(24 if version else 0)) or any(
        s["lane"] != i for i, s in streams.items()
    ):
        raise ValueError("Missing or reordered source streams")
    _validate_bank_state(json.loads(payload["bank"]), version, expected_practice_lanes)
    return version, payload


def migrate_checkpoint(
    source_folder: Path,
    dest_folder: Path,
    *,
    shape=SHAPES[1],
    micro=512,
    phase: PhaseConfig | None = None,
    milestone_init_seed=515,
    total_budget=TOTAL_BUDGET,
    source_practice_lanes: int = 0,
    allow_synthetic_rows: bool = False,
):
    """Verify a format-1 S15/SCRATCH-01 checkpoint, promote it, canonicalize optimizer state, and publish."""
    if source_folder.resolve() == dest_folder.resolve():
        raise ValueError("Destination folder must be separate from source checkpoint folder")

    version, src = _verify_source_checkpoint(
        source_folder, shape, micro, expected_practice_lanes=source_practice_lanes
    )
    src_clock = src["contract"]["clock"]
    target_phase = phase or PhaseConfig(
        phase=1,
        lr=float(src_clock["lr"]),
        normuon_ratio=float(src_clock.get("normuon_lr", src_clock["lr"])) / float(src_clock["lr"]),
        effective_rows=4096,
        macro_critic_lambda=DEFAULT_MACRO_CRITIC_LAMBDA,
        practice_lanes=source_practice_lanes,
    )

    saved_rng = torch.get_rng_state()
    try:
        model = PackedSchema15Model(shape, bf16=False)
        attach_milestone_head(model, width=256, init_seed=milestone_init_seed)
        learner = PromotedLearner(
            model,
            phase=target_phase,
            seed=int(src["controller"]["controller"]["seed"]),
            total_budget=total_budget,
            milestone_init_seed=milestone_init_seed,
        )

        missing, unexpected = learner.model.load_state_dict(src["raw"], strict=False)
        expected_missing = {f"milestone_head.{k}" for k in learner.model.milestone_head.state_dict()}
        if set(missing) != expected_missing or unexpected:
            raise ValueError(
                f"Unexpected state_dict diff during migration: missing={missing}, unexpected={unexpected}"
            )

        src_opt = src["optimizer"]
        src_groups = src_opt["param_groups"]
        if len(src_groups) != 2 or not src_groups[1].get("rms_matched"):
            raise ValueError("Expected Hybrid NorMuon source optimizer")

        max_id = max(pid for g in src_groups for pid in g["params"])
        migrated_groups = [
            dict(
                src_groups[0],
                params=list(src_groups[0]["params"]) + list(range(max_id + 1, max_id + 5)),
                lr=float(target_phase.lr),
            ),
            dict(
                src_groups[1],
                params=list(src_groups[1]["params"]),
                lr=float(target_phase.normuon_lr),
                lr_scale=float(target_phase.normuon_lr / 5e-5),
            ),
        ]
        temp_opt_state = dict(state=src_opt["state"], param_groups=migrated_groups)
        learner.optimizer.load_state_dict(temp_opt_state)
        learner._apply_phase_lr()

        upgraded_ctrl = ExtendedAuxController.from_aux_controller(
            src["controller"], total_budget=total_budget
        )
        learner.controller.load_state_dict(upgraded_ctrl.state_dict())

        ema = ema_shadow(learner.model)
        if ema.keys() != src["ema"].keys():
            raise ValueError("Promoted EMA keys do not match source EMA keys")
        for k in ema:
            ema[k].copy_(src["ema"][k])

        if "ema5m" in src:
            if learner.ema5m.keys() != src["ema5m"].keys():
                raise ValueError("Promoted ema5m keys do not match source ema5m keys")
            for k in learner.ema5m:
                learner.ema5m[k].copy_(src["ema5m"][k])
        else:
            for k in learner.ema5m:
                learner.ema5m[k].copy_(ema[k])

        src_steps = int(src_clock["optimizer_steps"])
        learner.base_optimizer_steps = src_steps
        learner.expected_base_optimizer_steps = src_steps
        learner.promoted_base_optimizer_steps = src_steps
        learner.milestone_optimizer_steps = 0
        learner.promoted_from_version = version

        streams = {int(k): v for k, v in json.loads(src["streams"]).items()}
        bank_state = json.loads(src["bank"])
        if target_phase.practice_lanes != source_practice_lanes:
            # Explicit bank transition (e.g. fresh-only -> practice) requires a fresh target Bank.
            if target_phase.practice_lanes == 0:
                bank_state = dict(generation=version, practice_lanes=0)
            else:
                from schema14_curriculum import Bank

                bank_state = Bank(None, version).checkpoint()

        torch.set_rng_state(src["rng"])
        return publish_promoted(
            dest_folder,
            shape,
            micro,
            learner,
            ema,
            streams,
            bank_state,
            allow_synthetic_rows=allow_synthetic_rows,
        )
    finally:
        torch.set_rng_state(saved_rng)
