"""Trainable public win head (s16-win-v1) and PPO update with macro lambda=0.98 and entropy=0.025.

100% checkpoint- and optimizer-compatible with existing win-v*.pt / win-v*.json sidecars.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import (
    COMBAT_ENTROPY,
    LEARNING_RATE,
    MACRO_ENTROPY,
    MACRO_LAMBDA,
    SHAPE,
    WIN_BCE_COEF,
    ensure_import_paths,
)

WIN_START_VERSION = 11392
WIN_FORMAT = "s16-win-v1"
WIN_SEAL_FORMAT = "s16-win-seal-v1"
WIN_FIRST_RECEIPT = "a949d9083c48303ba829b56b8ee8e8719fbcddd2366b58c5b2d0c7d0752aca2b"
STEPS_PER_UPDATE = 24
WIN_MODE = dict(
    first_update=WIN_START_VERSION + 1,
    source=WIN_FIRST_RECEIPT,
    macro_entropy=MACRO_ENTROPY,
    combat_entropy=COMBAT_ENTROPY,
    public_win_bce=WIN_BCE_COEF,
    actor_gradient=True,
    labels="fresh-resolved-only",
    state=WIN_FORMAT,
    decision="91031762-3af4-40d6-b6a1-50cbf63201c5",
    release="c36f5c1d-bd72-437f-9bba-14abdf9fd0dc",
)


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _canonical_json(obj: dict) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _write_exclusive(path: Path, blob: bytes) -> str:
    with path.open("xb") as handle:
        handle.write(blob)
        handle.flush()
        os.fsync(handle.fileno())
    return _sha256_bytes(blob)


@dataclass(frozen=True)
class LaneLabels:
    labels: torch.Tensor  # int8, -1 is masked
    tail: int
    trajectory: int


class WinHead(nn.Module):
    """Training-only public win-probability head on top of public actor context."""

    def __init__(self, *, width: int = 256, seed: int = 16):
        super().__init__()
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            self.net = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, public_context: torch.Tensor, *, train_actor: bool = False) -> torch.Tensor:
        if public_context.ndim != 2 or public_context.size(1) != self.net[0].in_features:
            raise ValueError("Bad public context shape")
        x = public_context if train_actor else public_context.detach()
        return self.net(x.float()).squeeze(-1).float()


@dataclass
class TrainingHead:
    head: WinHead
    optimizer: torch.optim.Adam
    steps: int = 0
    skipped: int = 0


def _check_clock(version: int, steps: int, skipped: int) -> None:
    _require(
        type(version) is int
        and version >= WIN_START_VERSION
        and type(steps) is int
        and steps >= 0
        and type(skipped) is int
        and skipped >= 0
        and steps + skipped == (version - WIN_START_VERSION) * STEPS_PER_UPDATE,
        "Bad win optimizer clock",
    )


def _check_tensor(t: torch.Tensor, shape: tuple[int, ...]) -> None:
    _require(
        type(t) is torch.Tensor
        and t.device.type == "cpu"
        and t.dtype == torch.float32
        and t.layout == torch.strided
        and t.shape == shape
        and not t.requires_grad
        and bool(t.isfinite().all()),
        "Invalid win tensor",
    )


def _validate_state(saved: dict, head: WinHead, version: int) -> None:
    _require(
        type(saved) is dict
        and set(saved) == {"format", "version", "steps", "head", "optimizer"}
        and saved["format"] == WIN_FORMAT
        and saved["version"] == version,
        "Invalid win sidecar",
    )
    opt, params, count = saved["optimizer"], saved["head"], saved["steps"]
    _require(type(opt) is dict and set(opt) == {"skipped", "slots"}, "Invalid win Adam schema")
    _check_clock(saved["version"], count, opt["skipped"])
    named = dict(head.named_parameters())
    slots = opt["slots"]
    _require(
        type(params) is dict
        and params.keys() == named.keys()
        and type(slots) is dict
        and set(slots) == (set(named) if count else set()),
        "Win parameter or slot names mismatch",
    )
    for name, param in named.items():
        _check_tensor(params[name], param.shape)
        if count:
            slot = slots[name]
            _require(
                type(slot) is dict and set(slot) == {"step", "exp_avg", "exp_avg_sq"},
                "Invalid win Adam fields",
            )
            _check_tensor(slot["step"], ())
            _check_tensor(slot["exp_avg"], param.shape)
            _check_tensor(slot["exp_avg_sq"], param.shape)
            _require(
                slot["step"].item() == count and bool((slot["exp_avg_sq"] >= 0).all()),
                "Invalid win Adam step or variance",
            )


def install(learner, saved: dict | None) -> None:
    """Attach WinHead + Adam optimizer to learner, restoring exact weights and Adam slots."""
    _require(not hasattr(learner, "win20"), "Win head already installed")
    version = learner.version
    device = next(learner.model.parameters()).device
    head = WinHead(seed=WIN_START_VERSION).to(device)
    branch = TrainingHead(head, torch.optim.Adam(head.parameters(), lr=LEARNING_RATE, eps=1e-5))
    if saved is None:
        _check_clock(version, 0, 0)
    else:
        _validate_state(saved, head, version)
        head.load_state_dict(saved["head"], strict=True)
        branch.steps = saved["steps"]
        branch.skipped = saved["optimizer"]["skipped"]
        if branch.steps:
            for name, param in head.named_parameters():
                branch.optimizer.state[param] = {
                    k: t.to("cpu" if k == "step" else device, copy=True)
                    for k, t in saved["optimizer"]["slots"][name].items()
                }
    learner.win20 = branch


def extract_state(learner) -> dict:
    """Return a validated detached CPU copy of the win head and its Adam state."""
    branch: TrainingHead = learner.win20
    opt = branch.optimizer
    named = dict(branch.head.named_parameters())
    _require(
        len(opt.param_groups) == 1
        and opt.param_groups[0]["lr"] == LEARNING_RATE
        and opt.param_groups[0]["eps"] == 1e-5
        and tuple(map(id, opt.param_groups[0]["params"])) == tuple(map(id, named.values()))
        and set(opt.state) == (set(named.values()) if branch.steps else set()),
        "Win Adam drift",
    )
    slots = {
        name: {k: t.detach().to("cpu", copy=True) for k, t in opt.state[p].items()}
        for name, p in named.items()
        if p in opt.state
    }
    saved = dict(
        format=WIN_FORMAT,
        version=learner.version,
        steps=branch.steps,
        head={k: p.detach().to("cpu", copy=True) for k, p in named.items()},
        optimizer=dict(skipped=branch.skipped, slots=slots),
    )
    _validate_state(saved, branch.head, learner.version)
    return saved


def sidecar_paths(train_dir: Path, version: int) -> tuple[Path, Path]:
    return train_dir / f"win-v{version}.pt", train_dir / f"win-v{version}.json"


def stage_win_state(train_dir: Path, version: int, obj: dict) -> str:
    """Save win-v{version}.pt exclusively and verify round-trip decode."""
    pt_path, seal_path = sidecar_paths(train_dir, version)
    _require(not seal_path.exists(), f"Win seal already exists: {seal_path}")
    buf = io.BytesIO()
    torch.save(obj, buf)
    payload = buf.getvalue()
    pin = _write_exclusive(pt_path, payload)
    loaded = torch.load(io.BytesIO(pt_path.read_bytes()), map_location="cpu", weights_only=True)
    _require(loaded["version"] == version and loaded["steps"] == obj["steps"], "Win roundtrip mismatch")
    return pin


def seal_win_state(
    train_dir: Path,
    version: int,
    receipt: str,
    pt_sha256: str,
    run_id: str,
    parent_receipt: str,
    steps: int,
) -> str:
    """Write win-v{version}.json binding the win head sidecar to the signed checkpoint receipt."""
    pt_path, seal_path = sidecar_paths(train_dir, version)
    _require(_sha256_bytes(pt_path.read_bytes()) == pt_sha256, "Changed win payload before seal")
    info = dict(
        format=WIN_SEAL_FORMAT,
        version=version,
        receipt=receipt,
        sha256=pt_sha256,
        run=run_id,
        parent=parent_receipt,
        steps=steps,
        mode=WIN_MODE,
    )
    return _write_exclusive(seal_path, _canonical_json(info))


def restore_win_state(train_dir: Path, version: int, receipt: str) -> dict | None:
    """Load and verify win-v{version}.pt + win-v{version}.json against trained-v{version}.s16.json."""
    if version == WIN_START_VERSION:
        return None
    pt_path, seal_path = sidecar_paths(train_dir, version)
    seal_bytes = seal_path.read_bytes()
    seal = json.loads(seal_bytes)
    pt_bytes = pt_path.read_bytes()
    ckpt_meta_bytes = (train_dir / f"trained-v{version}.s16.json").read_bytes()
    _require(_sha256_bytes(ckpt_meta_bytes) == receipt, "Checkpoint receipt mismatch")
    lineage = json.loads(ckpt_meta_bytes)["contract"]["lineage"]
    _require(
        seal.get("format") == WIN_SEAL_FORMAT
        and seal.get("version") == version
        and seal.get("receipt") == receipt
        and seal.get("sha256") == _sha256_bytes(pt_bytes)
        and seal.get("parent") == lineage["parent"]
        and 0 <= seal.get("steps", -1) <= STEPS_PER_UPDATE * (version - WIN_START_VERSION),
        f"Win sidecar linkage mismatch at v{version}",
    )
    obj = torch.load(io.BytesIO(pt_bytes), map_location="cpu", weights_only=True)
    _require(obj["steps"] == seal["steps"] and obj["version"] == version, "Win step mismatch")
    return obj


def _label_lane(lane: int, terminal: np.ndarray, episodes: list[dict], *, trajectory: int) -> LaneLabels:
    ensure_import_paths()
    from schema15.milestone_aux import extract_milestones

    offsets = np.flatnonzero(terminal).tolist()
    _require(len(offsets) == len(episodes), "Terminal and receipt counts differ")
    labels = torch.full((len(terminal),), -1, dtype=torch.int8, device="cpu")
    start = 0
    for i, (stop, receipt) in enumerate(zip(offsets, episodes, strict=True)):
        outcome = extract_milestones(
            receipt,
            expected_lane=lane,
            expected_trajectory=trajectory - len(episodes) + i,
        )
        _require(type(receipt.get("offset")) is int and receipt["offset"] == stop, "Receipt offset mismatch")
        if outcome is not None:
            labels[start : stop + 1] = int(outcome[-1])
        start = stop + 1
    return LaneLabels(labels, start, trajectory)


def _rollout_labels(batch) -> list[LaneLabels]:
    ensure_import_paths()
    from schema16.streams import unwrap

    _require(set(batch.lanes) == set(range(24)), "Incomplete S16 rollout")
    result = []
    for lane in range(24):
        row = batch.lanes[lane]
        base = unwrap(row["stream"], lane)
        _require(
            base["last_version"] == batch.version and len(row["terminal"]) == batch.count,
            "Unexpected behavior version or row count",
        )
        span = _label_lane(lane, row["terminal"], row["episodes"], trajectory=base["trajectory"])
        tail_rows = batch.count - span.tail
        _require(
            (tail_rows == 0) == (base["active"] is None)
            and base["step"] >= tail_rows
            and (span.tail == 0 or base["step"] == tail_rows),
            "Inconsistent open episode",
        )
        result.append(span)
    return result


def _pack_labels(spans: list[LaneLabels], perm: torch.Tensor, micro: int = 512) -> tuple[torch.Tensor, ...]:
    labels = torch.cat([span.labels for span in spans])
    _require(
        micro > 0 and len(labels) % micro == 0 and perm.shape == labels.shape,
        "Invalid training geometry",
    )
    return labels.to(perm.device).index_select(0, perm).split(micro)


def _ppo_loss(critic, logits, distributions, macro, choices, labels, diagnostics=None, *, temperature=1.0):
    ensure_import_paths()
    from schema14_value import WEIGHT

    behavior, adv, returns, remaining, start_logp, start_v = labels.unbind(1)
    scaled = logits if temperature == 1.0 else logits / temperature
    logs = scaled.log_softmax(1)
    chosen = logs.gather(1, choices[:, None]).squeeze(1)
    entropy = -(logs.exp() * logs.masked_fill(scaled.isneginf(), 0)).sum(1)
    log_ratio = chosen - start_logp
    ratio = log_ratio.exp()
    weight = (start_logp - behavior).exp()
    w_adv = weight * adv
    if diagnostics is not None:
        with torch.no_grad():
            choice = (logits.isfinite().sum(1) > 1).double()
            delta = (chosen - behavior).double()
            drift = log_ratio.double()
            w64 = (start_logp - behavior).double().exp()
            behavior_kl = delta.expm1() - delta
            large = drift > 1
            small = drift.masked_fill(large, 0)
            start_kl = torch.where(
                large, delta.exp() - w64 * (1 + drift), w64 * (small.expm1() - small)
            )
            prox_clipped = ((ratio - 1).abs() > 0.2).double()
            beh_clipped = ((delta.exp() - 1).abs() > 0.2).double()
            value_drift = (critic.expectation(distributions[0]).detach() - start_v).abs().double()
            values = torch.stack(
                (
                    torch.ones_like(choice),
                    choice,
                    entropy.double() * choice,
                    start_kl * choice,
                    behavior_kl * choice,
                    prox_clipped * choice,
                    beh_clipped * choice,
                    value_drift,
                ),
                1,
            )
            total = values.sum(0)
            domain = (values * macro[:, None].double()).sum(0)
            diagnostics.append(torch.stack((total, total - domain, domain)))
    surrogate = torch.minimum(ratio * w_adv, ratio.clamp(0.8, 1.2) * w_adv)
    bonus = torch.where(macro, MACRO_ENTROPY, COMBAT_ENTROPY) * entropy
    y = critic.labels(torch.cat((returns, remaining)))
    main, cont = (-(y * torch.cat(distributions).log_softmax(1)).sum(1)).chunk(2)
    loss = WEIGHT * (main + cont.masked_fill(macro, 0)) - surrogate - bonus
    return loss, ratio


@torch.no_grad()
def _targets(predictions, behavior, rewards, terminal, cuts, macro, successor):
    ensure_import_paths()
    from schema10_credit import standardize
    from schema14_credit import split_advantages

    n = len(rewards)
    terminal, cuts, macro = (np.asarray(a, dtype=bool) for a in (terminal, cuts, macro))
    successor = np.asarray(successor)
    start_logp, v, c = predictions.cpu().numpy().T
    combat = ~macro
    advantage, remaining = split_advantages(
        rewards,
        v[:n],
        np.where(terminal, 0, v[successor]),
        terminal,
        cuts,
        combat[:n],
        combat[successor],
        c[:n],
        np.where(terminal, 0, c[successor]),
        macro_lambda=MACRO_LAMBDA,
    )
    arrays = np.stack(
        (standardize(advantage, combat[:n]), v[:n] + advantage, remaining, start_logp[:n], v[:n]),
        1,
    )
    result = torch.cat((behavior[:, None], torch.from_numpy(arrays).to(predictions.device)), 1)
    iw = (result[:, 4] - result[:, 0]).double().exp()
    _require(
        bool(
            torch.isfinite(predictions).all()
            & torch.isfinite(result).all()
            & (result[:, 0] <= 1e-5).all()
            & (result[:, 4] <= 1e-5).all()
            & torch.isfinite(iw).all()
            & (iw > 0).all()
        ),
        "Nonfinite target pass or invalid importance weights",
    )
    return result


def _step(learner, batches, win_targets):
    ensure_import_paths()
    from schema16.learner import ppo

    branch: TrainingHead = learner.win20
    branch.optimizer.zero_grad(set_to_none=True)
    y = torch.cat(win_targets)
    count = int((y >= 0).sum())
    sums = []
    batches = tuple(batches)
    aux_labels = torch.cat([b.aux for b in batches])
    scale = ppo.aux_scale(aux_labels)
    learner.optimizer.zero_grad(set_to_none=True)
    checks = []
    bf16_cached = []
    for layer in learner._bf16_layers:
        if layer.weight.is_cuda:
            layer._bf16_w = layer.weight.detach().bfloat16()
            bf16_cached.append(layer)
    try:
        for batch, win in zip(batches, win_targets, strict=True):
            dense = batch.public.sparse.scatter() if batch.public.sparse is not None else None
            policy, distributions = learner.model(batch, dense)
            base, ratio = _ppo_loss(
                learner.model.critic,
                policy.logits,
                distributions,
                batch.public.macro,
                batch.choices,
                batch.targets,
                learner.diagnostics,
                temperature=learner.temperature,
            )
            tasks = learner.model.auxiliary(policy, batch, scale)
            loss = learner.controller.combine(base, tasks, learner.probe_params)
            if count:
                logits = branch.head(policy.context, train_actor=True)
                raw = (
                    F.binary_cross_entropy_with_logits(
                        logits, win.clamp_min(0).float(), reduction="none"
                    )
                    .masked_fill(win < 0, 0)
                    .sum()
                )
                sums.append(raw.detach())
            learner.losses.append(loss.detach().mean())
            ok = loss.isfinite().all() & ratio.isfinite().all() & batch.targets.isfinite().all()
            if count:
                ok = ok & raw.isfinite()
            for task_loss in tasks:
                ok = ok & task_loss.isfinite().all()
            checks.append(ok)
            objective = loss.sum() / len(aux_labels)
            if count:
                objective = objective + raw * (WIN_BCE_COEF / count)
                del raw
            objective.backward()
            del objective, dense, policy, distributions, loss, base, tasks, ratio
    finally:
        for layer in bf16_cached:
            layer._bf16_w = None

    if not torch.stack(checks).all():
        raise ValueError("Nonfinite loss, ratio or labels")
    norm = torch.nn.utils.clip_grad_norm_(learner.model.parameters(), 0.5, error_if_nonfinite=True)
    if count == 0:
        branch.skipped += 1
        head_norm = None
    else:
        head_norm = torch.nn.utils.clip_grad_norm_(
            branch.head.parameters(), 0.5, error_if_nonfinite=True
        ).detach()
        branch.optimizer.step()
        branch.steps += 1
    learner.optimizer.step()
    learner.norms.append(norm.detach())
    return count, torch.stack(sums).sum() if count else None, head_norm


def update(batch, learner, ema, monitor, *, device: str) -> dict:
    """Run one full S16 PPO + WinHead update on a collected 98,304-row rollout."""
    ensure_import_paths()
    from schema16.learner import (
        MICRO,
        _finite,
        freeze,
        mix,
        model,
        ppo,
        runner,
        stage,
        storage_bytes,
    )

    start = perf_counter()
    version = learner.version
    count, micro = batch.count, mix.MICRO
    n = count * mix.LANES
    effective = learner.rows_for_update(version + 1)
    _require(
        isinstance(learner, ppo.ScratchLearner)
        and isinstance(learner.model, model.PackedModel)
        and micro == MICRO
        and count == runner.PER_LANE
        and n == runner.ROWS
        and effective == 8192
        and learner.practice_lanes == 6
        and batch.version in (version, version - 1)
        and batch.generation == version
        and len(learner.model.actor.blocks) == SHAPE[0]
        and learner.model.actor.blocks[0].fc1.out_features == SHAPE[-1]
        and learner.model.actor.query.bf16,
        "Invalid S16 scratch geometry or lag",
    )
    practice = sum(r["practice"] for r in batch.lanes.values())
    replay = sum(r["replay"] for r in batch.lanes.values())
    _require(
        replay == batch.metrics["gap_seed_rows"]
        and min(practice, replay) >= 0
        and practice + replay <= learner.practice_lanes * count,
        "Invalid practice or seed accounting",
    )

    branch: TrainingHead = learner.win20
    _check_clock(version, branch.steps, branch.skipped)
    spans = _rollout_labels(batch)
    eligible = sum(int((span.labels >= 0).sum()) for span in spans)
    wins = sum(int((span.labels == 1).sum()) for span in spans)
    _require(0 < eligible <= n - practice - replay, "Unexpected win coverage")

    fixed = freeze(batch, learner, device)
    scores = [fixed.score(learner.model, at_start=True)]
    learner.begin_update()
    training, perm, predicted, macro_all = stage(batch, learner, monitor, device)
    terminal = batch.join("terminal")
    cuts, successor = runner.successors(terminal, count)
    behavior = torch.from_numpy(batch.join("logp")).to(device)
    labels = _targets(
        predicted, behavior, batch.join("reward"), terminal, cuts, macro_all.cpu().numpy(), successor
    )
    iw_stats = ppo.importance_stats(predicted[:n, 0], behavior, macro_all[:n])
    staging = perf_counter() - start
    training = mix.attach(training, labels, perm)
    win_labels = _pack_labels(spans, perm, micro)
    _require(
        len(win_labels) == len(training) and learner.optimizer.param_groups[0]["lr"] == LEARNING_RATE,
        "Win alignment or LR mismatch",
    )

    totals, norms = [], []
    schedule = mix.epochs(len(training), version, effective)
    steps = 0
    for _ in range(2):
        used = 0
        for _ in range(n // effective):
            monitor.check()
            ids = next(schedule)
            rows, total, grad = _step(
                learner, [training[i] for i in ids], [win_labels[i] for i in ids]
            )
            used += rows
            if rows:
                totals.append(total)
                norms.append(grad)
            steps += 1
        _require(used == eligible, "Win coverage changed within epoch")
        scores.append(fixed.score(learner.model))

    stats = learner.end_update()
    _require(
        next(schedule, None) is None
        and steps == STEPS_PER_UPDATE
        and learner.version == version + 1
        and stats["aux_microbatches"] * micro == 2 * n,
        "Incomplete S16 epochs",
    )
    _check_clock(learner.version, branch.steps, branch.skipped)
    bce = torch.stack(totals).sum() / (2 * eligible)
    _require(bool(bce.isfinite()), "Nonfinite win BCE")

    with torch.no_grad():
        _finite(branch, branch.head.state_dict())
        state = learner.model.state_dict()
        _finite(learner, state)
        runner.update_ema(ema, state, n, learner.ema5m)
        for name, track in (("ema", ema), ("ema5m", learner.ema5m)):
            if not (track and bool(torch.stack([torch.isfinite(x).all() for x in track.values()]).all())):
                raise ValueError(f"Nonfinite {name}")
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)

    return dict(
        version=version + 1,
        optimizer=learner.kind,
        win_head=dict(
            coefficient=WIN_BCE_COEF,
            eligible=eligible,
            wins=wins,
            masked=n - eligible,
            bce=float(bce),
            steps=len(norms),
            total_steps=branch.steps,
            grad_norm_max=float(torch.stack(norms).max()),
        ),
        macro_entropy_coef=MACRO_ENTROPY,
        combat_entropy_coef=COMBAT_ENTROPY,
        normuon_lr=learner.optimizer.param_groups[1]["lr"],
        policy_update=learner.controller.completed,
        aux_ramp=min(1, learner.controller.completed / 64),
        critic_only=False,
        terminal=int(terminal.sum()),
        macro_decisions=int(batch.join("macro").sum()),
        combat_decisions=int(n - batch.join("macro").sum()),
        **learner.metrics(),
        rows=n,
        steps=steps,
        epochs=2,
        nonfinite=0,
        micro=micro,
        target=2 * micro,
        lag=version - batch.version,
        panel_versions=fixed.versions,
        panel_choice_counts=fixed.counts,
        panel=scores,
        panel_bytes=storage_bytes(fixed),
        sampled_start_log_ratio=float((predicted[:n, 0] - behavior).mean()),
        ppo_reference="start",
        temperature=learner.temperature,
        importance_weights=iw_stats,
        aux=stats,
        lr=learner.optimizer.param_groups[0]["lr"],
        stage_and_target_s=staging,
        learner_s=perf_counter() - start,
        collect_s=batch.seconds,
        shard_bytes=batch.bytes,
        per_decision={k: v / n for k, v in batch.expansion.items()},
        practice=practice,
        seed_replay=replay,
        fresh=n - practice - replay,
        gap={k: v for k, v in batch.metrics.items() if k.endswith("_rows")},
    )
