"""S16 scratch boundary. Accept caller-owned workers and already collected rollouts.

No trainer, device selection or live activation. S15 owns the two-epoch
schedule, targets, PPO loss, auxiliary controller, Hybrid optimizer and both
EMA updates. Only public forest, panel and cut collation differ.
"""

from time import perf_counter

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from . import forest, inference, model, streams
from .migration import MICRO, SHAPE

if "." in __package__:
    from ..schema15 import mix, overlap_runner as runner, packed_learner as ppo
    from ..schema15.gpu_benchmark import storage_bytes
else:
    from schema15 import mix, overlap_runner as runner, packed_learner as ppo
    from schema15.gpu_benchmark import storage_bytes


def _validate_lane(result, lane, version, count, fresh_only):
    """Reject malformed receipts and sidecars before the shared bank can advance."""
    base = streams.unwrap(result["stream"], lane)
    if base["last_version"] != version or ("practice" in base) == fresh_only:
        raise ValueError("Inconsistent S16 behavior or practice mode")
    for key, dtype in (
        ("choice", np.int64), ("logp", np.float32), ("reward", np.float32),
        ("macro", np.bool_), ("terminal", np.bool_), ("aux", np.float32),
    ):
        array = result[key]
        shape = (count, 12) if key == "aux" else (count,)
        if array.dtype != dtype or array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid S16 lane column {key}")
    cut = result["cut"]
    private = result["private"]
    practice, replay = result["practice"], result["replay"]
    if (
        (result["choice"] < 0).any() or (result["logp"] > 0).any()
        or (cut is None) != bool(result["terminal"][-1])
        or (cut is None) != (base["active"] is None)
        or private.ndim != 3 or private.shape[:2] != (2, count + int(cut is not None))
        or private.dtype != np.int16 or (private < 0).any()
        or type(practice) is not int or type(replay) is not int or min(practice, replay) < 0
        or practice + replay > (count if not fresh_only and lane < 6 else 0)
    ):
        raise ValueError("Inconsistent S16 lane, cut or practice accounting")
    if cut is not None:
        cut.validate()
        if cut.base.mode != int(base.get("practice", {}).get("active") is None):
            raise ValueError("S16 cut does not match the lane mode")


def _validate_panel(samples, lanes):
    for (lane, position), (d, logp) in samples.items():
        result = lanes[lane]
        chosen = result["choice"][position]
        d.validate()
        if (
            logp.dtype != np.float32 or logp.shape != (len(d.base.menu),) or len(logp) < 2
            or not np.isfinite(logp).all() or not 0 <= chosen < len(logp)
            or (logp > 0).any() or abs(np.exp(logp.astype(np.float64)).sum() - 1) > 2e-6
            or logp[chosen] != result["logp"][position] or d.macro != result["macro"][position]
        ):
            raise ValueError("Invalid S16 panel or sampled log probability")


class Groups:
    """Use S15's checked shared-memory barrier with externally supplied S16 peers."""

    def __init__(self, peers, monitor, bank):
        if len(peers) != 8 or {i for i, _ in peers.values()} != set(range(8)):
            raise ValueError("Expected all eight isolated S16 groups")
        self.procs, self.monitor, self.bank = peers, monitor, bank
        self.fresh_only = isinstance(bank, runner.FreshBank)
        self.shape = SHAPE
        self.streams = {}
        self._barrier = None

    def receive(self):
        for conn, message in runner.Groups.receive(self):
            if self._barrier is not None:
                version, count, target, pending = self._barrier
                group = self.procs[conn][0]
                owners = set(range(group, 24, 8))
                if isinstance(message, tuple):
                    lanes, desc, _, _, _, _ = message
                    if set(lanes) != owners or set(desc) != {
                        (i, start) for i in owners for start in range(0, count, target)
                    }:
                        raise ValueError("Unaligned S16 block keys")
                    for lane, result in lanes.items():
                        _validate_lane(result, lane, version, count, self.fresh_only)
                    pending.update(lanes)
                elif isinstance(message, dict):
                    if any(
                        i not in owners or type(pos) is not int or not 0 <= pos < count
                        for i, pos in message
                    ):
                        raise ValueError("Wrong S16 panel owner")
                    _validate_panel(message, pending)
                else:
                    raise ValueError("Unexpected S16 group reply")
            yield conn, message

    def collect(self, version, actor, count, target, temperature=1.0):
        generation = self.bank.generation
        if (
            self._barrier is not None or self.monitor.cancel.is_set()
            or type(version) is not int or version < 0
            or version not in (generation, generation - 1) or count != runner.PER_LANE
            or target != 2 * mix.MICRO or temperature != 1.0
            or not isinstance(actor, bytes) or not actor.startswith(inference.abi.MAGIC)
        ):
            raise ValueError("Unexpected S16 collector settings")
        self._barrier = version, count, target, {}
        try:
            batch = runner.Groups.collect(self, version, actor, count, target, temperature)
            if self.bank.generation != generation + 1:
                batch.close()
                error = ValueError("S16 bank failed to advance")
                self.monitor.failure = error
                self.monitor.cancel.set()
                raise error
            batch.generation = generation
            return batch
        finally:
            self._barrier = None


@torch.no_grad()
def snapshot(learner):
    """Export a stable CPU snapshot of the public policy at an update boundary."""
    version = learner.version
    learner.controller.state_dict()  # rejects an open update
    with torch.device("meta"):
        actor = model.Actor(SHAPE, bf16=True)
    state = learner.model.actor.state_dict()
    actor.load_state_dict(
        {k: v.detach().to(device="cpu", copy=True) for k, v in state.items()},
        strict=True, assign=True,
    )
    data = inference.export_actor(actor)
    if version != learner.version:
        raise RuntimeError("Publication overlapped an update")
    learner.controller.state_dict()
    return data


def freeze(batch, learner, device):
    rows, logs = zip(*(batch.samples[k] for k in sorted(batch.samples)), strict=True)
    padded = pad_sequence(
        [torch.from_numpy(a) for a in logs], batch_first=True, padding_value=-torch.inf
    )
    return ppo.FixedPanel.freeze(
        model.collate(rows).to(device).public,
        [d.base.bindings for d in rows],
        (batch.version, learner.version), batch.counts, padded.to(device),
        learner.model, temperature=learner.temperature,
    )


def training_batches(batch, version, pool, bounds):
    count, micro = batch.count, mix.MICRO
    macro = batch.join("macro")
    target = 2 * micro
    if batch.generation != version:
        raise ValueError("S16 training and collection generations disagree")
    for lanes, plan in mix.row_plan(count, version, macro):
        blocks, keys = [], []
        for i in lanes:
            practice = 0
            for j in range(0, count, target):
                block = batch.pop((i, j))
                if not isinstance(block, forest.ForestBlock):
                    raise ValueError("Expected an S16 forest")
                b = block.base
                if not np.array_equal(b.macro, batch.lanes[i]["macro"][j : j + target]):
                    raise ValueError("Domain order mismatch")
                if b.mode.shape != (target,) or not ((b.mode == 0) | (b.mode == 1)).all():
                    raise ValueError("Invalid S16 public play mode")
                practice += int((b.mode == 0).sum())
                batch.expansion.update(
                    packed_records=len(b.tag_ids), board_tokens=int(b.lengths.sum()),
                    board_pairs=int(b.lengths @ b.lengths), menu_tokens=int(b.menus.sum()),
                    menu_pairs=int(b.menus @ b.menus), context_fields=len(block.context.index),
                    action_fields=len(block.actions.index),
                )
                blocks.append(block)
                keys.append((version, int(i), j))
            if practice != batch.lanes[i]["practice"]:
                raise ValueError("S16 forest and practice receipt disagree")
        ids = plan.ravel()
        merged = forest.merge(blocks, keys, (ids // count // mix.GROUPS) * count + ids % count)
        del blocks, block, b
        choices, aux, private = mix.gather(batch, lanes, ids)
        if (
            not np.array_equal(merged.base.macro, macro[ids])
            or choices.dtype != np.int64 or choices.shape != ids.shape
            or (choices < 0).any() or (choices >= merged.base.menus).any()
            or aux.shape != (len(ids), 12) or aux.dtype != np.float32 or not np.isfinite(aux).all()
            or private.ndim != 3 or private.shape[:2] != (2, len(ids))
            or private.dtype != np.int16
        ):
            raise ValueError("Misaligned S16 training sidecars")
        for j in range(0, len(ids), target):
            pool.next_block()
            parts = tuple(
                bounds.check(merged.public(k, k + micro), f"group{lanes[0]}_{k}")
                for k in (j, j + micro)
            )
            sl = slice(j, j + target)
            c, p, a = pool.move((
                torch.from_numpy(choices[sl]),
                tuple(torch.from_numpy(x[sl]).long() for x in private),
                torch.from_numpy(aux[sl]),
            ))
            # Public and private tensors must never share a backing allocation.
            for pos, part in enumerate(pool.move(parts)):
                sub = slice(pos * micro, (pos + 1) * micro)
                yield ids[sl][sub], mix.PackedBatch(part, c[sub], tuple(x[sub] for x in p), a[sub], None)
        del merged


def stage(batch, learner, monitor, device):
    pool = mix.Transfers(device, prefetch=torch.device(device).type == "cuda")
    predicted, training, order = [], [], []
    try:
        for ids, sl in training_batches(batch, learner.version, pool, mix.Bounds()):
            monitor.check()
            predicted.append(ppo.target_pass(learner.model, sl, temperature=learner.temperature))
            training.append(sl)
            order.append(ids)
        ids = np.concatenate(order)
        if batch.blocks or not np.array_equal(np.sort(ids), np.arange(mix.LANES * batch.count)):
            raise ValueError("Lost S16 rollout rows")
        perm = torch.from_numpy(ids).to(device)
        outputs = torch.cat(predicted)
        outputs = torch.empty_like(outputs).index_copy_(0, perm, outputs)
        macro = batch.join("macro")
        cuts = []
        for i in range(mix.LANES):
            r = batch.lanes[i]
            if (r["cut"] is None) != bool(r["terminal"][-1]) or r["private"].shape[1] != (
                batch.count + int(r["cut"] is not None)
            ):
                raise ValueError("S16 cut and private bootstrap disagree")
            if r["cut"] is not None:
                cuts.append(r)
        if cuts:
            private = tuple(
                pad_sequence(
                    [torch.from_numpy(r["private"][k, -1]).long() for r in cuts], batch_first=True
                )
                for k in range(2)
            )
            rows = [r["cut"] for r in cuts]
            packed = model.collate(rows, private=private)
            boot = ppo.target_pass(
                learner.model, packed.to(device), temperature=learner.temperature
            )
            outputs = torch.cat((outputs, boot))
            macro = np.concatenate((macro, [d.macro for d in rows]))
        return training, perm, outputs, torch.from_numpy(macro).to(device)
    finally:
        pool.close()


def _finite(learner, state):
    by_device = {}
    tensors = list(state.values()) + [
        v for opt in learner.optimizer.state.values() for v in opt.values()
        if isinstance(v, torch.Tensor)
    ]
    for x in tensors:
        by_device.setdefault(x.device, []).append(torch.isfinite(x).all())
    if not all(torch.stack(checks).all() for checks in by_device.values()):
        raise ValueError("Nonfinite S16 weights or optimizer state")


def update(batch, learner, ema, monitor, *, device):
    """Consume one complete scratch rollout. All geometry is inherited from S15."""
    start = perf_counter()
    version = learner.version
    count, micro = batch.count, mix.MICRO
    n = count * mix.LANES
    effective = learner.rows_for_update(version + 1)
    if (
        not isinstance(learner, ppo.ScratchLearner) or not isinstance(learner.model, model.PackedModel)
        or learner.kickstart or learner.warmed or learner.anchor is not None
        or getattr(learner, "fading", None) or learner.shuffle_chunk != 8
        or micro != MICRO or count != runner.PER_LANE or n != runner.ROWS
        or batch.version not in (version, version - 1) or batch.generation != version
        or count % (2 * micro) or n % effective or learner.temperature != 1.0
        or learner.model.actor.blocks[0].fc1.out_features != SHAPE[-1]
        or len(learner.model.actor.blocks) != SHAPE[0] or not learner.model.actor.query.bf16
    ):
        raise ValueError("Invalid S16 scratch geometry or lag")
    practice = sum(r["practice"] for r in batch.lanes.values())
    replay = sum(r["replay"] for r in batch.lanes.values())
    if (
        replay != batch.metrics["gap_seed_rows"] or min(practice, replay) < 0
        or practice + replay > learner.practice_lanes * count
    ):
        raise ValueError("Invalid practice or seed accounting")
    fixed = freeze(batch, learner, device)
    scores = [fixed.score(learner.model, at_start=True)]
    learner.begin_update()
    training, perm, predicted, macro_all = stage(batch, learner, monitor, device)
    terminal = batch.join("terminal")
    cuts, successor = runner.successors(terminal, count)
    if len(predicted) != n + np.count_nonzero(cuts & ~terminal):
        raise ValueError("Missing or extra cut predictions")
    behavior = torch.from_numpy(batch.join("logp")).to(device)
    labels = ppo.targets(
        predicted, behavior, batch.join("reward"), terminal, cuts, macro_all.cpu().numpy(), successor
    )
    iw_stats = ppo.importance_stats(predicted[:n, 0], behavior, macro_all[:n])
    staging = perf_counter() - start
    training = mix.attach(training, labels, perm)
    schedule = mix.epochs(len(training), version, effective)
    steps = 0
    for _ in range(2):
        for _ in range(n // effective):
            monitor.check()
            learner.step([training[i] for i in next(schedule)])
            steps += 1
        scores.append(fixed.score(learner.model))
    stats = learner.end_update()
    if (
        next(schedule, None) is not None or steps * effective != 2 * n
        or stats["aux_microbatches"] * micro != 2 * n
    ):
        raise ValueError("Incomplete S16 epochs")
    with torch.no_grad():
        state = learner.model.state_dict()
        _finite(learner, state)
        runner.update_ema(ema, state, n, learner.ema5m)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return dict(
        version=version + 1, optimizer=learner.kind,
        normuon_lr=learner.optimizer.param_groups[1]["lr"],
        policy_update=learner.controller.completed, aux_ramp=min(1, learner.controller.completed / 64),
        critic_only=False, terminal=int(terminal.sum()), macro_decisions=int(batch.join("macro").sum()),
        combat_decisions=int(n - batch.join("macro").sum()), **learner.metrics(),
        rows=n, steps=steps, epochs=2, nonfinite=0, micro=micro, target=2 * micro,
        lag=version - batch.version, panel_versions=fixed.versions, panel_choice_counts=fixed.counts,
        panel=scores, panel_bytes=storage_bytes(fixed),
        sampled_start_log_ratio=float((predicted[:n, 0] - behavior).mean()),
        ppo_reference="start", temperature=learner.temperature, importance_weights=iw_stats,
        aux=stats, lr=learner.optimizer.param_groups[0]["lr"],
        stage_and_target_s=staging, learner_s=perf_counter() - start,
        collect_s=batch.seconds, shard_bytes=batch.bytes,
        per_decision={k: v / n for k, v in batch.expansion.items()},
        practice=practice, seed_replay=replay, fresh=n - practice - replay,
        gap={k: v for k, v in batch.metrics.items() if k.endswith("_rows")},
    )
