"""Bounded, paired continuations. Resume is supported at published generation boundaries."""

import json
import os
import sys
import tempfile
import time
import traceback
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path

from settings import (
    ACT_LISTS, DEFAULT_GAMMA, PATCH_RUNTIME, REPO, act_list_mode, discount_factor, positive_learning_rate, runtime_host,
)
from ppo_actor import Actor, Episode, EVAL_SEEDS, SAVE_RESTORE_ERRORS, combat_active
from encounter_replay import ReplayConfig, SeedReplayConfig, ReplayManager, SAVE_REPLAY_KIND, add_replay_arguments
from numeric import SCHEMA
from pipeline_state import (
    ACTORS, DEFAULT_MINIBATCH, HORIZON, LANES, MINIBATCH, EpisodeSteps, Rollout, paced_target, pacing_delay,
    act1_elite_bonus_value, actor_lanes, boundary_weights, resolve_act1_elite_bonus, sha,
)
from rollout import (
    native, manifest, host, root, certified_host, materialize_encounter, require_act3_boss1_signal,
    restore_game, selected_cards, snapshot_game,
)
import numpy as np
from behavior_weights import read_view
from checkpoint_files import publication_metadata

TRAIN_SEED = int(seed) if (seed := os.getenv("PUBLIC_TRAIN_SEED")) is not None else None
DIAGNOSTICS_INTERVAL = 16
MAX_SEGMENT_RESTORE_FAILURES = 2


def paced_trial(folder, *, target, schema, actors, save_backed, mode, pinned):
    """PERF-05 is restricted to isolated, lagged continuations."""
    flag = os.getenv("PUBLIC_PERF05")
    if flag is None:
        return False
    path = folder.resolve()
    if (flag != "1" or target != 2500 or schema != 13 or actors != 6 or not save_backed or not pinned
            or mode != "overlap" or path.name != "train"
            or path.parent.parent != REPO / "artifacts" / "perf05-runs"):
        raise ValueError("PUBLIC_PERF05 requires a private paced Schema 13 trial")
    return True


def paced_slots(memory):
    # Reserve 2 GiB above both supervisor floors for the additional active heaps.
    # Missing samples (cold start or overlap) retain the ordinary semaphore.
    return 6 if (memory and memory.get("available", 0) >= 5 * 2**30
                 and memory.get("commit_free", 0) >= 7 * 2**30) else 3


def defer_rollout(available, shard_bytes, *, commit_free=None):
    # Allow for the incoming batch, minibatch staging and desktop applications.
    # Under pressure we can spend part of the pacing interval
    # on sequential work without changing which policy generates the rollout.
    floor = shard_bytes + 5 * 2**30
    return available < floor or (commit_free is not None and commit_free < floor)


def full_diagnostics(version, resume, target, checkpoint_every, stopping, *, through=0):
    completed = version + 1
    return (
        SCHEMA < 10 or version == resume or stopping or completed <= through or completed == target
        or completed % checkpoint_every == 0 or completed % DIAGNOSTICS_INTERVAL == 0
    )


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def write_episode_receipts(stream, version, receipts):
    for receipt in receipts:
        for episode in receipt["episodes"]:
            stream.write(json.dumps(dict(version=version, **episode)) + "\n")


def checkpoint_snapshot(request, seed_pool):
    # Both snapshots must be taken at the idle actor barrier, before the next dispatch.
    return request("snapshot"), seed_pool.snapshot()


def verify_runtime(root):
    from schema10_features import PATCH_VOCAB

    record = root / "runtime.json"
    runtime = json.loads(record.read_text(encoding="utf-8-sig"))
    if SCHEMA == 11 and runtime.get("observation_schema") != 11:
        raise ValueError("Schema 11 requires a v0.114 runtime built with -Schema11")
    if SCHEMA >= 12 and runtime.get("observation_schema") not in (11, 12):
        raise ValueError("Schema 12 requires a v0.114 parity4 runtime")
    if runtime["patch"] != "v0.114.0" or sha(root / "lib/sts2.dll") != PATCH_VOCAB["game_sha256"]:
        raise ValueError("The runtime game assembly does not match the model catalog")
    if not (root / "client/artifacts/upstreams/sts2-cli/lib").samefile(root / "lib"):
        raise ValueError("Runtime assets point to a different game library")
    for file, digest in runtime["files"].items():
        if sha(root / file) != digest:
            raise ValueError(f"Runtime file changed: {file}")
    return {
        "host": sha(runtime_host(root, runtime)),
        "runtime_sha256": sha(record),
    }


def original_fields(obj):
    if isinstance(obj, list):
        return [original_fields(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    extra = {"potion_slots"} if "potions" in obj and "deck" in obj else set()
    if str(obj.get("id", "")).startswith("POWER."):
        extra.update(("visible", "display_amount"))
    return {k: original_fields(v) for k, v in obj.items() if k not in extra}


def replay_public(game, fork):
    """Reconstruct observation memory for an archived practice start."""
    game.reset(fork["specification"]["seed"])
    for command in fork["history"]:
        # Archived forks contain individual engine commands, including opening SMITH.
        game.features(native_menu=True)
        if game.phase == "card_select":
            indices = command["args"].get("indices", "")
            action = selected_cards(game._state, [int(i) for i in indices.split(",") if i],
                                    game._game._observation_digest())
        else:
            (action,) = [a for a in game._pending[1] if a.command() == command]
        game.dispatch(action)
    if fork["expected_digest"] not in (
        game._game._observation_digest(),
        native.digest(original_fields(game._state)),
    ):
        raise ValueError("Archived practice replay diverged")


class TimedActor(Actor):
    continue_selection_cuts = True
    lanes = actor_lanes(SCHEMA)

    def reset(self, j, split, index, *, fresh=False):
        lane = self.i * self.lanes + j
        practice = not fresh and split == "TRAIN" and self.panel and lane % 4 == 0
        kind = "PRACTICE" if practice else split
        replica_train = os.getenv("SILENT_REPLICA") and split == "TRAIN"
        prefix = "REPLICA1129" if replica_train else "TIME1129"
        overnight_train = split == "TRAIN" and os.getenv("SILENT_NIGHT_TARGET")
        if overnight_train:
            prefix = "NIGHT1130"
        training_seed = TRAIN_SEED if split == "TRAIN" else None
        if training_seed is not None:
            prefix = f"PPO{SCHEMA}_{training_seed}"
        seed = f"{prefix}_{kind}_{index:07d}"
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [
                    training_seed if training_seed is not None else
                    (41130 if overnight_train else (31129 if replica_train else 21129)),
                    1 if split == "TRAIN" else 2,
                    index,
                ]
            )
        )
        ep = Episode(seed, rng)
        if getattr(self.games[j], "poison_mask", False):
            self.games[j].poison_mask = False
        if practice:
            item = self.panel[(index // 24 * 6 + lane // 4) % len(self.panel)]
            replay_public(self.games[j], item["fork"])
            ep.source = item["fork"]["specification"]["seed"]
            ep.observe(self.games[j])
            self.episodes[j] = ep
        else:
            ep.source = seed
            self.reset_game(j, ep, split, fresh=fresh)
        ep.start_floor = ep.floors[0]
        mode = os.getenv("PUBLIC_POISON_MASK")
        if mode:
            from poison_mask import assigned
            game = self.games[j]
            game.poison_mask = assigned(mode, split, seed, not (ep.replayed or practice))
            game.poison_filtered = 0

    def finish(self, j, status):
        ep = self.episodes[j]
        r = super().finish(j, status)
        r.update(source=ep.source, start_floor=ep.start_floor)
        if os.getenv("PUBLIC_POISON_MASK"):
            game = self.games[j]
            r.update(poison_mask=game.poison_mask, poison_filtered=game.poison_filtered)
        return r

    def snapshot(self):
        lanes = []
        for j, ep in enumerate(self.episodes):
            if ep is None:
                lanes.append(None)
                continue
            data = {**vars(ep), "bosses": list(ep.bosses), "rng": ep.rng.bit_generator.state}
            if os.getenv("PUBLIC_POISON_MASK"):
                data.update(poison_mask=self.games[j].poison_mask, poison_filtered=self.games[j].poison_filtered)
            if "replay_candidate" in data:
                data["replay_candidate"] = materialize_encounter(data["replay_candidate"])
            lanes.append(
                dict(
                    **snapshot_game(self.games[j]),
                    ep=data,
                )
            )
            if SCHEMA >= 12:
                lanes[-1]["aux_backfill"] = self.aux_backfill[j].snapshot()
        return dict(lanes=lanes, ordinal=self.ordinal)

    def recover(self, data, restore_budget=None):
        self.ordinal = data["ordinal"].copy()
        for j, lane in enumerate(data["lanes"]):
            if lane:
                game = self.games[j]
                d = lane["ep"].copy()
                save_backed = "continue_save" in lane or d.get("replay_kind") == SAVE_REPLAY_KIND
                if save_backed and (self.replay_pool is None or not self.replay.save_backed):
                    continue
                try:
                    if save_backed and "continue_save" not in lane:
                        raise KeyError("continue_save")
                    restore_game(game, lane)
                except (SAVE_RESTORE_ERRORS if save_backed else (native.NativeError, TimeoutError)) as error:
                    if save_backed:
                        self.record_save_replay_failure(j, "restore", error)
                        if game._game.closed:
                            self.replace(j)
                        lane_id = self.lanes * self.i + j
                        index = self.ordinal[j] * LANES + lane_id
                        self.ordinal[j] += 1
                        self.reset(j, "TRAIN", index, fresh=True)
                        interrupted = Episode(d["seed"], None)
                        interrupted.__dict__.update(d)
                        self.recovery_receipts.append(dict(
                            interrupted.receipt("host_error"), error=str(error), phase="recover",
                            lane=lane_id, start_floor=d.get("start_floor"),
                        ))
                        continue
                    # The pinned bridge closes the session on RPC failure or digest divergence.
                    # Validation errors before the RPC and runtime identity mismatches are fatal.
                    if not game._game.closed or str(error) == "Native runtime identity mismatch":
                        raise
                    if restore_budget is None and not d.get("replayed"):
                        raise
                    lane_id = self.lanes * self.i + j
                    act = d["act"]
                    seed = lane["fork"]["specification"]["seed"]
                    detail = f"lane {lane_id}, seed {seed}, act {act}, floor {d['floors'][act - 1]}"
                    if restore_budget is not None and not restore_budget.acquire(block=False):
                        raise RuntimeError(f"Segment restore limit exceeded at {detail}") from error
                    print(f"Lane restore failed at {detail}: {error}. Replacing the host.",
                          file=sys.stderr, flush=True)
                    self.replace(j)
                    phase = "recover"
                    if restore_budget is not None:
                        index = self.ordinal[j] * LANES + lane_id
                        self.ordinal[j] += 1
                        self.reset(j, "TRAIN", index, fresh=True)
                        phase = "segment_restore"
                        print(f"Segment restore reset lane {lane_id} to fresh F1 seed {self.episodes[j].seed}.",
                              file=sys.stderr, flush=True)
                    interrupted = Episode(d["seed"], None)
                    interrupted.__dict__.update(d)
                    self.recovery_receipts.append(dict(interrupted.receipt("host_error"), error=str(error),
                                                       phase=phase, lane=lane_id,
                                                       start_floor=d.get("start_floor")))
                    continue
                if self.replay_pool is None:
                    d.pop("replay_candidate", None)
                    d.pop("replay_skip_encounter", None)
                elif not d.get("replayed"):
                    candidate = d.get("replay_candidate")
                    if candidate and (
                        ("continue_save" in candidate["game"]) != self.replay.save_backed
                        or self.replay.boss_only and game.progress()[2] != "Boss"
                    ):
                        d.pop("replay_candidate")
                    # A boundary written with different replay settings may resume mid-fight.
                    if "replay_candidate" not in d and combat_active(game):
                        d["replay_skip_encounter"] = (d["act"], d["floors"][d["act"] - 1])
                    d.setdefault("replay_candidate", None)
                pending = d.get("replay_map_save")
                if pending and (self.replay_pool is None or not self.replay.save_backed
                                or self.replay.boss_only and pending[2] != "Boss"):
                    d.pop("replay_map_save")
                if not self.act1_elite_bonus:
                    d.pop("act1_elite_floor", None)
                rng = np.random.default_rng()
                rng.bit_generator.state = d.pop("rng")
                ep = Episode(d["seed"], rng)
                ep.__dict__.update(d)
                ep.bosses = set(map(tuple, ep.bosses))
                ep.restore_boss_credit(d, game)
                if os.getenv("PUBLIC_POISON_MASK"):
                    game.poison_mask = d.get("poison_mask", False)
                    game.poison_filtered = d.get("poison_filtered", 0)
                self.episodes[j] = ep
                if SCHEMA >= 12:
                    self.aux_backfill[j].restore(ep.seed, lane.get("aux_backfill", []))

    def trim_idle_hosts(self):
        """Only issue this control after all lane threads have joined."""
        if self.save_replay_host is None:
            return 0
        for game in self.games:
            result = game._game._request({"cmd": "training_trim"})
            if result.get("type") != "trim_result" or result.get("success") is not True:
                raise RuntimeError("Training clone did not confirm memory trim")
        return len(self.games)

    def release_consumed_shards(self):
        """Drop older mappings after the previous update has been acknowledged."""
        publisher = self.shard_publisher
        if publisher is None:
            return 0
        # A disk fallback has no current mapping. Otherwise the most recent
        # mapping must remain readable for prefetch after the pacing wait.
        return publisher.begin(keep_latest=self.shard_info["shared"] is not None)

    def recycle(self):
        state = self.snapshot()
        for j in range(len(self.games)):
            self.replace(j)
        self.recover(state)
        return [game._game.process.pid for game in self.games]


def worker(i, folder, pipe, panel, resumed, restore_budget, replay, replay_pool, seed_replay, seed_pool,
           save_replay_host=None, act1_elite_bonus=0.0, half_speed=False, feedback_path=None, rollout_slots=None):
    try:
        import prior_withdrawal
        trim_hosts = half_speed and SCHEMA == 13 and save_replay_host is not None
        if trim_hosts:
            # Only the spawned actor and its training clones inherit these.
            os.environ["STS2_TRAINING_TRIM"] = "1"
            os.environ["DOTNET_GCConserveMemory"] = "9"
        with tempfile.TemporaryDirectory() as tmp:
            actor = TimedActor(i, tmp, folder, replay=replay, replay_pool=replay_pool,
                               seed_replay=seed_replay, seed_pool=seed_pool, save_replay_host=save_replay_host,
                               act1_elite_bonus=act1_elite_bonus)
            try:
                actor.panel = panel
                if SCHEMA == 13 and os.name == "nt" and os.getenv("PUBLIC_SCHEMA13_FASTWIRE") == "1":
                    from rollout_shard import ShardPublisher
                    from sparse_wire import library

                    if library() is not None:
                        actor.shard_publisher = ShardPublisher()
                actor.compress_combat = half_speed and SCHEMA == 13 and actor.shard_publisher is None
                recovery_seconds = 0.0
                reported_save_failures = dict(capture=0, restore=0)
                if resumed:
                    started = time.perf_counter()
                    actor.recover(resumed, restore_budget)
                    recovery_seconds = time.perf_counter() - started
                while msg := pipe.recv():
                    mode, *args = msg
                    if mode in ("train", "train_six"):
                        header, view = args
                        rollout = Rollout(header["rollout_id"], header["behavior_version"], header["behavior_sha"])
                        rollout.validate(header, i)
                        started = time.perf_counter()
                        if view is None:
                            w = read_weights(folder, rollout.behavior_version, rollout.behavior_sha)
                        else:
                            w = read_view(folder / f"v{rollout.behavior_version:03d}.npz", rollout.behavior_sha, view)
                        weights_seconds = time.perf_counter() - started
                        queued = time.perf_counter()
                        with rollout_slots if mode == "train" and rollout_slots is not None else nullcontext():
                            slot_wait = time.perf_counter() - queued
                            if feedback_path is not None:
                                from expert_stream import Offer
                                offer = Offer(feedback_path, i, actor.lanes, HORIZON, rollout.rollout_id)
                                episodes = actor.collect(rollout.rollout_id, w, rollout=rollout, offer=offer)
                            else:
                                episodes = actor.collect(rollout.rollout_id, w, rollout=rollout)
                            if trim_hosts:
                                trim_start = time.perf_counter()
                                trimmed = actor.trim_idle_hosts()
                        result = dict(**rollout.header(i), episodes=episodes, completed=time.perf_counter(),
                                      shard=actor.shard_info, timing=actor.timing,
                                      prior_scales=prior_withdrawal.read(w),
                                      inference_batches=actor.inference_batches,
                                      replay_restore_seconds=sum(actor.replay_restore_seconds),
                                      recovery_seconds=recovery_seconds, weights_seconds=weights_seconds)
                        if SCHEMA == 13:
                            from schema13_native import panel_status

                            result["panel_status"] = panel_status()
                        if trim_hosts:
                            result.update(idle_trim_hosts=trimmed, idle_trim_seconds=result["completed"] - trim_start,
                                          slot_wait=slot_wait)
                        if feedback_path is not None:
                            result["expert_offer"] = offer.status
                        if save_replay_host is not None:
                            for phase, reported in reported_save_failures.items():
                                total = sum(counter[phase] for counter in actor.save_replay_failures)
                                result[f"replay_save_{phase}_failures"] = total - reported
                                reported_save_failures[phase] = total
                        recovery_seconds = 0.0
                    elif mode == "snapshot":
                        result = actor.snapshot()
                    elif mode == "release_consumed":
                        result = actor.release_consumed_shards()
                    elif mode == "recycle":
                        result = actor.recycle()
                    else:
                        result = actor.evaluate(read_weights(folder, *args))
                    pipe.send((True, result))
            finally:
                if actor.shard_publisher is not None:
                    actor.shard_publisher.close()
                actor.close()
    except BaseException:
        pipe.send((False, traceback.format_exc()))


def read_weights(folder, version, expected_sha):
    path = folder / f"v{version:03d}.npz"
    if sha(path) != expected_sha:
        raise ValueError(f"Invalid behavior weight SHA for version {version}")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def regroup_actors(actors, lanes):
    """Keep the saved games and seed ordinals in global lane order across actor layouts."""
    games = [game for actor in actors for game in actor["lanes"]]
    ordinals = [ordinal for actor in actors for ordinal in actor["ordinal"]]
    if len(games) != LANES or len(ordinals) != LANES:
        raise ValueError("Invalid checkpoint lane count")
    return [dict(lanes=games[i:i + lanes], ordinal=ordinals[i:i + lanes])
            for i in range(0, LANES, lanes)]


def read_rollout_shard(path, *, compact=False, map_boards=False, shared=None):
    from rollout_shard import shard_source

    if SCHEMA >= 12:
        from schema12_aux import AUX_FIELDS, BACKFILL_FIELDS
    else:
        AUX_FIELDS = BACKFILL_FIELDS = ()
    keys = (
        "action", "logp", "value", "reward", "next_v", "done", "cut", "lane", "seed", "episode_step", "parts",
        "offsets", "x", "a", "xo", "ao", "schema", "p", "version", "rollout_id", "behavior_version",
        "behavior_sha", "actor_id",
    )
    if SCHEMA >= 10:
        keys += ("combat", "macro_v", "next_combat", "next_macro_v")
    with shard_source(path, shared) as source, np.load(source) as shard:
        optional = ("step_limit", "origin", "act1_elite_clear", *BACKFILL_FIELDS,
                    "pf_x", "pf_xo", "pf_a", "pf_ao", "pf_id", "pf_dead", "pf_hp")
        fields = (*keys, *AUX_FIELDS, *(key for key in optional if key in shard))
        if SCHEMA == 13 and "sx" in shard:
            from rollout_shard import read_documents
            from sparse_wire import SparseBoard

            data = {key: shard[key] for key in fields if key not in ("x", "a")}
            # Both sets of documents own their immutable bytes after the
            # mapping closes, including action records used by native gather.
            data["compact_x"] = [SparseBoard(doc) for doc in read_documents(source, shard, "sx", data["xo"])]
            data["documents_a"] = read_documents(source, shard, "a", data["ao"])
        elif map_boards and SCHEMA == 13:
            from rollout_shard import read_boards

            data = {key: shard[key] for key in fields if key != "x"}
            data["x"] = read_boards(source, shard)
        else:
            data = {key: shard[key] for key in fields}
    if compact and "compact_x" not in data:
        from rollout_shard import TrainingBoard, document_views

        data["compact_x"] = [TrainingBoard.pack(doc) for doc in document_views(data.pop("x"), data["xo"])]
    return data


def release_training_cache(paced, memory):
    # Leave headroom before the supervisor's 3 GiB physical / 5 GiB commit
    # stops. At full speed retain warm caches while both margins are healthy.
    return paced or memory["available"] < 4.5 * 2**30 or memory["commit_free"] < 7.5 * 2**30


def release_idle_cache(torch):
    """Drop unoccupied GPU and pinned transfer buffers at a synchronized update boundary."""
    started = time.perf_counter()
    before = torch.cuda.memory_reserved()
    torch.cuda.empty_cache()
    metrics = dict(released_device_cache_bytes=before - torch.cuda.memory_reserved())
    release_host = getattr(getattr(torch, "accelerator", None), "empty_host_cache", None)
    if release_host is not None:
        stats = getattr(torch.cuda.memory, "host_memory_stats", None)
        pinned = stats().get("allocated_bytes.current") if stats else None
        release_host()
        if pinned is not None:
            metrics["released_host_cache_bytes"] = pinned - stats()["allocated_bytes.current"]
    metrics["learner_cache_release_seconds"] = time.perf_counter() - started
    return metrics


def learner(folder, resume, warm_start_ema=None, *, warm_start_pair=None, lagged=False, bf16=False, device="cuda",
            act1_elite_bonus=0.0):
    import torch
    from ppo_learner import adam_optimizer, save, save_behavior, update
    from service import Net, load

    torch.manual_seed(1129 if TRAIN_SEED is None else TRAIN_SEED)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    actors = LANES // actor_lanes(SCHEMA)
    if device == "cuda":
        if os.getenv("PUBLIC_DETERMINISTIC_GPU") == "1":
            torch.use_deterministic_algorithms(True)
        if not (torch.version.hip and "9070 XT" in torch.cuda.get_device_name(0)):
            raise ValueError("The ROCm learner requires an RX 9070 XT")
        if bf16 and not torch.cuda.is_bf16_supported():
            raise ValueError("This device does not support BF16")
    elif device == "cpu" and not bf16:
        torch.use_deterministic_algorithms(True)
    else:
        raise ValueError("Unsupported learner device or precision")
    net = Net().to(device)
    checkpoint = None
    legacy_fields = False
    if resume:
        with np.load(folder / f"v{resume:03d}.npz") as f:
            checkpoint = dict(f)
        if SCHEMA == 11:
            from schema11_model import compatible_fields

            old_fields = checkpoint["ema__fields"]
            checkpoint["ema__fields"] = compatible_fields(old_fields)
            legacy_fields = checkpoint["ema__fields"] is not old_fields
        load(net, checkpoint)
    if SCHEMA >= 10:
        from schema10_torch import EMA

        if warm_start_pair:
            from schema13_model import load_weights

            if resume or warm_start_ema or SCHEMA != 13:
                raise ValueError("A paired warm start requires a new Schema 13 run")
            with np.load(warm_start_pair, allow_pickle=False) as archive:
                load(net, archive)
                shadow = load_weights(archive, ema=True)
                checkpoint = dict(ema_steps=0, **{f"ema__{key}": shadow[key] for key, _ in net.named_parameters()})
        elif warm_start_ema:
            model = import_module(f"schema{SCHEMA}_model")
            with np.load(warm_start_ema, allow_pickle=False) as archive:
                load(net, model.ema_warm_start(archive, net.width, net.heads, net.layers,
                                              seed=1129 if TRAIN_SEED is None else TRAIN_SEED))
        ema = EMA(net, checkpoint)
        if warm_start_pair:
            del shadow, checkpoint
    else:
        ema = None
    lr = os.getenv("PUBLIC_LR")
    saved = torch.load(folder / f"opt-{resume}.pt", map_location="cpu", weights_only=False) if resume else None
    from critic_local import training_mode
    critic_mode = training_mode(saved)
    opt = adam_optimizer(net.parameters(), saved["adam"] if resume else None,
                         learning_rate=positive_learning_rate(lr) if lr is not None else None)
    from online_prefight import ENABLED as prefight_enabled, setup_head
    if prefight_enabled:
        setup_head(net, opt, saved)
    elif saved and "prefight" in saved:
        raise ValueError("This checkpoint requires PUBLIC_PREFIGHT_HEAD=1")
    rng = np.random.default_rng(
        (18041 if os.getenv("SILENT_REPLICA") else 8041)
        if TRAIN_SEED is None else np.random.SeedSequence([TRAIN_SEED, 8041])
    )
    gen = resume
    seen = EpisodeSteps()
    decisions = 0
    if resume:
        if legacy_fields:
            field_state = opt.state[net.fields]
            for name in ("exp_avg", "exp_avg_sq"):
                field_state[name] = torch.nn.functional.pad(field_state[name], (0, 0, 0, 1))
        seen = EpisodeSteps.restore(saved)
        rng.bit_generator.state = saved["numpy"]
        torch.set_rng_state(saved["cpu"])
        if device == "cuda":
            torch.cuda.set_rng_state(saved["gpu"])
        decisions = saved["decisions"]
        if saved["generation"] != gen or decisions < gen * LANES or decisions % LANES:
            raise ValueError("Invalid optimizer checkpoint generation or decision count")
        if ema is not None and ema.steps != saved.get("ema_steps", resume * 24):
            raise ValueError("EMA step count does not match the optimizer checkpoint")
        del saved, checkpoint
    start_view = None
    if resume:
        start_sha = sha(folder / f"v{gen:03d}.npz")
    elif SCHEMA >= 11:
        start_view = save_behavior(net, folder, 0, ema=ema)
        start_sha = start_view["sha"]
    else:
        start_sha = save(net, folder, 0, ema=ema)
    pins = boundary_weights(folder, json.loads((folder / f"boundary-{resume}.json").read_text()), resume) if resume else None
    expected = Rollout(gen, gen - 1, pins["previous"]["sha256"]) if pins else Rollout(gen, gen, start_sha)
    current_sha = start_sha
    print(json.dumps(dict(sha=start_sha, behavior_view=start_view, adam_states=len(opt.state),
                          ema_steps=ema.steps if ema else None, learning_rate=opt.param_groups[0]["lr"])), flush=True)
    from concurrent.futures import ThreadPoolExecutor
    from threading import BoundedSemaphore

    pool = ThreadPoolExecutor(4)
    compact_reads = BoundedSemaphore(2)

    def prefetch(path, compact, shared):
        if compact:
            # Limit concurrent scans and temporary allocations under pressure.
            with compact_reads:
                return read_rollout_shard(path, compact=True, map_boards=True, shared=shared)
        return read_rollout_shard(path, map_boards=True, shared=shared)

    inbox = None
    prefetched = {}
    gpu_timing = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2)) if SCHEMA >= 11 and device == "cuda" else None
    for line in sys.stdin:
        incoming = None
        command = json.loads(line)
        cmd = command["mode"]
        if cmd == "done":
            pool.shutdown()
            break
        if cmd == "prefetch":
            index = command["actor_id"]
            if not 0 <= index < actors or index in prefetched:
                raise ValueError(f"Unexpected or duplicate shard for rollout {gen}, actor {index}")
            expected.validate(command, index)

            prefetched[index] = pool.submit(prefetch, folder / f"g{gen:03d}-actor{index:02d}.npz",
                                             command.get("compact", False), command.get("shared"))
            result = {}
        elif cmd == "save":
            destination = folder / f"opt-{gen}.pt"
            torch.save(
                dict(
                    critic_refresh=critic_mode,
                    adam=opt.state_dict(),
                    **(dict(prefight=opt.prefight.state_dict(), prefight_adam=opt.prefight_adam.state_dict())
                       if prefight_enabled else {}),
                    numpy=rng.bit_generator.state,
                    cpu=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state() if device == "cuda" else None,
                    generation=gen,
                    decisions=decisions,
                    ema_steps=ema.steps if ema is not None else None,
                    episode_steps=seen.last,
                ),
                destination.with_suffix(".tmp"),
            )
            destination.with_suffix(".tmp").replace(destination)
            result = dict(generation=gen)
        elif cmd == "update":
            if command["rollout_id"] != gen:
                raise ValueError(f"Unexpected learner update for rollout {command['rollout_id']}, expecting {gen}")
            diagnostics = command["diagnostics"]
            if command.get("prime_next"):
                if not lagged or SCHEMA != 13 or command.get("paced") or command.get("feedback"):
                    raise ValueError("Invalid next-rollout overlap")
                from ppo_overlap import Incoming
                incoming = Incoming(Rollout(gen + 1, gen, current_sha), actors, folder, prefetch, pool)
                transfer = pool.submit(incoming.receive, sys.stdin)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            behavior_net = None
            if diagnostics and expected.behavior_version != gen:
                from copy import deepcopy

                behavior_net = deepcopy(net).requires_grad_(False)
                load(behavior_net, read_weights(folder, expected.behavior_version, expected.behavior_sha))
            args = dict(ema=ema, diagnostics=diagnostics, rollout=expected, behavior_net=behavior_net, bf16=bf16,
                        act1_elite_bonus=act1_elite_bonus)
            if feedback := command.get("feedback"):
                if inbox is None:
                    from expert_learning import Inbox
                    inbox = Inbox(feedback["path"])
                args["expert_pairs"] = inbox.take(gen, shadow=feedback["mode"] == "shadow")
            if gpu_timing:
                gpu_timing[0].record()
            if os.environ.get("PUBLIC_PROFILE") and gen == int(os.environ["PUBLIC_PROFILE"]):
                import cProfile
                profiler = cProfile.Profile()
                result = profiler.runcall(
                    update, prefetched, gen, net, opt, seen, rng, **args,
                )
                profiler.dump_stats(str(folder / f"learner-{gen}.prof"))
            else:
                result = update(prefetched, gen, net, opt, seen, rng, **args)
            if feedback:
                result["expert_inbox"] = dict(inbox.counts)
                result.setdefault("expert_rows", 0)
            result["learning_rate"] = opt.param_groups[0]["lr"]
            result["horizon"], result["minibatch"] = HORIZON, MINIBATCH
            decisions += result["unique"]
            if gpu_timing:
                gpu_timing[1].record()
            gen += 1
            checkpoint_started = time.perf_counter()
            if SCHEMA >= 11:
                view = save_behavior(net, folder, gen, ema=ema, prior_scales=command.get("prior_scales"))
                result.update(sha=view["sha"], behavior_view=view)
                if gpu_timing:
                    result["gpu_update_seconds"] = gpu_timing[0].elapsed_time(gpu_timing[1]) / 1000
            else:
                result["sha"] = save(net, folder, gen, ema=ema)
            expected = Rollout(gen, gen - 1, current_sha) if lagged else Rollout(gen, gen, result["sha"])
            current_sha = result["sha"]
            if SCHEMA >= 10:
                result.update(
                    update_seconds=checkpoint_started - started,
                    weights_checkpoint_seconds=time.perf_counter() - checkpoint_started,
                )
            if device == "cuda":
                result.update(
                    vram_peak_allocated=torch.cuda.max_memory_allocated(),
                    vram_peak_reserved=torch.cuda.max_memory_reserved(),
                )
                if SCHEMA == 13 and os.name == "nt":
                    from ppo_long import system_memory
                    memory = system_memory()
                    if release_training_cache(command.get("paced", False), memory):
                        result.update(release_idle_cache(torch))
                        result["cache_release_headroom"] = memory
        else:
            raise ValueError(f"Unexpected learner command {cmd!r}")
        if incoming is not None:
            result.update(incoming.progress())
        print(json.dumps(result, allow_nan=False), flush=True)
        if incoming is not None:
            transfer.result()
            if prefetched:
                raise RuntimeError("Rollout shards were not consumed")
            prefetched = incoming.finish(expected)


def run(
    folder, panel_file=None, resume=0, checkpoint_every=128, *,
    warm_start_ema=None, warm_start_pair=None, recycle_every=0, boundary_stop=None, wall_started=None, log_suffix="",
    previous_runtime=None, rollout_mode=None, bf16=None, learner_device="cuda", replay_args=None,
    half_speed=False, act1_elite_bonus=None,
):
    import multiprocessing as mp
    import subprocess
    from contextlib import ExitStack
    from multiprocessing.connection import wait

    target_dps = paced_target(half_speed)
    if rollout_mode is None:
        rollout_mode = os.getenv("PUBLIC_ROLLOUT_MODE", "overlap" if SCHEMA >= 10 else "sync")
    if bf16 is None:
        bf16 = os.getenv("PUBLIC_LEARNER_BF16", "0") == "1"
    if rollout_mode not in ("sync", "serial-lag", "overlap") or (SCHEMA < 10 and (rollout_mode != "sync" or bf16)):
        raise ValueError("Lagged rollouts and BF16 require schema 10")
    if SCHEMA >= 11 and bf16:
        raise ValueError(f"Schema {SCHEMA} requires FP32")
    lagged = rollout_mode != "sync"

    if warm_start_pair and (resume or SCHEMA != 13 or warm_start_ema):
        raise ValueError("A paired warm start requires a new Schema 13 run")
    if warm_start_ema and (resume or SCHEMA < 10):
        raise ValueError("An EMA warm start requires a new schema 10–13 run")
    if previous_runtime and not (resume and PATCH_RUNTIME):
        raise ValueError("Changing runtimes requires a v0.114.0 checkpoint")
    require_act3_boss1_signal(host)
    if PATCH_RUNTIME:
        runtime_identity = verify_runtime(PATCH_RUNTIME)
    else:
        for d, k in [
            (certified_host.parent, "host_files_sha256"),
            (root / "artifacts/upstreams/sts2-cli/lib", "game_files_sha256"),
        ]:
            assert {
                p.relative_to(d).as_posix(): sha(p) for p in d.rglob("*") if p.is_file()
            } == manifest[k]
    assert not any(
        os.getenv(k) == "1" for k in ("STS2_EXPERIMENT_MAP", "STS2_EXPERIMENT_RESET_PROBE")
    )
    panel = json.loads(panel_file.read_text()) if panel_file else []
    act_list = act_list_mode()
    if panel and act_list != "default":
        raise ValueError("Archived practice starts require the default act list")
    folder.mkdir(exist_ok=bool(resume), parents=True)
    target = int(os.getenv("PUBLIC_GENERATIONS", "32"))
    lanes = TimedActor.lanes
    actor_count = LANES // lanes
    if lanes > 2:
        dll = import_module(f"schema{SCHEMA}_native").library()
        if dll is None or dll.max_batch < lanes:
            raise ValueError(f"{lanes} lanes require a Schema {SCHEMA} DLL with batch size {lanes} or larger")
    if target <= resume:
        raise ValueError("Generation target must exceed resume boundary")
    expected_protocol = dict(
        schema=SCHEMA,
        host=sha(host),
        # Boundary files always group the global lanes in pairs, even with wider actors.
        topology=[ACTORS, 2],
        horizon=HORIZON,
        panel_sha=sha(panel_file) if panel_file else None,
        act_list=act_list,
    )
    if TRAIN_SEED is not None:
        expected_protocol["train_seed"] = TRAIN_SEED
    from policy_options import enable_smith_at_boundary, experiment_protocol
    policy_options = experiment_protocol()
    if policy_options and SCHEMA != 13:
        raise ValueError("Policy experiments require Schema 13")
    expected_protocol.update(policy_options)
    if PATCH_RUNTIME:
        expected_protocol.update(runtime_identity)
    if SCHEMA >= 10:
        from schema10_features import ID_VERSION

        model = import_module(f"schema{SCHEMA}_model")
        width, heads = model.configuration()
        expected_protocol.update(width=width, heads=heads, id_version=ID_VERSION)
        if SCHEMA >= 11:
            expected_protocol["layers"] = model.layer_count()
    protocol = json.loads((folder / "protocol.json").read_text()) if resume else {}
    act1_elite_bonus = resolve_act1_elite_bonus(act1_elite_bonus, protocol)
    saved_elite_bonus = protocol.pop("act1_elite_bonus", None)
    saved = json.loads((folder / f"boundary-{resume}.json").read_text()) if resume else None
    saved_mask = protocol.pop("poison_card_mask", None)
    mask_mode = os.getenv("PUBLIC_POISON_MASK")
    mask_config = None
    if mask_mode:
        if mask_mode != "half":
            raise ValueError("Training supports the half-episode poison mask only")
        mask_config = dict(mode=mask_mode, sha256=sha(Path(__file__).with_name("poison_card_mask_v114.json")))
    if saved_mask and mask_config != saved_mask:
        raise ValueError("Poison acquisition constraint differs from the training checkpoint")
    saved_lr = protocol.pop("learning_rate", None)
    saved_gamma = protocol.pop("gamma", None)
    gamma = discount_factor(os.getenv("PUBLIC_GAMMA", DEFAULT_GAMMA if saved_gamma is None else saved_gamma))
    saved_minibatch = protocol.pop("minibatch", DEFAULT_MINIBATCH)
    saved_horizon = protocol.get("horizon")
    saved_replay = protocol.pop("encounter_replay", {})
    replay = ReplayConfig.resolve(replay_args, (saved or {}).get("encounter_replay", saved_replay))
    feedback_config = None
    if feedback_mode := os.getenv("PUBLIC_PIMC_FEEDBACK"):
        from expert_service import Session, enable_at_boundary, protocol as feedback_protocol
        feedback_config = feedback_protocol(
            folder, feedback_mode, schema=SCHEMA, gamma=gamma, save_backed=replay.fraction and replay.save_backed,
            act_list=act_list, options=mask_config or policy_options)
        expected_protocol["pimc_feedback"] = feedback_config
    if os.getenv("PUBLIC_PREFIGHT_HEAD") == "1" and (
        SCHEMA != 13 or not replay.fraction or not replay.save_backed
    ):
        raise ValueError("The pre-fight head requires Schema 13 with the save-backed replay host")
    saved_seed_config = protocol.pop("seed_replay", {})
    seed_replay = SeedReplayConfig.resolve(replay_args, (saved or {}).get("seed_replay", saved_seed_config))
    seed_replay.validate_mix(replay)
    metadata = {**replay.metadata(), **seed_replay.metadata()}
    if mask_config:
        metadata["poison_card_mask"] = mask_config
    if not resume:
        if warm_start_pair:
            with np.load(warm_start_pair, allow_pickle=False) as archive:
                provenance = json.loads(str(archive["schema13_provenance"]))
            write(folder / "warm-start.json", dict(pair_sha256=sha(warm_start_pair), **provenance))
        elif warm_start_ema:
            write(folder / "warm-start.json", dict(source_sha256=sha(warm_start_ema)))
        protocol = expected_protocol.copy()
    protocol.setdefault("act_list", "default")
    # Batch sizing may change at a published generation boundary.
    if saved_horizon is not None:
        protocol["horizon"] = HORIZON
    # A menu or training-only transition retains the runtime, encounter state and replay pools.
    import prior_withdrawal as withdrawal
    change_prior = withdrawal.transition(protocol, expected_protocol, resume)
    plan = expected_protocol.get("prior_withdrawal", {})
    if resume and SCHEMA == 13:
        for version in ([resume, resume - 1] if saved.get("weights") else [resume]):
            with np.load(folder / f"v{version:03d}.npz", allow_pickle=False) as archive:
                if withdrawal.read(archive) != withdrawal.scales(plan, version):
                    raise ValueError("Withdrawal schedule disagrees with boundary weights")
    if change_prior:
        from ppo_long import archive_prior_boundary
        archive_prior_boundary(folder, resume)
    change_smith = enable_smith_at_boundary(protocol, expected_protocol, resume)
    change_feedback = bool(feedback_config and enable_at_boundary(protocol, expected_protocol, resume))
    migrate = not (change_prior or change_smith or change_feedback) and protocol != expected_protocol
    if migrate and not (
        previous_runtime
        and protocol == {**expected_protocol, **verify_runtime(previous_runtime)}
    ):
        raise ValueError("Incompatible checkpoint protocol")
    saved_actors = regroup_actors(saved["actors"], lanes) if saved else None
    pins = boundary_weights(folder, saved, resume) if saved else None
    if pins and not lagged:
        raise ValueError("Resume a lagged boundary in overlap or serial-lag mode")
    previous = (resume - 1, pins["previous"]["sha256"]) if pins else None
    trial = paced_trial(folder, target=target_dps, schema=SCHEMA, actors=actor_count,
                        save_backed=replay.fraction and replay.save_backed, mode=rollout_mode, pinned=pins)
    with ExitStack() as stack:
        replay_pool = None
        save_replay_host = None
        if replay.fraction and replay.save_backed:
            if PATCH_RUNTIME is None:
                raise ValueError("Save-backed encounter replay requires the v0.114 runtime")
            from pimc_eval import build_clone_host

            helper_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(
                prefix="sts2-encounter-host-", ignore_cleanup_errors=True
            )))
            save_replay_host = build_clone_host(helper_dir, host, runtime=PATCH_RUNTIME)
        manager = stack.enter_context(ReplayManager())
        runtime_key = [expected_protocol.get("host"), expected_protocol.get("runtime_sha256")]
        archived_pool = saved.get("seed_replay_state") if saved else None
        if saved_actors and (migrate or not archived_pool or archived_pool.get("runtime") != runtime_key):
            for actor in saved_actors:
                for lane in actor["lanes"]:
                    if lane and not lane["ep"].get("replayed"):
                        lane["ep"].pop("start_digest", None)
                        lane["ep"].pop("active_fight", None)
        seed_pool = manager.SeedReplayPool(seed_replay, runtime_key, None if migrate else archived_pool)
        if replay.fraction:
            replay_pool = manager.EncounterPool(replay.pool_size, replay.max_uses)
        log = stack.enter_context((folder / "learner.stderr").open("a"))
        # Keep the GPU fed while the 24 actor lanes contend for CPU time.
        learner_flags = (
            subprocess.ABOVE_NORMAL_PRIORITY_CLASS
            if os.name == "nt" and SCHEMA >= 10 and learner_device == "cuda" and not bf16 else 0
        )
        if half_speed:
            learner_flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS
        proc = subprocess.Popen(
            [
                str(REPO / ".venv" / ("cpu" if learner_device == "cpu" else "rocm") / "Scripts/python.exe"),
                __file__,
                "learner",
                str(folder),
                str(resume),
                str(warm_start_ema.resolve()) if warm_start_ema else "-",
                str(int(lagged)),
                str(int(bf16)),
                learner_device,
                str(warm_start_pair.resolve()) if warm_start_pair else "-",
                str(act1_elite_bonus),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            creationflags=learner_flags,
            env={**os.environ, "PUBLIC_GAMMA": str(gamma)},
        )
        stack.callback(lambda: proc.kill() if proc.poll() is None else None)

        def gpu_send(mode, **fields):
            if mode == "update" and plan:
                fields["prior_scales"] = withdrawal.scales(plan, fields["rollout_id"] + 1)
            if mode == "update" and half_speed:
                fields["paced"] = True
            proc.stdin.write(json.dumps(dict(mode=mode, **fields)) + "\n")
            proc.stdin.flush()

        def gpu(mode=None, **fields):
            if mode is not None:
                gpu_send(mode, **fields)
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError((folder / "learner.stderr").read_text()[-3000:])
            return json.loads(line)

        initialization = gpu()
        h = initialization["sha"]
        behavior_views = {resume: initialization.pop("behavior_view")}
        if not resume and (warm_start_ema or warm_start_pair):
            if initialization["adam_states"] != 0 or initialization["ema_steps"] != 0:
                raise RuntimeError("EMA warm start inherited optimizer state")
            write(folder / "initialization.json", initialization)
        feedback = None
        if feedback_config:
            feedback = stack.enter_context(Session(folder, feedback_config, resume))
            feedback.advance(resume, folder / f"v{resume:03d}.npz", h)
        pipes = []
        # A runtime migration requires saved fresh runs to pass the digest check.
        restore_budget = mp.BoundedSemaphore(MAX_SEGMENT_RESTORE_FAILURES) if saved and not migrate else None
        # Keep every lane and the original policy lag. During paced training
        # only half the actor groups need to grow their heaps at the same time.
        limit = (actor_count + 1) // 2 if half_speed and SCHEMA == 13 and save_replay_host else actor_count
        slots = mp.BoundedSemaphore(limit) if limit < actor_count else None
        for i in range(actor_count):
            parent, child = mp.Pipe()
            w = mp.Process(
                target=worker,
                args=(i, folder, child, panel, saved_actors[i] if saved_actors else None,
                      restore_budget, replay, replay_pool, seed_replay, seed_pool, save_replay_host, act1_elite_bonus,
                      half_speed, feedback.path if feedback else None, slots),
            )
            w.start()
            child.close()
            pipes.append(parent)
            stack.callback(parent.close)
            stack.callback(lambda w=w: w.terminate() if w.is_alive() else None)

        def request(mode, *args):
            for p in pipes:
                p.send((mode, *args))
            recs = []
            for p in pipes:
                if not p.poll(240):
                    raise TimeoutError(mode)
                ok, r = p.recv()
                if not ok:
                    raise RuntimeError(r)
                recs.append(r)
            return recs

        def dispatch_rollout(version, behavior, *, six=False):
            rollout = Rollout(version, *behavior)
            view = behavior_views.get(rollout.behavior_version)
            started = time.perf_counter()
            for actor, pipe in enumerate(pipes):
                pipe.send(("train_six" if six else "train", rollout.header(actor), view))
            return rollout, started

        paced_shards = half_speed and SCHEMA == 13

        advance = None
        upload = None
        if (not half_speed and not feedback_config and SCHEMA == 13 and rollout_mode == "overlap"
                and os.name == "nt" and os.getenv("PUBLIC_EARLY_READ") == "1"):
            from concurrent.futures import ThreadPoolExecutor
            upload = stack.enter_context(ThreadPoolExecutor(max_workers=1))

        def finish_rollout(rollout, *, early=False):
            active = {pipe: actor for actor, pipe in enumerate(pipes)}
            receipts = [None] * actor_count
            while active:
                ready = wait(active, 240)
                if not ready:
                    raise TimeoutError(f"Rollout {rollout.rollout_id}")
                for pipe in ready:
                    actor = active.pop(pipe)
                    ok, receipt = pipe.recv()
                    if not ok:
                        raise RuntimeError(receipt)
                    rollout.validate(receipt, actor)
                    if early:
                        gpu_send("overlap_prefetch", shared=receipt["shard"]["shared"], **rollout.header(actor))
                    elif not paced_shards:
                        gpu("prefetch", shared=receipt["shard"]["shared"], **rollout.header(actor))
                    receipts[actor] = receipt
            return receipts

        def next_receipts(rollout):
            try:
                return finish_rollout(rollout, early=True)
            except BaseException:
                # The learner must not wait for a header that will never arrive.
                try:
                    gpu_send("overlap_failure")
                except OSError:
                    pass
                raise

        marks = saved["marks"] if saved else [0]
        protected = set(marks)
        if lagged:
            protected.update(mark - 1 for mark in marks if mark > 0)
        initial = saved["seconds"] if saved else 0
        if migrate or change_smith or change_feedback:
            # Wait for lane recovery before rebinding the copy.
            request("snapshot")
        effective_lr = initialization["learning_rate"]
        if (not resume or migrate or change_prior or change_smith or change_feedback or saved_lr != effective_lr
                or saved_horizon != HORIZON or saved_minibatch != MINIBATCH
                or saved_gamma != gamma or saved_mask != mask_config or saved_replay != metadata.get("encounter_replay", {})
                or saved_seed_config != metadata["seed_replay"] or saved_elite_bonus != act1_elite_bonus):
            write(folder / "protocol.json",
                  {**expected_protocol, **metadata, "learning_rate": effective_lr, "minibatch": MINIBATCH,
                   "act1_elite_bonus": act1_elite_bonus, "gamma": gamma})
        start = time.monotonic() - initial if wall_started is None else wall_started
        diagnostics_through = int(os.getenv("PUBLIC_FULL_DIAGNOSTICS_THROUGH", "0"))
        v = resume
        pending = None
        learner_start = None
        # Log separate segments on recovery, retaining abandoned evidence.
        with (
            (folder / f"metrics-{resume}{log_suffix}.jsonl").open("x") as metrics,
            (folder / f"episodes-{resume}{log_suffix}.jsonl").open("x") as episodes,
        ):
            while v < target:
                admission = None
                if trial and pending is None and v > resume:
                    # The prior update, cache release and any checkpoint have finished.
                    from ppo_long import system_memory
                    admission = system_memory()
                active_limit = paced_slots(admission) if trial else limit
                rollout, dispatch = pending or dispatch_rollout(
                    v, previous if lagged and previous else (v, h), six=active_limit > limit)
                receipts = advance.result() if advance is not None else finish_rollout(rollout)
                advance = None
                expected_scales = withdrawal.scales(plan, rollout.behavior_version) if plan else withdrawal.BASE
                if any(receipt["prior_scales"] != expected_scales for receipt in receipts):
                    raise ValueError("Unexpected action offsets in rollout")
                barrier = max(receipt["completed"] for receipt in receipts)
                write_episode_receipts(episodes, v, receipts)
                defer = False
                if paced_shards:
                    # The prior GPU update has returned and all actor lanes are idle.
                    released = sum(request("release_consumed"))
                if half_speed:
                    # Gate the next rollout AND learner update. A slow cycle earns no credit.
                    anchor = dispatch if learner_start is None else learner_start
                    wait_start = time.perf_counter()
                    delay = pacing_delay(anchor, wait_start, LANES * HORIZON, target_dps)
                    if delay > 0:
                        time.sleep(delay)
                    pacing_wait = time.perf_counter() - wait_start
                if paced_shards:
                    # Preserve the conservative pre-compression headroom threshold.
                    size = sum(receipt["shard"]["raw_size"] for receipt in receipts)
                    if os.name == "nt":
                        from ppo_long import system_memory
                        memory = system_memory()
                    else:
                        import psutil
                        memory = dict(available=psutil.virtual_memory().available)
                    defer = rollout_mode == "overlap" and defer_rollout(**memory, shard_bytes=size)
                    for actor, receipt in enumerate(receipts):
                        gpu("prefetch", compact=defer, shared=receipt["shard"]["shared"], **rollout.header(actor))
                stopping = boundary_stop is not None and boundary_stop()
                diagnostics = full_diagnostics(v, resume, target, checkpoint_every, stopping,
                                               through=diagnostics_through)
                completed = v + 1
                scheduled = completed == target or completed % checkpoint_every == 0
                recycle = recycle_every and completed < target and completed % recycle_every == 0
                pending = None
                actors = None
                snapshot_seconds = 0.0
                if rollout_mode == "overlap" and not defer and not stopping and completed < target and not recycle:
                    if scheduled:
                        snapshot_started = time.perf_counter()
                        actors, seed_state = checkpoint_snapshot(request, seed_pool)
                        snapshot_seconds = time.perf_counter() - snapshot_started
                    pending = dispatch_rollout(completed, (v, h))
                learner_start = time.perf_counter()
                if feedback:
                    r = gpu("update", rollout_id=v, diagnostics=diagnostics,
                            feedback={"path": str(feedback.path), "mode": feedback_mode})
                    feedback.advance(completed, folder / f"v{completed:03d}.npz", r["sha"])
                    r["expert_service"] = feedback.telemetry()
                    r["expert_offers"] = [receipt["expert_offer"] for receipt in receipts]
                elif upload and pending is not None and not scheduled and not recycle:
                    # While this update runs, only next_receipts may write to the learner.
                    gpu_send("update", rollout_id=v, diagnostics=diagnostics, prime_next=True)
                    advance = upload.submit(next_receipts, pending[0])
                    r = gpu()
                else:
                    r = gpu("update", rollout_id=v, diagnostics=diagnostics)
                if plan:
                    r["behavior_prior_scales"] = receipts[0]["prior_scales"]
                    r["published_prior_scales"] = withdrawal.scales(plan, completed)
                if half_speed:
                    r["pacing_wait_seconds"] = pacing_wait
                    r["target_unique_per_second"] = target_dps
                    r["memory_deferred_rollout"] = defer
                if paced_shards:
                    r["idle_released_shard_bytes"] = released
                    r["idle_trim_hosts"] = sum(receipt.get("idle_trim_hosts", 0) for receipt in receipts)
                    r["idle_trim_seconds"] = [receipt.get("idle_trim_seconds", 0.) for receipt in receipts]
                    r["actor_concurrency"] = active_limit
                    if trial:
                        r["perf05_admission"] = admission
                    r["actor_queue_seconds"] = [receipt.get("slot_wait", 0.) for receipt in receipts]
                if save_replay_host is not None:
                    for phase in ("capture", "restore"):
                        field = f"replay_save_{phase}_failures"
                        r[field] = sum(receipt[field] for receipt in receipts)
                behavior_views[completed] = r.pop("behavior_view", None)
                r.update(
                    dispatch=dispatch,
                    barrier=barrier,
                    learner_start=learner_start,
                    learner_end=time.perf_counter(),
                    actor_seconds=[receipt["completed"] - dispatch for receipt in receipts],
                    replay_restore_seconds=[receipt["replay_restore_seconds"] for receipt in receipts],
                    recovery_seconds=[receipt["recovery_seconds"] for receipt in receipts],
                    segment_restore_resets=sum(
                        episode.get("phase") == "segment_restore"
                        for receipt in receipts for episode in receipt["episodes"]
                    ),
                    actor_weights_seconds=[receipt["weights_seconds"] for receipt in receipts],
                    actor_publish_seconds=[receipt["shard"]["seconds"] for receipt in receipts],
                    actor_timing_seconds=[receipt["timing"] for receipt in receipts],
                    actor_panel_status=[receipt.get("panel_status") for receipt in receipts],
                    shard_bytes=sum(receipt["shard"]["size"] for receipt in receipts),
                    shard_raw_bytes=sum(receipt["shard"]["raw_size"] for receipt in receipts),
                    shared_shards=sum(receipt["shard"]["shared"] is not None for receipt in receipts),
                    inference_batches=[sum(receipt["inference_batches"][i] for receipt in receipts)
                                       for i in range(lanes)],
                )
                for i, receipt in enumerate(receipts):
                    if receipt["shard"]["shared"] is None:
                        (folder / f"g{v:03d}-actor{i:02d}.npz").unlink()
                obsolete = v - 1 if lagged else v
                behavior_views.pop(obsolete, None)
                if obsolete >= 0 and obsolete not in protected:
                    (folder / f"v{obsolete:03d}.npz").unlink(missing_ok=True)
                previous = (v, h)
                v, h = completed, r["sha"]
                if recycle and not stopping:
                    recycle_start = time.perf_counter()
                    pids = request("recycle")
                    write(folder / f"recycle-{v}.json", dict(pids=pids, seconds=time.perf_counter()-recycle_start))
                sec = time.monotonic() - start
                metrics.write(json.dumps(dict(seconds=sec, **r)) + "\n")
                metrics.flush()
                episodes.flush()
                # If actors already started the next rollout, finish it before stopping.
                stopping = stopping or (
                    pending is None and diagnostics and boundary_stop is not None and boundary_stop()
                )
                if stopping or scheduled:
                    checkpoint_start = time.perf_counter()
                    if gpu("save")["generation"] != v:
                        raise ValueError("Optimizer publication generation mismatch")
                    if actors is None:
                        actors, seed_state = checkpoint_snapshot(request, seed_pool)
                    marks.append(v)
                    protected.add(v)
                    boundary = dict(version=v, seconds=time.monotonic() - start, marks=marks,
                                    **publication_metadata(folder, v),
                                    actors=regroup_actors(actors, 2), seed_replay_state=seed_state, **metadata)
                    if lagged:
                        protected.add(previous[0])
                        boundary["weights"] = dict(
                            current=dict(version=v, sha256=h),
                            previous=dict(version=previous[0], sha256=previous[1]),
                        )
                    write(folder / f"checkpoint-time-{v}.json",
                          dict(seconds=snapshot_seconds + time.perf_counter() - checkpoint_start))
                    write(folder / f"boundary-{v}.json", boundary)
                    print(v, sec, flush=True)
                    if stopping or pending is None and boundary_stop is not None and boundary_stop():
                        target = v
                        break
        elapsed = time.monotonic() - start
        gpu_send("done")
        assert proc.wait(60) == 0
        rs = sum(request("evaluate", target, sha(folder / f"v{target:03d}.npz")), [])
        assert len(rs) == len({r["seed"] for r in rs}) == EVAL_SEEDS
        write(folder / f"eval-{target}.json", sorted(rs, key=lambda r: r["seed"]))
        write(
            folder / "times.json",
            dict(training=elapsed, elapsed=time.monotonic() - start, marks=marks),
        )
        for p in pipes:
            p.send(None)
        for w in mp.active_children():
            w.join(10)


if __name__ == "__main__":
    if sys.argv[1:2] == ["learner"]:
        folder, resume, warm_start, lagged, bf16, device, *options = sys.argv[2:]
        learner(Path(folder), int(resume), Path(warm_start) if warm_start != "-" else None,
                warm_start_pair=Path(options[0]) if options and options[0] != "-" else None,
                lagged=lagged == "1", bf16=bf16 == "1", device=device,
                act1_elite_bonus=act1_elite_bonus_value(options[1]) if len(options) > 1 else 0.0)
    else:
        import argparse

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("folder", type=Path)
        parser.add_argument("panel", nargs="?", default="-")
        parser.add_argument("resume", nargs="?", type=int, default=0)
        parser.add_argument("--act-list", choices=ACT_LISTS)
        parser.add_argument("--lr", type=positive_learning_rate, default=os.getenv("PUBLIC_LR"),
                            help="override Adam's learning rate, including on resume (env: PUBLIC_LR)")
        parser.add_argument("--act1-elite-bonus", type=act1_elite_bonus_value,
                            help="reward per Act 1 elite cleared in a fresh run (default: 0.0, resume: saved value)")
        add_replay_arguments(parser)
        args = parser.parse_args()
        os.environ["PUBLIC_ACT_LIST"] = act_list_mode(args.act_list)
        if args.lr is not None:
            os.environ["PUBLIC_LR"] = str(args.lr)
        run(args.folder.resolve(), Path(args.panel) if args.panel != "-" else None, args.resume,
            replay_args=args, act1_elite_bonus=args.act1_elite_bonus)

