"""Repo-native Schema 16 cloud curriculum pipeline (capture -> launch -> report).

Replaces ad-hoc sibling scripts with one reproducible CLI:
  1. capture: Replays verified Block 1 EMA games locally on CPU using the native
     Schema 16 ABI2 actor, collects all greedy combat losses + top-N HP-bleed
     surviving fights, runs K local sampled policy draws per opening, and stages
     a compact schema=16 `solver_review` ZIP into %LOCALAPPDATA%\\STS2Evaluator
     (no ema.pt uploaded; Codex Cloud runs pure CombatSolver verification).
  2. launch: Invokes `codex exec --cloud` against `sts2-evaluator` (stripping
     OPENAI_*, AZURE_OPENAI_*, CODEX_*), instructing the worker to apply
     scripts/patch_cloud_evaluator.py before running poll.py.
  3. report: Validates the landed cloud CombatSolver envelope, joins it with
     local S16 ABI2 policy trials, computes encounter curriculum shares
     compatible with schema14_gap.from_recommendation(), and writes README.md,
     fights.csv, recommendation.json, and summary.json.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_PPO = REPO_ROOT / "experiments" / "silent_online" / "public_ppo"
EVAL_KIT = PUBLIC_PPO / "s16_live" / "eval_kit"
for _p in (str(REPO_ROOT), str(PUBLIC_PPO), str(EVAL_KIT), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.silent_online.public_ppo import schema14_gap as gap  # noqa: E402
from experiments.silent_online.public_ppo.s16_live import config as s16_config  # noqa: E402

DEFAULT_EVALUATOR_DIR = Path(os.getenv("LOCALAPPDATA", ".")) / "STS2Evaluator"
CLOUD_ENV_ID = "55101e52-0b5e-4172-96da-286ca431ade0~asenvcfg_0f7086cdd7dc81918249ec6ac8047beb"
CLOUD_MODEL = "gpt-6.3-astra"
HELMER_IP = "100.100.200.57"
RUNTIME_DLL_SHA256 = "77b6523734eac4d9c210e381dcb4f80ce713fad664f61c47e7d19b0911da2f3b"
HEX_RE = re.compile(r"[0-9a-f]{64}")

# Must stay in sync with scripts/patch_cloud_evaluator.py + cloud evaluate.py.
CLOUD_ALLOWED_ARGS = {
    "choose_option": "option_index",
    "select_map_node": "col row",
    "play_card": "card_index",
    "select_cards": "indices",
    "select_bundle": "bundle_index",
    "select_card_reward": "card_index",
    "choose_card_reward_alternative": "option_id",
    "buy_card": "card_index",
    "buy_relic": "relic_index",
    "buy_potion": "potion_index",
    "discard_potion": "potion_index",
    "omit_card": "card_index",
    "include_card": "card_index",
    "use_potion": "potion_index",
    "remove_card": "",
    "leave_room": "",
    "end_turn": "",
    "skip_select": "",
    "skip_card_reward": "",
}


def canonical_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_obj(obj) -> str:
    return sha256_bytes(canonical_bytes(obj))


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def validate_cloud_opening(row: dict) -> None:
    """Validate that a captured opening satisfies cloud evaluate.py's strict schema."""
    c = row["start"]
    expected_keys = set("commands enemy floor history hp id loc maxhp opening potions raw room".split())
    if set(c) != expected_keys:
        raise ValueError(f"Unexpected capture start fields: {sorted(set(c) ^ expected_keys)}")
    if not (
        re.fullmatch(r"[A-Za-z0-9_-]{1,128}", c["id"])
        and type(row["index"]) is int
        and 0 <= row["index"] < 2**63
        and type(row["act_floor"]) is int
        and row["act_floor"] == c["loc"][1]
        and re.fullmatch(r"[a-z0-9A-Z _+.|'-]{1,160}", row["encounter"])
        and HEX_RE.fullmatch(c["opening"])
    ):
        raise ValueError(f"Invalid capture identity on seed {c.get('id')}")
    if not (isinstance(c["commands"], list) and 0 < len(c["commands"]) <= 4096):
        raise ValueError(f"Invalid command count on seed {c['id']}: {len(c.get('commands', []))}")
    for cmd in c["commands"]:
        if (
            set(cmd) != {"cmd", "action", "args"}
            or cmd["cmd"] != "action"
            or cmd["action"] not in CLOUD_ALLOWED_ARGS
            or type(cmd["args"]) is not dict
        ):
            raise ValueError(f"Unsupported cloud replay command: {cmd.get('action')!r}")
        action, args = cmd["action"], cmd["args"]
        keys = set(CLOUD_ALLOWED_ARGS[action].split())
        if action in ("play_card", "use_potion") and "target_index" in args:
            keys.add("target_index")
        if set(args) != keys:
            raise ValueError(f"Unexpected args for {action}: {sorted(args)} vs {sorted(keys)}")
        for k, v in args.items():
            if k == "indices":
                if not (isinstance(v, str) and re.fullmatch(r"[0-9]{1,3}(,[0-9]{1,3}){0,127}", v)):
                    raise ValueError(f"Invalid indices arg: {v!r}")
            elif k == "option_id":
                if v not in ("SACRIFICE", "REROLL"):
                    raise ValueError(f"Unsupported reward option_id: {v!r}")
            else:
                if not (type(v) is int and 0 <= v <= 4096):
                    raise ValueError(f"Invalid action index {k}={v!r}")
    p = c["raw"]["player"]
    if not (
        c["raw"].get("decision") == "combat_play"
        and c["hp"] == p["hp"]
        and c["maxhp"] == p["max_hp"]
        and c["potions"] == len(p["potions"])
    ):
        raise ValueError(f"Invalid opening player stats on seed {c['id']}")


def _location(state: dict) -> list[int]:
    ctx = state["context"]
    return [ctx["act"], ctx["floor"]]


def _build_opening(lane, raw: dict, index: int) -> dict:
    frame = lane.frame
    s = frame.state
    loc = _location(s)
    player = s["player"]
    enemy = "+".join(sorted(e["id"] for e in s["enemies"]))
    room = s["context"]["room_type"]
    encounter = enemy.replace("+", "|")
    if room == "Elite":
        encounter = gap.ELITES.get((loc[0], encounter), encounter)
    start = dict(
        id=lane._seed,
        raw=raw,
        history=deepcopy(lane._history),
        commands=deepcopy(lane.commands),
        opening=sha256_obj([s, [(a.kind, a.args) for a in frame.actions]]),
        hp=player["hp"],
        maxhp=player["max_hp"],
        potions=len(player["potions"]),
        floor=loc[1],
        loc=loc,
        room=room,
        enemy=enemy,
    )
    saved = lane.snapshot()
    proof = lane.public_proof()
    if not (saved["seed"] == start["id"] and len(proof["steps"]) == len(saved["choices"]) + 1 == frame.steps + 1):
        raise ValueError("Incomplete S16 chronology during capture")
    return dict(start=start, index=index, act_floor=loc[1], encounter=encounter, saved=saved, proof=proof)


class _FightRecorder:
    def __init__(self, index: int, is_combat):
        self.index = index
        self.is_combat = is_combat
        self.pending: dict | None = None
        self.raw: dict | None = None
        self.outcome: dict | None = None
        self.fights: list[tuple[bool, int, dict]] = []
        self.completed = 0

    def before(self, reply: dict) -> None:
        self.raw = None
        if (
            self.is_combat(reply)
            and reply.get("enemies")
            and (self.pending is None or _location(reply) != self.pending["start"]["loc"])
        ):
            self.raw = deepcopy(reply)

    def after(self, lane) -> None:
        frame = lane.frame
        s = frame.state
        if frame.done:
            self.outcome = dict(
                steps=frame.steps,
                won=bool(frame.won) and not frame.step_limit,
                capped=bool(frame.step_limit),
            )
        if frame.step_limit:
            self.pending = None
            return
        if self.pending and (
            frame.done or not self.is_combat(s) or _location(s) != self.pending["start"]["loc"]
        ):
            self.completed += 1
            dead = bool(frame.done and not frame.won)
            hp = s["player"]["hp"]
            if not dead and hp <= 0:
                raise ValueError("Invalid surviving HP")
            cost = self.pending["start"]["hp"] - hp
            if dead or cost > 0:
                self.fights.append((dead, cost, self.pending))
            self.pending = None
        if not frame.done and not self.pending and self.is_combat(s) and s.get("enemies"):
            if self.raw is None:
                raise ValueError("Missing simulator reply for combat opening")
            self.pending = _build_opening(lane, self.raw, self.index)
        self.raw = None
        if frame.done and not self.completed:
            raise ValueError("No completed combat in uncapped game")


@contextmanager
def _observe_lane(lane, index: int):
    from schema16.history import combat

    rec = _FightRecorder(index, combat)
    decision, publish = lane._decision, lane._publish

    def before(raw):
        rec.before(raw)
        return decision(raw)

    def after(state):
        frame = publish(state)
        rec.after(lane)
        return frame

    with (
        patch.object(lane, "track_prefix", True, create=True),
        patch.object(lane, "_decision", before),
        patch.object(lane, "_publish", after),
    ):
        yield rec


def _policy_fight(lane, actor, rng=None) -> dict:
    """Run one S16 fight continuation (greedy if rng is None, else sampled)."""
    import numpy as np
    from schema16.history import combat
    import eval16

    scores = eval16.Scores(SimpleNamespace(env=lane), actor)
    loc = _location(lane.frame.state)
    initial = lane.frame.steps
    while True:
        frame = lane.frame
        if frame.step_limit:
            raise ValueError("Capped policy continuation")
        if frame.done or not combat(frame.state) or _location(frame.state) != loc:
            player = frame.state["player"]
            return dict(
                alive=not frame.done or bool(frame.won),
                hp=int(player["hp"]),
                potions=len(player["potions"]),
                steps=int(frame.steps - initial),
            )
        base = lane.public_decision.base
        result = scores.predict([base])
        if rng is None:
            action = scores.select(frame.state, base, result.logits[0], int(np.argmax(result.logits[0])))
        else:
            prob = result.probabilities[0].astype(np.float64)
            action = int(rng.choice(len(prob), p=prob / prob.sum()))
        lane.step(base.bindings[action])


# Worker state for ProcessPoolExecutor
_WORKER_STATE: dict = {}


def _init_capture_worker(
    live_root_str: str,
    actor_blob: bytes,
    idle_priority: bool,
) -> None:
    if idle_priority and os.name == "nt":
        import psutil

        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    live_root = Path(live_root_str)
    s16_config.ensure_import_paths()
    s16_config.apply_runtime_env(live_root)
    if str(EVAL_KIT) not in sys.path:
        sys.path.insert(0, str(EVAL_KIT))
    import torch

    torch.set_num_threads(1)
    runtime = s16_config.load_runtime(live_root)
    from schema16 import native
    import eval16
    import schema15_eval_milestone as stats
    import schema15_crossover as cross

    actor = native.NativeActor(actor_blob, runtime.library)
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        live_root=live_root,
        runtime=runtime,
        actor=actor,
        eval16=eval16,
        stats=stats,
        cross=cross,
    )


def _retryable_replay_error(exc: Exception) -> bool:
    # On Windows a retiring simulator can still hold its private log during cleanup.
    if isinstance(exc, PermissionError):
        return getattr(exc, "winerror", None) == 32 and Path(exc.filename or "").name == "engine.log"
    msg = str(exc).lower()
    return isinstance(exc, TimeoutError) or "timeout" in msg or "host closed" in msg


def _capture_one_seed(args: tuple[int, str, dict, str]) -> dict:
    """Replay one Block 1 game, verify against paired-vN receipt, and cache all loss/bleed openings."""
    index, seed, expected_game, cache_path_str = args
    cache_path = Path(cache_path_str)
    if cache_path.is_file():
        cached = json.loads(cache_path.read_bytes().decode("utf-8"))
        if cached.get("game_sha256") == expected_game["game_sha256"]:
            return cached

    live_root = _WORKER_STATE["live_root"]
    runtime = _WORKER_STATE["runtime"]
    actor = _WORKER_STATE["actor"]
    eval16 = _WORKER_STATE["eval16"]
    stats = _WORKER_STATE["stats"]
    cross = _WORKER_STATE["cross"]

    class Trace(cross.Trace):
        def observe(self, frame):
            env = self.dual.env
            self.state = frame.state
            self.d = env.public_decision.base
            return None, None, self.d

    for attempt in range(3):
        try:
            with ExitStack() as stack:
                sess = eval16.Session(stack, live_root, runtime)
                trace = Trace(sess)
                scores = eval16.Scores(sess, actor)
                with _observe_lane(sess.env, index) as rec:
                    row = stats.run_game(trace, scores, seed, index, selector=scores.select)
            if rec.outcome is None:
                raise ValueError(f"Missing outcome on seed {seed}")
            for k in ("won", "steps", "capped"):
                if rec.outcome[k] != expected_game[k] or row[k] != expected_game[k]:
                    raise ValueError(
                        f"Replay drift on {seed} ({k}): got {rec.outcome[k]} vs expected {expected_game[k]}"
                    )
            record = dict(
                index=index,
                seed=seed,
                game_sha256=expected_game["game_sha256"],
                won=expected_game["won"],
                fights=[
                    dict(dead=bool(dead), hp_loss=int(cost), ordinal=n, opening=op)
                    for n, (dead, cost, op) in enumerate(rec.fights)
                ],
            )
            atomic_write_bytes(cache_path, canonical_bytes(record))
            return record
        except (TimeoutError, RuntimeError, PermissionError) as exc:
            if not _retryable_replay_error(exc) or attempt == 2:
                raise
    raise RuntimeError(f"Unreachable capture retry exit for {seed}")


def _run_trials_for_opening(args: tuple[dict, int, str]) -> dict:
    """Restore one captured opening on a clean S16 lane and run greedy verification + K sampled draws."""
    import numpy as np
    from schema16.collector import CollectorRows

    item, k_draws, panel_sha = args
    live_root = _WORKER_STATE["live_root"]
    runtime = _WORKER_STATE["runtime"]
    actor = _WORKER_STATE["actor"]
    eval16 = _WORKER_STATE["eval16"]

    opening = item["opening"]
    opening_sha = sha256_obj(opening)
    for attempt in range(3):
        try:
            with ExitStack() as stack:
                sess = eval16.Session(stack, live_root, runtime)
                lane = sess.env
                lane.public_cache = CollectorRows(sess.encoder.fast_encode)

                def restore_once() -> None:
                    with _observe_lane(lane, item["index"]) as rec:
                        lane.restore_verified(opening["saved"], opening["proof"])
                        if rec.pending is None or canonical_bytes(rec.pending) != canonical_bytes(opening):
                            raise ValueError(f"Opening restore mismatch on {item['seed']} ord={item['ordinal']}")

                restore_once()
                greedy = _policy_fight(lane, actor, rng=None)
                expected_alive = not item["dead"]
                expected_hp_loss = item["hp_loss"]
                if greedy["alive"] != expected_alive or (opening["start"]["hp"] - greedy["hp"]) != expected_hp_loss:
                    raise ValueError(
                        f"Greedy continuation mismatch on {item['seed']} ord={item['ordinal']}: "
                        f"got alive={greedy['alive']} hp={greedy['hp']} vs expected alive={expected_alive} loss={expected_hp_loss}"
                    )
                sampled = []
                for draw_idx in range(1, k_draws + 1):
                    restore_once()
                    seed_val = int(sha256_obj([panel_sha, opening_sha, draw_idx])[:16], 16)
                    trial = _policy_fight(lane, actor, rng=np.random.default_rng(seed_val))
                    sampled.append(dict(draw=draw_idx, seed=seed_val, **trial))
            break
        except (TimeoutError, RuntimeError, PermissionError) as exc:
            if not _retryable_replay_error(exc) or attempt == 2:
                raise

    return dict(
        row_index=item["row_index"],
        track=item["track"],
        index=item["index"],
        seed=item["seed"],
        ordinal=item["ordinal"],
        encounter=opening["encounter"],
        act_floor=opening["act_floor"],
        loc=opening["start"]["loc"],
        start_hp=opening["start"]["hp"],
        start_potions=opening["start"]["potions"],
        hp_loss=item["hp_loss"],
        opening_sha256=sha256_obj(opening["start"]),
        greedy=greedy,
        sampled=sampled,
    )


def pack_zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(zipfile.ZipInfo(name), data)
    return buf.getvalue()


def stage_s16_job(
    *,
    evaluator_dir: Path,
    version: int,
    run_name: str,
    panel_sha256: str,
    actor_sha256: str,
    openings_rows: list[dict],
    hp_bleed_rows: list[dict],
    mode: str = "solver_review",
    opening_index: int | None = None,
) -> dict:
    """Validate openings, package a compact S16 ZIP (no ema.pt), and publish s16-job.json."""
    for r in openings_rows + hp_bleed_rows:
        validate_cloud_opening(r)
    if not (openings_rows or hp_bleed_rows):
        raise ValueError("Cannot stage empty opening panel")
    if len(openings_rows) + len(hp_bleed_rows) > 512:
        raise ValueError("Opening panel exceeds 512 rows")

    openings_doc = {
        "schema": 16,
        "version": version,
        "run": run_name,
        "panel_sha256": panel_sha256,
        "openings": openings_rows,
        "hp_bleed": hp_bleed_rows,
    }
    openings_bytes = canonical_bytes(openings_doc)
    openings_sha = sha256_bytes(openings_bytes)

    job_doc = {
        "mode": mode,
        "schema": 16,
        "version": version,
        "run": run_name,
        "openings": "openings.json",
        "openings_sha256": openings_sha,
        "panel_sha256": panel_sha256,
        "actor_sha256": actor_sha256,
        "runtime_sha256": RUNTIME_DLL_SHA256,
    }
    if mode == "smoke":
        job_doc["opening_index"] = int(opening_index or 0)

    zip_bytes = pack_zip({"job.json": canonical_bytes(job_doc), "openings.json": openings_bytes})
    job_id = sha256_bytes(zip_bytes)

    jobs_dir = evaluator_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    zip_path = jobs_dir / f"{job_id}.zip"
    if not zip_path.exists():
        atomic_write_bytes(zip_path, zip_bytes)
    if sha256_bytes(zip_path.read_bytes()) != job_id:
        raise ValueError("Staged ZIP digest mismatch")

    meta = {
        "id": job_id,
        "bytes": len(zip_bytes),
        "schema": 16,
        "version": version,
        "run": run_name,
    }
    record = {
        "schema": 16,
        "mode": mode,
        "version": version,
        "run": run_name,
        "panel_sha256": panel_sha256,
        "actor_sha256": actor_sha256,
        "openings_sha256": openings_sha,
        "deaths": len(openings_rows),
        "hp_bleed": len(hp_bleed_rows),
        "published_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "job": meta,
    }
    atomic_write_bytes(evaluator_dir / "s16-job.json", canonical_bytes(record))
    return record


def cmd_capture(args: argparse.Namespace) -> int:
    live_root = args.root.resolve()
    version = int(args.version)
    arm = args.arm
    out_dir = (args.out or (REPO_ROOT / "artifacts" / f"s16-curriculum-v{version}")).resolve()
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    s16_config.ensure_import_paths()
    s16_config.apply_runtime_env(live_root)
    import eval16
    import panel16

    eval_path = live_root / f"eval-v{version}.json"
    if not eval_path.is_file():
        raise FileNotFoundError(f"Missing milestone evaluation report: {eval_path}")
    eval_report = json.loads(eval_path.read_bytes().decode("utf-8"))
    ident = eval_report["s16"]
    receipt = ident["receipt"]
    panel_sha = ident["panel"]

    paired_dir = live_root / f"paired-v{version}"
    expected_games = []
    for i, seed in enumerate(panel16.SEEDS[: args.max_seeds]):
        gpath = paired_dir / f"block1-{arm}-{i:03d}.json"
        game = panel16.read(gpath)
        panel16.check_game((seed, i, arm), game, ident)
        expected_games.append((i, seed, game))

    # Restore actor bytes once in parent (CPU)
    from schema16 import checkpoint

    runtime = s16_config.load_runtime(live_root)
    restored = checkpoint.restore(live_root / "train", runtime, expected_receipt=receipt, device="cpu")
    blobs = eval16.actor_bytes(restored)
    actor_blob = blobs[arm]
    actor_sha = sha256_bytes(actor_blob)
    if actor_sha != ident["actors"][arm]:
        raise ValueError(f"Actor SHA mismatch for {arm}: {actor_sha} != {ident['actors'][arm]}")
    del restored, blobs

    print(
        f"[capture] v{version} arm={arm} seeds={len(expected_games)} workers={args.workers} "
        f"idle_priority={args.idle_priority}",
        flush=True,
    )

    seed_tasks = [
        (i, seed, game, str(cache_dir / f"seed-{arm}-{i:03d}.json"))
        for i, seed, game in expected_games
    ]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=ctx,
        initializer=_init_capture_worker,
        initargs=(str(live_root), actor_blob, args.idle_priority),
    ) as pool:
        captured_games = []
        for idx, rec in enumerate(pool.map(_capture_one_seed, seed_tasks), 1):
            captured_games.append(rec)
            if idx % 24 == 0 or idx == len(seed_tasks):
                print(f"[capture] replayed {idx}/{len(seed_tasks)} Block 1 games", flush=True)

        # Split greedy deaths and top-N surviving HP-bleed fights
        losses = []
        bleeds = []
        for g in captured_games:
            for f in g["fights"]:
                entry = dict(
                    index=g["index"],
                    seed=g["seed"],
                    ordinal=f["ordinal"],
                    dead=f["dead"],
                    hp_loss=f["hp_loss"],
                    opening=f["opening"],
                )
                if f["dead"]:
                    losses.append(entry)
                else:
                    bleeds.append(entry)

        bleeds.sort(key=lambda r: (-r["hp_loss"], r["index"], r["ordinal"]))
        selected_bleeds = bleeds[: args.hp_bleed]

        selected = []
        for entry in losses:
            selected.append(dict(entry, track="openings", row_index=len(selected)))
        for entry in selected_bleeds:
            selected.append(dict(entry, track="hp_bleed", row_index=len(selected)))

        print(
            f"[capture] selected {len(losses)} greedy deaths + {len(selected_bleeds)} HP-bleed wins "
            f"= {len(selected)} openings; running {args.draws} local S16 ABI2 sampled draws each...",
            flush=True,
        )

        trial_tasks = [(item, args.draws, panel_sha) for item in selected]
        trials = []
        for idx, tr in enumerate(pool.map(_run_trials_for_opening, trial_tasks), 1):
            trials.append(tr)
            if idx % 24 == 0 or idx == len(trial_tasks):
                print(f"[capture] local policy trials {idx}/{len(trial_tasks)}", flush=True)

    # Build strict cloud openings.json rows (no private saved/proof sent to cloud)
    cloud_openings = []
    cloud_bleed = []
    for item in selected:
        op = item["opening"]
        row = dict(
            index=op["index"],
            act_floor=op["act_floor"],
            encounter=op["encounter"],
            start=op["start"],
            greedy_alive=not item["dead"],
        )
        if item["track"] == "openings":
            cloud_openings.append(row)
        else:
            row["greedy_end_hp"] = op["start"]["hp"] - item["hp_loss"]
            cloud_bleed.append(row)

    staged = stage_s16_job(
        evaluator_dir=args.evaluator.resolve(),
        version=version,
        run_name=live_root.name,
        panel_sha256=panel_sha,
        actor_sha256=actor_sha,
        openings_rows=cloud_openings,
        hp_bleed_rows=cloud_bleed,
        mode="smoke" if args.smoke else "solver_review",
        opening_index=0 if args.smoke else None,
    )

    local_doc = dict(
        schema=16,
        version=version,
        arm=arm,
        run=live_root.name,
        receipt=receipt,
        panel_sha256=panel_sha,
        actor_sha256=actor_sha,
        k_draws=args.draws,
        job_id=staged["job"]["id"],
        job_bytes=staged["job"]["bytes"],
        deaths=len(cloud_openings),
        hp_bleed=len(cloud_bleed),
        trials=trials,
    )
    trials_path = out_dir / "local_trials.json"
    atomic_write_bytes(trials_path, canonical_bytes(local_doc))

    print(
        f"[capture] STAGED job_id={staged['job']['id']} ({staged['job']['bytes'] / 1024:.1f} KiB) "
        f"deaths={len(cloud_openings)} hp_bleed={len(cloud_bleed)}",
        flush=True,
    )
    print(f"[capture] local trials written to {trials_path}", flush=True)
    return 0


def build_cloud_prompt(job_record: dict) -> str:
    job = job_record["job"]
    jid = job["id"]
    version = job["version"]
    run_name = job["run"]
    mode = job_record.get("mode", "solver_review")
    return (
        f"Run the patched Schema 16 v{version} ({mode}) CombatSolver review for pending Helmer job "
        f'job_id={jid} (http://{HELMER_IP}:8847, schema=16, version={version}, run="{run_name}"). '
        'Step 1: Run python3 "$(git rev-parse --show-toplevel)/scripts/patch_cloud_evaluator.py" to patch '
        "/workspace/target-eval/bridge. If the local checkout predates V2, fetch it from origin/main "
        "(git fetch origin main && git show origin/main:scripts/patch_cloud_evaluator.py > /tmp/patch_cloud_evaluator.py "
        "&& python3 /tmp/patch_cloud_evaluator.py) without mutating the repo workspace. "
        "Verify STS2ML_CLOUD_EVAL_PATCH_V2 is in evaluate.py and STS2ML_CLOUD_POLL_PATCH_V2 is in poll.py. "
        "Do NOT weaken any SHA-256, sandbox, or CombatSolver verification checks. "
        f"Step 2: Run python3 /workspace/target-eval/bridge/poll.py --host {HELMER_IP} so it fetches /v1/latest, "
        f"downloads job {jid}, runs isolated clean-host CombatSolver verification with deterministic victory-relic "
        f"accounting, syncs /v1/progress/{jid} every 16 rows, and PUTs the final envelope to "
        f"http://{HELMER_IP}:8847/v1/results/{jid} (verifying HTTP 200/201). "
        "Step 3: Report verified vs failed opening counts, total solver seconds, and HTTP PUT status."
    )


def cmd_launch(args: argparse.Namespace) -> int:
    eval_dir = args.evaluator.resolve()
    job_path = eval_dir / "s16-job.json"
    if not job_path.is_file():
        raise FileNotFoundError(f"No staged S16 job found at {job_path}. Run `capture` first.")
    record = json.loads(job_path.read_bytes().decode("utf-8"))
    jid = record["job"]["id"]
    if args.job_id and args.job_id != jid:
        raise ValueError(f"Staged s16-job.json has job_id={jid}, does not match --job-id {args.job_id}")

    prompt = build_cloud_prompt(record)
    if args.dry_run:
        print(prompt)
        return 0

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(("OPENAI_", "AZURE_OPENAI_", "CODEX_"))
    }
    log_path = eval_dir / f"cloud-s16-v{record['version']}-{jid[:8]}.log"
    cmd = [
        "codex",
        "exec",
        "--cloud",
        "--env",
        CLOUD_ENV_ID,
        "-m",
        CLOUD_MODEL,
        prompt,
    ]
    print(f"[launch] Invoking codex exec --cloud for job_id={jid} (log: {log_path})", flush=True)
    with log_path.open("w", encoding="utf-8") as logf:
        logf.write(f"job_id={jid}\ncmd={cmd}\n\n")
        logf.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=args.timeout,
        )
        logf.write(f"\nEXIT_CODE={proc.returncode}\n")
    print(f"[launch] codex exec exited rc={proc.returncode} (see {log_path})", flush=True)
    return proc.returncode


def compute_curriculum_weights(joined_rows: list[dict]) -> dict:
    """Compute exact gap-vN encounter shares using the verified curriculum_shadow formula."""
    stats: dict[str, Counter] = defaultdict(Counter)
    for row in joined_rows:
        if not row["verified"]:
            continue
        enc = row["encounter"]
        s = stats[enc]
        greedy = row["greedy"]
        samples = row["sampled"]
        solver = row["solver"]
        if row["track"] == "openings":
            best5 = any(x["alive"] for x in samples)
            s["losses"] += 1
            s["greedy"] += int(greedy["alive"])
            s["best5"] += int(best5)
            s["solver_survived"] += int(solver["alive"])
            s["solver_deaths"] += int(not solver["alive"])
            s["joint_unsolved"] += int(not (solver["alive"] or best5 or greedy["alive"]))
            s["solver_only"] += int(solver["alive"] and not best5 and not greedy["alive"])
        elif row["track"] == "hp_bleed":
            s["hp_rows"] += 1
            s["sample_hp"] += max(x["hp"] for x in samples) - greedy["hp"]
            s["solver_hp"] += solver["end_hp"] - greedy["hp"]
            if greedy["alive"] and solver["alive"]:
                s["paired_survivors"] += 1
                s["potions_saved"] += solver["potions_left"] - greedy["potions"]

    def _shares(counts: dict[str, float]) -> dict[str, float]:
        total = math.fsum(counts.values())
        return {k: v / total for k, v in counts.items()} if total > 0 else {k: 0.0 for k in counts}

    raw_combat = {
        k: max(0, s["best5"] - s["greedy"])
        + 0.03 * max(0, s["sample_hp"])
        + 0.01 * max(0, s["sample_hp"], s["solver_hp"])
        for k, s in stats.items()
    }
    raw_replay = {k: float(s["solver_deaths"]) for k, s in stats.items()}
    combat_share = _shares(raw_combat)
    replay_share = _shares(raw_replay)

    recommendations = []
    for enc in sorted(
        stats,
        key=lambda k: (-(combat_share[k] + replay_share[k]), -combat_share[k], k),
    ):
        s = stats[enc]
        recommendations.append(
            dict(
                encounter=enc,
                combat_practice_share=combat_share[enc],
                seed_replay_share=replay_share[enc],
                fresh_losses=int(s["losses"]),
                best5_rescues=int(s["best5"]),
                solver_rescues=int(s["solver_survived"]),
                solver_deaths=int(s["solver_deaths"]),
                hp_bleed_rows=int(s["hp_rows"]),
                sample_hp_gain=int(s["sample_hp"]),
                solver_hp_gain=int(s["solver_hp"]),
            )
        )
    return dict(
        per_encounter_recommendations=recommendations,
        encounters={k: dict(v) for k, v in stats.items()},
    )


def join_and_report(
    *,
    local_doc: dict,
    cloud_envelope: dict,
    out_dir: Path,
) -> dict:
    """Strictly verify cloud solver envelope, join with local trials, and write report artifacts."""
    jid = local_doc["job_id"]
    if cloud_envelope.get("job_id") != jid:
        raise ValueError(f"Cloud envelope job_id mismatch: {cloud_envelope.get('job_id')} != {jid}")
    if cloud_envelope.get("schema") != 16 or cloud_envelope.get("version") != local_doc["version"]:
        raise ValueError("Cloud envelope schema/version mismatch")

    report = cloud_envelope["report"]
    cloud_by_idx = {r["index"]: r for r in report.get("results", [])}
    fail_by_idx = {f["index"]: f for f in report.get("failures", [])}

    joined = []
    for tr in local_doc["trials"]:
        idx = tr["row_index"]
        if idx in cloud_by_idx:
            cr = cloud_by_idx[idx]
            if (
                cr.get("seed_id") != tr["seed"]
                or cr.get("encounter") != tr["encounter"]
                or cr.get("opening_sha256") != tr["opening_sha256"]
                or cr.get("solver", {}).get("verified") is not True
            ):
                raise ValueError(f"Unverified or mismatched cloud solver row at index {idx}")
            joined.append(dict(tr, verified=True, solver=cr["solver"], failure=None))
        else:
            joined.append(
                dict(
                    tr,
                    verified=False,
                    solver=None,
                    failure=fail_by_idx.get(idx, dict(index=idx, stage="unknown", reason="missing")),
                )
            )

    weights = compute_curriculum_weights(joined)

    # Validate recommendation compatibility with schema14_gap.from_recommendation()
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "recommendation.json"
    rec_doc = dict(
        schema=16,
        version=local_doc["version"],
        arm=local_doc["arm"],
        job_id=jid,
        cloud_status=cloud_envelope["status"],
        per_encounter_recommendations=weights["per_encounter_recommendations"],
    )
    atomic_write_bytes(rec_path, (json.dumps(rec_doc, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    if weights["per_encounter_recommendations"]:
        gap.from_recommendation(rec_path)

    # Write fights.csv
    csv_path = out_dir / "fights.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "opening",
                "track",
                "seed",
                "encounter",
                "location",
                "ordinal",
                "start_hp",
                "greedy_hp_loss",
                "greedy_alive",
                "greedy_hp",
                "survivals_in_5",
                "verified",
                "solver_alive",
                "solver_hp",
                "hp_diff",
                "failure_reason",
                "opening_sha256",
            ]
        )
        for r in joined:
            s5 = sum(1 for x in r["sampled"] if x["alive"])
            sol = r["solver"]
            hp_diff = (
                (sol["end_hp"] - r["greedy"]["hp"])
                if (r["verified"] and r["greedy"]["alive"] and sol["alive"])
                else ""
            )
            writer.writerow(
                [
                    r["row_index"],
                    r["track"],
                    r["seed"],
                    r["encounter"],
                    f"{r['loc'][0]}-{r['loc'][1]}",
                    r["ordinal"],
                    r["start_hp"],
                    r["hp_loss"],
                    r["greedy"]["alive"],
                    r["greedy"]["hp"],
                    s5,
                    r["verified"],
                    sol["alive"] if sol else "",
                    sol["end_hp"] if sol else "",
                    hp_diff,
                    r["failure"]["reason"] if r["failure"] else "",
                    r["opening_sha256"],
                ]
            )

    # Aggregate summary metrics
    deaths = [r for r in joined if r["track"] == "openings"]
    bleeds = [r for r in joined if r["track"] == "hp_bleed"]
    v_deaths = [r for r in deaths if r["verified"]]
    v_bleeds = [r for r in bleeds if r["verified"]]
    solver_rescues = sum(1 for r in v_deaths if r["solver"]["alive"])
    both_sample_and_solver = sum(
        1 for r in v_deaths if r["solver"]["alive"] and any(x["alive"] for x in r["sampled"])
    )
    solver_only = sum(
        1 for r in v_deaths if r["solver"]["alive"] and not any(x["alive"] for x in r["sampled"])
    )
    sample_only = sum(
        1 for r in v_deaths if (not r["solver"]["alive"]) and any(x["alive"] for x in r["sampled"])
    )
    both_died = sum(
        1 for r in v_deaths if (not r["solver"]["alive"]) and not any(x["alive"] for x in r["sampled"])
    )
    bleed_diffs = [
        r["solver"]["end_hp"] - r["greedy"]["hp"]
        for r in v_bleeds
        if r["greedy"]["alive"] and r["solver"]["alive"]
    ]

    summary = dict(
        schema=16,
        version=local_doc["version"],
        arm=local_doc["arm"],
        job_id=jid,
        cloud_status=cloud_envelope["status"],
        total_openings=len(joined),
        verified=len(v_deaths) + len(v_bleeds),
        failed=len(joined) - (len(v_deaths) + len(v_bleeds)),
        deaths=dict(
            total=len(deaths),
            verified=len(v_deaths),
            solver_rescues=solver_rescues,
            solver_and_sample=both_sample_and_solver,
            solver_only=solver_only,
            sample_only=sample_only,
            both_died=both_died,
        ),
        hp_bleed=dict(
            total=len(bleeds),
            verified=len(v_bleeds),
            solver_survived=sum(1 for r in v_bleeds if r["solver"]["alive"]),
            median_hp_gain=statistics.median(bleed_diffs) if bleed_diffs else None,
            mean_hp_gain=(sum(bleed_diffs) / len(bleed_diffs)) if bleed_diffs else None,
        ),
        top_encounters=weights["per_encounter_recommendations"][:12],
        failures=[r["failure"] for r in joined if not r["verified"]],
    )
    atomic_write_bytes(
        out_dir / "summary.json",
        (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8"),
    )

    lines = [
        f"# Schema 16 v{local_doc['version']} ({local_doc['arm']}) Cloud CombatSolver Curriculum Review",
        "",
        f"- **Job ID:** `{jid}` (`status={cloud_envelope['status']}`)",
        f"- **Verified:** **{summary['verified']}/{summary['total_openings']}** "
        f"(deaths: {len(v_deaths)}/{len(deaths)}, HP-bleed: {len(v_bleeds)}/{len(bleeds)}, "
        f"failures: {summary['failed']})",
        f"- **Solver rescues on greedy deaths:** **{solver_rescues}/{len(v_deaths)}** "
        f"(sample+solver={both_sample_and_solver}, solver-only={solver_only}, "
        f"sample-only={sample_only}, both-died={both_died})",
    ]
    if bleed_diffs:
        lines.append(
            f"- **HP-bleed solver advantage:** median **+{summary['hp_bleed']['median_hp_gain']:.1f} HP**, "
            f"mean **+{summary['hp_bleed']['mean_hp_gain']:.1f} HP** across {len(bleed_diffs)} paired survivors"
        )
    lines.extend(
        [
            "",
            "## Top Recommended Curriculum Encounters",
            "",
            "| Encounter | Combat Share | Seed Replay Share | Losses | Best-5 | Solver Surv | Solver Died |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rec in weights["per_encounter_recommendations"][:15]:
        lines.append(
            f"| `{rec['encounter']}` | {rec['combat_practice_share']:.3f} | "
            f"{rec['seed_replay_share']:.3f} | {rec['fresh_losses']} | {rec['best5_rescues']} | "
            f"{rec['solver_rescues']} | {rec['solver_deaths']} |"
        )
    if summary["failures"]:
        lines.extend(["", "## Failures", ""])
        for f in summary["failures"]:
            lines.append(f"- index {f['index']}: `{f['stage']}` — `{f['reason']}`")
    lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def cmd_report(args: argparse.Namespace) -> int:
    version = int(args.version)
    work_dir = (args.out or (REPO_ROOT / "artifacts" / f"s16-curriculum-v{version}")).resolve()
    local_path = work_dir / "local_trials.json"
    if not local_path.is_file():
        raise FileNotFoundError(f"Missing local trials file: {local_path}")
    local_doc = json.loads(local_path.read_bytes().decode("utf-8"))
    jid = args.job_id or local_doc["job_id"]

    eval_dir = args.evaluator.resolve()
    inbox_path = eval_dir / "inbox" / f"{jid}.json"
    quar_path = eval_dir / "quarantine" / f"{jid}.json"
    if inbox_path.is_file():
        cloud_path = inbox_path
    elif quar_path.is_file():
        cloud_path = quar_path
    else:
        raise FileNotFoundError(
            f"Cloud result not found in {inbox_path} or {quar_path} yet."
        )
    cloud_env = json.loads(cloud_path.read_bytes().decode("utf-8"))
    summary = join_and_report(local_doc=local_doc, cloud_envelope=cloud_env, out_dir=work_dir)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", type=Path, default=DEFAULT_EVALUATOR_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("capture", help="Replay S16 Block 1 games locally, run K sampled draws, and stage S16 cloud ZIP.")
    cap.add_argument("--root", type=Path, default=s16_config.DEFAULT_LIVE_ROOT)
    cap.add_argument("--version", type=int, required=True)
    cap.add_argument("--arm", choices=("ema", "ema5m", "raw"), default="ema")
    cap.add_argument("--hp-bleed", type=int, default=40)
    cap.add_argument("--draws", type=int, default=5)
    cap.add_argument("--workers", type=int, default=2)
    cap.add_argument("--max-seeds", type=int, default=192)
    cap.add_argument("--idle-priority", action="store_true", default=True)
    cap.add_argument("--no-idle-priority", dest="idle_priority", action="store_false")
    cap.add_argument("--smoke", action="store_true", help="Stage a 1-opening smoke job instead of full solver_review.")
    cap.add_argument("--out", type=Path, default=None)

    ln = sub.add_parser("launch", help="Trigger Codex Cloud sts2-evaluator via codex exec --cloud.")
    ln.add_argument("--job-id", default=None)
    ln.add_argument("--timeout", type=int, default=5400)
    ln.add_argument("--dry-run", action="store_true")

    rep = sub.add_parser("report", help="Join landed cloud CombatSolver envelope with local trials and compute gap weights.")
    rep.add_argument("--version", type=int, required=True)
    rep.add_argument("--job-id", default=None)
    rep.add_argument("--out", type=Path, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "capture":
        return cmd_capture(args)
    if args.command == "launch":
        return cmd_launch(args)
    if args.command == "report":
        return cmd_report(args)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
