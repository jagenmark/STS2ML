"""Rehearse saved Schema 13 lanes on an authenticated runtime without playing.

The probe replays stored histories, validates their final digests and encodes
the next public menu. It never dispatches that menu or produces an update.
"""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from boss_switch import input_sha, paused_at
from decision_panel import ready
from policy_pilot import MAIN, digest, read


def validate_runtime(saved, current, target):
    """Only the recorded source or the currently configured host may be tested."""
    source = saved["seed_replay_state"]["runtime"]
    selected = [target["host"], target["runtime_sha256"]]
    if selected != source and selected != [current["host"], current["runtime_sha256"]]:
        raise ValueError("Unrelated runtime")
    if any(saved[k] != current[k] for k in ("encounter_replay", "seed_replay")):
        raise ValueError("Changed replay settings")
    return selected != source


def prepare(saved, migrate):
    """Use the same fresh-start invalidation as ppo_timed on a private decoded copy."""
    n = 0
    if migrate:
        for actor in saved["actors"]:
            for lane in actor["lanes"]:
                if lane and not lane["ep"].get("replayed"):
                    lane["ep"].pop("start_digest", None)
                    lane["ep"].pop("active_fight", None)
                    n += 1
    return n


def check_state(initial, actor, saved):
    if (actor.generations != initial or actor.ordinal != saved["ordinal"] or actor.recovery_receipts
            or any(actor.save_replay_failures)):
        raise ValueError("Host recovery, replay error or unexpected seed change")
    result = []
    for orig, ep, game, aux in zip(saved["lanes"], actor.episodes, actor.games, actor.aux_backfill, strict=True):
        if orig is None and ep is None:
            if aux.snapshot():
                raise ValueError("Unexpected pending labels on an empty lane")
            result.append(None)
            continue
        if orig is None or ep is None:
            raise ValueError("Lost or created a lane")
        if (ep.seed != orig["ep"]["seed"] or ep.steps != orig["ep"]["steps"]
                or bool(ep.replayed) != bool(orig["ep"].get("replayed"))
                or ep.rng.bit_generator.state != orig["ep"]["rng"]):
            raise ValueError("Restored actor position or policy RNG changed")
        pending = orig.get("aux_backfill", [])
        if aux.seed != ep.seed or aux.snapshot() != pending:
            raise ValueError("Changed pending labels")
        expected = orig.get("fork", orig)["expected_digest"]
        if not expected or game._game._observation_digest() != expected:
            raise ValueError("Restored game state disagrees")
        _, row = game.features(include_teacher=False)
        if not len(row[1]) or len(row[1]) != len(row[2]):
            raise ValueError("Missing or invalid legal menu")
        result.append(dict(state=expected, public=input_sha(row), options=len(row[1]), pending=len(pending),
                           replay=bool(orig["ep"].get("replayed")), save="continue_save" in orig))
    return result


def summarize(rows, n):
    if len(rows) != n:
        raise ValueError("Missing lanes")
    live = [r for r in rows if r is not None]
    return dict(lanes=n, live=len(live), replay=sum(r["replay"] for r in live),
                save=sum(r["save"] for r in live), choices=sum(r["options"] for r in live),
                pending=sum(r["pending"] for r in live),
                fingerprint=sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest())


def rehearse(marker, current, target, scratch, helper, guard):
    from encounter_replay import EncounterPool, ReplayConfig, SeedReplayConfig, SeedReplayPool
    from pipeline_state import LANES
    from ppo_timed import TimedActor

    version = marker["version"]
    file = MAIN / f"boundary-{version}.json"
    raw = file.read_bytes()
    if sha256(raw).hexdigest() != marker["marker"]:
        raise ValueError("Changed source boundary")
    data = json.loads(raw)
    del raw
    if data["version"] != version or data["weights"] != marker["weights"]:
        raise ValueError("Unexpected checkpoint identity")
    migrate = validate_runtime(data, current, target)
    cleared = prepare(data, migrate)
    replay, seed_config = ReplayConfig(**data["encounter_replay"]), SeedReplayConfig(**data["seed_replay"])
    pool = EncounterPool(replay.pool_size, replay.max_uses)
    runtime_key = [target["host"], target["runtime_sha256"]]
    seeds = SeedReplayPool(seed_config, runtime_key, None if migrate else data["seed_replay_state"])
    rows = []
    for i, saved in enumerate(data["actors"]):
        guard()
        work = scratch/f"v{version}-pair{i}"
        work.mkdir()
        with closing(TimedActor(i, work, work, replay=replay, seed_replay=seed_config, replay_pool=pool,
                                seed_pool=seeds, save_replay_host=helper, act1_elite_bonus=0.)) as actor:
            actor.panel = None
            initial = actor.generations.copy()
            actor.recover(saved, restore_budget=None)
            rows.extend(check_state(initial, actor, saved))
        print("verified", version, i+1, "/", len(data["actors"]), flush=True)
    stats = summarize(rows, LANES)
    expected = marker["cpu_restore"]
    if (stats["live"], stats["save"], stats["replay"]) != (
            expected["open"], expected["save_backed"], expected["replay"]):
        raise ValueError("Restored lane counts disagree")
    return dict(version=version, marker=marker["marker"], migration=migrate,
                cleared_fresh=cleared, original_entries=len(data["seed_replay_state"]["entries"]),
                retained_entries=len(seeds.entries), **stats)


def run(args):
    from numeric import SCHEMA
    from pimc_eval import build_clone_host
    from policy_options import ACTIVE
    from ppo_timed import TimedActor, verify_runtime
    from rollout import host
    from settings import PATCH_RUNTIME, act_list_mode

    def guard():
        if not paused_at(21618) or not ready(args.out.parent, 5.5):
            raise RuntimeError("Pause or resource guard")

    if (SCHEMA != 13 or ACTIVE != dict(commit_smith=True) or act_list_mode() != "seeded"
            or TimedActor.lanes != 2 or not PATCH_RUNTIME):
        raise ValueError("Use the frozen two-lane Schema 13 environment and binding Smith")
    guard()
    audit = read(args.audit)
    path = MAIN/"protocol.json"
    if digest(path) != audit["protocol"]:
        raise ValueError("Protocol changed after CPU audit")
    current = read(path)
    if current.get("act1_elite_bonus") != 0. or not current.get("commit_smith"):
        raise ValueError("Unexpected main protocol")
    records = {r["version"]: r for r in audit["records"]}
    target = verify_runtime(PATCH_RUNTIME)
    for v in args.versions:
        if [target["host"], target["runtime_sha256"]] not in (
                records[v]["recorded_replay_runtime"], [current["host"], current["runtime_sha256"]]):
            raise ValueError("Host does not match the candidate or main")
    with tempfile.TemporaryDirectory(prefix="resume-lanes-", dir=args.out.parent.resolve()) as tmp:
        scratch = Path(tmp)
        helper = build_clone_host(scratch, host, runtime=PATCH_RUNTIME)
        results = [rehearse(records[v], current, target, scratch, helper, guard) for v in args.versions]
    guard()
    return dict(runtime=target, name=PATCH_RUNTIME.name, protocol=audit["protocol"],
                audit=digest(args.audit), policy_options=ACTIVE, records=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audit", type=Path)
    cli.add_argument("versions", nargs="+", type=int)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if (args.out.suffix != ".json" or args.out.exists() or not args.out.parent.is_dir()
            or args.out.resolve().is_relative_to(MAIN.parent) or len(set(args.versions)) != len(args.versions)):
        cli.error("Use a new private report file and distinct versions")
    result = run(args)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
