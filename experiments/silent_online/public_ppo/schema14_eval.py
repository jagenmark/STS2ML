"""Evaluate the latest published EMA on paired held-out full games, CPU only."""
import argparse
import hmac
import pickle
import zlib
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from contextlib import ExitStack, closing

from schema14_ema_archive import load_ema, prune, save_ema
from schema14_headroom import WindowTimeout, evaluation_window
from schema14_main import (OUT, DLL, COMBAT_MANIFEST, MACRO_MANIFEST, COMBAT_V2,
                           ROUTES, SEQUENCED, CURSED, EVENTS, EVENT_MANIFEST, CALC_MANIFEST,
                           actor_dll, guard, published_contract)


class Headroom(RuntimeError):
    """Only resource contention is retryable."""


def pending_checkpoint(train, folder, version):
    folder.mkdir(exist_ok=True)
    links = list(folder.glob("v*.pt"))
    if not links:
        path = folder / f"v{version}.pt"
        os.link(train / path.name, path)
        return path
    if len(links) != 1 or int(links[0].stem[1:]) > version:
        raise ValueError("Unexpected pending EMA checkpoint")
    return links[0]


def game_result(folder, key, version, mode, i, play, identity=COMBAT_MANIFEST):
    if folder is None:
        return play()
    name = f"v{version}-{mode}-{i}.trace"
    path = folder / name
    # Only deserialize traces authenticated by this Windows user's local key.
    def signature(payload):
        return hmac.digest(key, (identity + name).encode() + payload, "sha256")
    if path.exists():
        data = path.read_bytes()
        if not hmac.compare_digest(data[:32], signature(data[32:])):
            raise ValueError("Invalid EMA trace signature")
        return pickle.loads(zlib.decompress(data[32:]))
    result = play()
    payload = zlib.compress(pickle.dumps(result, protocol=5), 1)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(signature(payload) + payload)
    tmp.replace(path)
    return result


def journal_identity(manifest, version, rules):
    # The v12560 panel started under v2 before journal versioning. Its existing
    # signatures are valid only for this exact contract and menu version.
    from schema14_main import MODE_MANIFEST
    if version == 12560 and manifest == MODE_MANIFEST and rules == "s14-fast18b-seeded-a10-v2":
        return manifest
    return f"{manifest}/{rules}/"


def archive_snapshot(training):
    """Retain the training-only marker until save_ema filters the auxiliary heads."""
    snapshot = {k: training[k] for k in ("version", "decisions", "manifest", "vocab", "plan", "ema")}
    for key in ("value_head", "aux234"):
        if key in training:
            snapshot[key] = training[key]
    return snapshot


def budget():
    if not (OUT.parent / "s14-cpu.lock").exists():
        raise Headroom("Training inactive")
    try:
        free = guard()
    except RuntimeError as exc:
        if str(exc).startswith("Pilot headroom:"):
            raise Headroom(str(exc)) from exc
        raise
    if (OUT / "STOP").exists():
        raise RuntimeError("Training paused")
    if free["ram"] < 5 or free["commit"] < 9 or free["disk"] < 16:
        raise Headroom(f"Yield to main training: {free}")
    return free


def choose(logits, mode, rng):
    import numpy as np
    from schema14_collect import _sample
    if mode == "sampled":
        return _sample(logits, rng)[0]
    if mode != "greedy" or not np.isfinite(logits).all():
        raise ValueError("Invalid policy or logits")
    return int(np.argmax(logits))


def evaluate(n, folder=None, key=None, backfill=None, *, hybrid=None):
    if hybrid is not None and (backfill is not None or not folder or not key or n != 192):
        raise ValueError("Hybrid evaluation requires its own authenticated 192-seed journal")
    free = budget()
    if free["ram"] < 5.6:
        raise Headroom(f"Waiting for evaluator startup memory: {free}")
    status = json.loads((OUT / "watch-state.json").read_text(encoding="utf-8-sig"))
    if status["status"] != "healthy" or time.time() - (OUT / "watch-state.json").stat().st_mtime > 90:
        raise Headroom("Training under recovery")
    import numpy as np
    import torch
    from schema14_model import PublicTrunk
    from schema14_heads import PublicPolicy
    from schema14_native import NativeActor
    from schema14_env import Lane, _SNAPSHOT
    from schema14_actions import encode_actions
    from schema14_public import encode_public
    from schema14_packed import Encoder
    torch.set_num_threads(1)
    if torch.version.cuda or torch.version.hip:
        raise RuntimeError("Use the CPU environment")
    train = OUT / "train"
    latest = json.loads((train / "latest.json").read_bytes())
    version = latest["version"]
    if published_contract(train, latest) not in COMBAT_V2:
        raise ValueError("Require combat v2")
    if backfill is not None:
        version = backfill
    source = train / f"v{version}.pt"
    if hybrid is not None:
        version = hybrid.version
        source = OUT / "ema-archive" / f"v{version}.pt"
    elif folder is not None and not backfill:
        source = pending_checkpoint(train, folder, version)
        version = int(source.stem[1:])
    if hybrid is not None:
        saved = load_ema(source)
    elif backfill and not source.exists():
        saved = load_ema(OUT / "ema-archive" / source.name)
    else:
        saved = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    c, t = saved["contract"], saved["training"]
    identity = t["manifest"]
    if (identity not in COMBAT_V2
            or hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest() != identity
            or t["version"] != version or (not backfill and version == latest["version"] and identity != latest["manifest"]) or t["vocab"] != c["vocab"]
            or hashlib.sha256(actor_dll(identity).read_bytes()).hexdigest() != c["dll"]):
        raise ValueError("Checkpoint mismatch")
    if identity in EVENTS:
        from schema14_event_probe import aliases, share, transfer_gain
        from schema14_events import MARKER
        from schema14_main import event_start, curse_start, sequence_start
        curse = curse_start(train, identity, version, sequence_start(train, identity, version))
        gain = transfer_gain(version, event_start(train, identity, version, curse))
        mapping = aliases(c["vocab"])
    lane_factory = Lane.fast18b
    if identity in SEQUENCED:
        from schema14_sequence_lane import SequenceLane, project as project_sequence
        from functools import partial
        lane_factory = partial(SequenceLane.deployed, events=identity in EVENTS)
    with torch.device("meta"):
        trunk = PublicTrunk(len(c["vocab"]), **c["shape"])
        policy = PublicPolicy(trunk.width)
    weights = {k.removeprefix("actor."): v for k, v in t["ema"].items() if k.startswith("actor.")}
    actor = NativeActor(actor_dll(identity), trunk, policy, behavior=weights)
    encoder = Encoder(c["vocab"])
    report = dict(schema=14, checkpoint=f"v{version}", manifest=identity,
                  act_list="seeded", half_life=t["plan"]["half_life"], decisions=t["decisions"],
                  weights="ema", games=n, sampled=[], greedy=[], menu_rules=_SNAPSHOT)
    trace_identity = journal_identity(identity, version, _SNAPSHOT)
    if hybrid is None:
        from schema14_report import Trace, publish, value_reader
        critic = value_reader(c,t)
        panels = {"sampled":[], "greedy":[]}
        from schema14_valuation import capture, valuation, archive
        old = archive(OUT, version, n) if backfill else None
    else:
        hybrid.validate(report)
        old = None
    if n == 192 and not backfill and hybrid is None:
        snapshot = archive_snapshot(t)
    del t, saved, weights
    print(version, report["half_life"], flush=True)
    budget()
    with ExitStack() as stack:
        lane = None
        for i in range(n):
            seed = f"S14_EVAL_{i:07d}"
            for mode in (hybrid.modes(i) if hybrid else ("sampled", "greedy")):
                if old and i not in old[mode]["indices"]:
                    continue
                budget()
                def play():
                    nonlocal lane
                    if lane is None:
                        # Fully journaled panels can be scored without a simulator.
                        engine_dir = stack.enter_context(tempfile.TemporaryDirectory())
                        lane = stack.enter_context(closing(lane_factory(Path(engine_dir), combat_v2=True)))
                    lane.macro_enabled = identity in ROUTES
                    rng = np.random.default_rng(14000000+i)
                    frame = lane.reset(seed)
                    trace = None if hybrid else Trace(seed)
                    bosses = set()
                    while not frame.done:
                        if frame.steps % 128 == 0:
                            budget()
                        project = encoder.compiled.encode_public if encoder.compiled else encode_public
                        public = project(frame.state, pile_record=lane.pile_record)
                        public["mode"] = 1  # Full game, including combat.
                        original_frame = frame
                        menu = encode_actions(frame.state, frame.actions, public)
                        if lane.macro_enabled and public["macro"]:
                            from dataclasses import replace
                            menu = lane.macro_memory.project(frame.state, public, menu)
                            frame = replace(frame, actions=tuple(menu["bindings"]))
                        if identity in SEQUENCED:
                            public, menu = project_sequence(
                                lane, frame.state, public, menu,
                                curses=identity in CURSED,
                                events=identity in EVENTS,
                                calc=identity == CALC_MANIFEST)
                        value = None
                        if public["macro"]:
                            with torch.no_grad():
                                inputs = encoder(public, menu)
                                if identity in EVENTS and frame.state["decision"] == "event_choice":
                                    inputs = share(inputs, mapping, c["vocab"][MARKER], gain)
                                result = actor.forward(inputs)
                                logits = result["logits"]
                                if not hybrid:
                                    value = critic.public_values(torch.from_numpy(result["context"]), torch.tensor([True]))[0].item()
                        else:
                            _, logits = actor.encode_and_score(encoder, public, menu)
                        if value is not None and (backfill or i % 6 == 0):
                            capture(trace, original_frame, value,
                                    lane.macro_memory if lane.macro_enabled else None)
                        if hybrid:
                            ctx = frame.state["context"]
                            if frame.state["decision"] == "combat_play" and ctx.get("room_type") == "Boss":
                                bosses.add(ctx["act"])
                            picked = hybrid.pick(logits, mode, public["macro"], rng)
                        else:
                            picked = choose(logits,mode,rng)
                        before = frame
                        frame = lane.step(frame.actions[picked])
                        if trace is not None:
                            trace.step(before,picked,frame.state,logits,value)
                    if hybrid:
                        return dict(lane.terminal_report(), seed=seed, deck_size=lane.frame.state["player"]["deck_size"],
                                    reached_a2_boss=2 in bosses, reached_a3_boss=3 in bosses)
                    return trace.finish(lane)
                if hybrid:
                    hybrid.accept(mode, i, game_result(folder, key, version, mode, i, play, hybrid.identity))
                    continue
                panels[mode].append(game_result(folder, key, version, mode, i, play, trace_identity))
                receipt = panels[mode][-1][0]
                if old and receipt != old[mode]["receipts"][i]:
                    raise ValueError(f"Replay mismatch: {mode} {i} {receipt} vs {old[mode]['receipts'][i]}")
                report[mode].append(receipt)
            if hybrid and ((i+1) % 16 == 0 or i == 0):
                hybrid.publish(i+1)
            if i % 16 == 0:
                print(i+1, flush=True)
    if hybrid:
        return hybrid.summary(n)
    values = {}
    if n == 192:
        for mode, results in panels.items():
            traces = [t for _, t in results]
            values[mode] = valuation(traces, actor, encoder, critic, budget,
                                     curses=identity in CURSED)
            print(mode, values[mode]["macro_sample"], flush=True)
    if old:
        from schema14_report import legacy
        for mode, entry in old.items():
            legacy.write(entry["path"], dict(entry["summary"], **values[mode]))
        return None
    report["timestamp"] = time.time()
    report["summary"] = {m: dict(wins=sum(x["win"] for x in report[m]),
                                  mean_floor=sum(x["floor"] for x in report[m])/n,
                                  caps=sum(x["step_limit"] for x in report[m]))
                         for m in ("sampled", "greedy")}
    if n == 192:
        budget()
        save_ema(OUT / "ema-archive", c, snapshot, report)
    publish(report, panels, OUT if n == 192 else OUT / "paired-evals" / "smoke", values)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=192)
    parser.add_argument("--backfill", type=int, help="Revalue a complete archived 192-pair report")
    args = parser.parse_args()
    if args.backfill is not None and (args.backfill <= 0 or args.pairs != 192):
        parser.error("Expected positive version and 192 pairs")
    if args.pairs <= 0:
        parser.error("Expected positive pairs")
    dest = OUT / "paired-evals"
    dest.mkdir(exist_ok=True)
    lock = os.open(dest / "cpu.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY)
    try:
        key = os.environ.pop("S14_EVAL_KEY", None)
        journal = f"backfill-v{args.backfill}" if args.backfill else "pending"
        folder = dest / journal if args.pairs == 192 and key else None
        if folder:
            folder.mkdir(exist_ok=True)
        try:
            def check_training():
                if (OUT / "STOP").exists() or not (OUT.parent / "s14-cpu.lock").exists():
                    raise Headroom("Waiting for active training")
            with evaluation_window(dest, check_training):
                result = evaluate(args.pairs, folder, bytes.fromhex(key) if folder else None, args.backfill)
        except (Headroom, WindowTimeout) as exc:
            print(exc, flush=True)
            raise SystemExit(75) from None
        if args.backfill:
            if folder:
                for mode in ("sampled", "greedy"):
                    for i in range(args.pairs):
                        (folder / f"v{args.backfill}-{mode}-{i}.trace").unlink(missing_ok=True)
            raise SystemExit(0)
        path = dest / f"{result['checkpoint']}-{args.pairs}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(path)
        print(result["summary"])
        if folder is not None:
            for mode in ("sampled", "greedy"):
                for i in range(args.pairs):
                    (folder / f"{result['checkpoint']}-{mode}-{i}.trace").unlink(missing_ok=True)
            (folder / f"{result['checkpoint']}.pt").unlink()
        if args.pairs == 192:
            try:
                print("EMA archive removed", prune(OUT / "ema-archive", execute=True))
            except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
                print("EMA retention deferred", exc, flush=True)
    finally:
        os.close(lock)
