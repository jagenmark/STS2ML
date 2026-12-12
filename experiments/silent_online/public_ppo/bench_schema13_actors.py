"""Frozen CPU-only Schema 13 rollout benchmark on Windows, including the C# host.

Each variant gets a fresh helper compiled for its own runtime. The benchmark
checks the modules mapped by every process before recording a timed window.
Each actor starts fresh games at the same ordinal, with replay sampling disabled.
Live PPO measurements still include the learner, checkpointing and replay.
"""

import argparse
import ctypes
import hashlib
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

import psutil


FIELDS = ("digest", "action", "logp", "value", "macro_v", "reward", "next_v", "done", "episode_step")
ROLE_MODULES = ("_root_roles_v1", "_root_roles_v2", "_root_roles_v3")
CANONICAL_MODULES = ("_response_canonical_v2", "_response_canonical_v1")
COUNTER = ctypes.c_ulonglong


def check_module(paths, expected):
    target = Path(expected).resolve(strict=True)
    matches = [Path(p) for p in paths if Path(p).name.lower() == target.name.lower()]
    if len(matches) != 1 or not matches[0].samefile(target):
        raise RuntimeError(f"Expected {target} but found {matches}")
    return str(matches[0])


def check_canonical(source, module, instance):
    expected = next((source / f"{n}.cp314-win_amd64.pyd" for n in CANONICAL_MODULES
                     if source and (source / f"{n}.cp314-win_amd64.pyd").is_file()), None)
    if expected:
        if not module or Path(module.__file__).resolve() != expected:
            raise RuntimeError(f"Expected canonical encoder from {source}")
    elif source and module:
        raise RuntimeError(f"Unexpected canonical encoder in control {source}")
    if module and type(instance) is not module.Encoder:
        raise RuntimeError("Canonical encoder loaded but not in use by the session")
    if instance is not None and not module:
        raise RuntimeError("Unidentified session encoder")
    return module.__file__ if module else None


def check_roles(projector, expected, modules):
    name = getattr(projector, "__module__", None)
    if name in ROLE_MODULES:
        module = modules[name]
        if getattr(module, "role_board", None) is not projector:
            raise RuntimeError(f"Role projection function does not match {name}")
        role_file = Path(module.__file__).resolve()
    else:
        role_file = None
    if expected == "python" and role_file:
        raise RuntimeError(f"Expected Python role projection but found {role_file}")
    if expected not in (None, "python") and (not role_file or role_file.parent != expected):
        raise RuntimeError(f"Expected compiled roles in {expected} but found {role_file}")
    return role_file


def verify_modules(actor, runtime, native, encoder, roles, canonical):
    from settings import runtime_host

    target = runtime_host(runtime)
    engines = {}
    row_responses = []
    for game in actor.games:
        process = psutil.Process(game._game.process.pid)
        request = getattr(game._game, "_row_request", None)
        received = request.__globals__["json"].rows.serial if request else 0
        if bool(received) != (os.environ["PUBLIC_SCHEMA13_ROW_REFS"] == "1"):
            raise RuntimeError(f"Unexpected public row protocol for host {process.pid}")
        row_responses.append(received)
        engines[process.pid] = check_module((x.path for x in process.memory_maps()), target)
        env = {key.upper(): value for key, value in process.environ().items()}
        if env.get("DOTNET_READYTORUN") != os.environ["DOTNET_ReadyToRun"]:
            raise RuntimeError(f"Unexpected ReadyToRun setting in host {process.pid}")
    if len(engines) != actor.lanes:
        raise RuntimeError("The engine process count does not match the lane count")
    paths = [x.path for x in psutil.Process().memory_maps()]
    return dict(engines=engines, row_responses=row_responses, ready_to_run=os.environ["DOTNET_ReadyToRun"],
                native=check_module(paths, native), encoder=check_module(paths, encoder),
                roles=check_module(paths, roles) if roles else "python",
                canonical=check_module(paths, canonical) if canonical else "python")


def cycles(handle):
    value = COUNTER()
    if not ctypes.windll.kernel32.QueryProcessCycleTime(ctypes.c_void_p(handle), ctypes.byref(value)):
        raise ctypes.WinError()
    return value.value


def snapshot(actor):
    return cycles(-1), sum(cycles(game._game.process._handle) for game in actor.games)


def check_hosts(actor, verified):
    pids = {game._game.process.pid for game in actor.games}
    if pids != set(verified["engines"]) or len(pids) != actor.lanes:
        raise RuntimeError("An engine was replaced after module verification")


class DiscardReplays:
    def add(self, snapshot):
        pass


def worker(index, pipe, args, folder, runtime, native, codec, helper, roles):
    try:
        if args.source_root:
            sys.path.insert(0, str(args.source_root))
            for name in CANONICAL_MODULES:
                if not (args.source_root / f"{name}.cp314-win_amd64.pyd").is_file():
                    sys.modules[name] = None
        # Keep the older installed encoder independently selectable after an upgrade.
        if codec != "v4":
            sys.modules["_schema12_wire_v4"] = None
        if codec == "v2":
            sys.modules["_schema12_wire_v3"] = None
        if roles == "python":
            for name in ROLE_MODULES:
                sys.modules[name] = None
        elif roles:
            sys.path.insert(0, str(roles))
        import numpy as np
        import ppo_actor
        import schema12_features
        import schema13_native
        from encounter_replay import ReplayConfig, SeedReplayConfig
        from ppo_timed import TimedActor
        from rollout_shard import ShardPublisher
        from schema12_aux import EpisodeBackfill
        import root_signals
        from policy_options import ACTIVE
        from rollout import PrivateSession

        module = next((sys.modules[n] for n in CANONICAL_MODULES if sys.modules.get(n)), None)
        canonical = check_canonical(args.source_root, module,
                                    getattr(getattr(PrivateSession, "_wire", None), "_canonical", None))

        if ACTIVE != ({"commit_smith": True} if args.commit_smith else {}):
            raise RuntimeError(f"Unexpected policy options {ACTIVE}")
        if args.source_root:
            for name in ("ppo_actor", "rollout", "numeric", "schema12_features", "ppo_timed", "rollout_shard"):
                if Path(sys.modules[name].__file__).resolve().parent != args.source_root:
                    raise RuntimeError(f"{name} did not load from {args.source_root}")

        module = schema12_features._native
        if module is None or module.__name__ != "_schema12_wire_" + codec:
            raise RuntimeError(f"Unexpected encoder {module}")
        role_file = check_roles(root_signals._role_board, roles, sys.modules)
        weights = ppo_actor.evaluation_weights(args.checkpoint, "ema")
        actor = TimedActor(index, folder, folder, replay=ReplayConfig(save_backed=True),
                           seed_replay=SeedReplayConfig(), save_replay_host=helper)
        actor.shard_publisher = ShardPublisher()
        actor.panel = None
        actor.replay_pool = DiscardReplays()
        try:
            verified = None
            pipe.send(("ready", actor.lanes))
            while request := pipe.recv():
                trial, window, ordinal = request
                actor.episodes = [None] * actor.lanes
                actor.ordinal = [ordinal] * actor.lanes
                actor.aux_backfill = [EpisodeBackfill() for _ in range(actor.lanes)]
                actor.receipts = []
                pipe.send(("armed", index))
                if not pipe.recv():
                    break
                before = snapshot(actor)
                start = time.perf_counter()
                actor.collect(1, dict(weights))
                end = time.perf_counter()
                costs = [v - u for u, v in zip(before, snapshot(actor), strict=True)]
                if window == 0:
                    verified = verify_modules(actor, runtime, native, module.__file__, role_file, canonical)
                check_hosts(actor, verified)
                if any(x["status"] == "host_error" for x in actor.receipts) or any(actor.save_replay_failures):
                    raise RuntimeError(f"Failed host or restore on actor {index} in window {window}")
                with np.load(actor.shard_publisher.pending[-1]) as shard:
                    arrays = {name: shard[name] for name in FIELDS}
                    if args.trace:
                        np.savez(args.output / f"trace-{trial}-{index}-{window}.npz", **arrays)
                    hashes = []
                    for lane in range(actor.lanes):
                        sl = slice(lane * args.steps, (lane + 1) * args.steps)
                        hashes.append({k: hashlib.sha256(v[sl].tobytes()).hexdigest() for k, v in arrays.items()})
                pipe.send(("done", dict(actor=index, start=start, end=end, cycles=costs,
                                        panel_status=schema13_native.panel_status(),
                                        batches=actor.inference_batches, private=psutil.Process().memory_info().private,
                                        host_private=sum(psutil.Process(game._game.process.pid).memory_info().private
                                                         for game in actor.games),
                                        hashes=hashes, timing=actor.timing, modules=verified if not window else None)))
        finally:
            actor.shard_publisher.close()
            actor.close()
    except Exception:
        pipe.send(("error", traceback.format_exc()))
        raise
    finally:
        pipe.close()


def receive(pipes, phase):
    end = time.monotonic() + 180
    pending = set(pipes)
    replies = {}
    while pending:
        ready = wait(pending, max(0, end - time.monotonic()))
        if not ready:
            raise TimeoutError(phase)
        for conn in ready:
            status, data = conn.recv()
            if status != phase:
                raise RuntimeError((phase, status, data))
            pending.remove(conn)
            replies[conn] = data
    return [replies[conn] for conn in pipes]


def check_guard(args):
    if psutil.virtual_memory().available < args.available_gib * 2**30:
        raise InterruptedError("Low available RAM")
    if args.paused_run:
        events = (args.paused_run / "segments.jsonl").read_text(encoding="utf-8").splitlines()
        last = json.loads(events[-1])
        if (not (args.paused_run / "STOP").is_file() or last["event"] != "end"
                or last.get("emergency") or last.get("returncode") != 0):
            raise InterruptedError("Training is not paused at a clean boundary")


def differences(original, current):
    return {i: [k for k in old if old[k] != new[k]]
            for i, (old, new) in enumerate(zip(original, current, strict=True)) if old != new}


def variant_layout(variants, overrides, actors, lanes):
    """Keep global lane IDs and training seeds aligned across process counts."""
    total = actors * lanes
    result = {}
    for name, count in overrides:
        if name not in variants or name in result:
            raise ValueError("Specify --variant-lanes at most once per known variant")
        n = int(count)
        if n not in (2, 3, 4) or total % n:
            raise ValueError("Choose 2, 3 or 4 lanes dividing the total lane count")
        result[name] = (total // n, n)
    return {name: result.get(name, (actors, lanes)) for name in variants}


def trial(args, number, name, variant, helper, folder, reference):
    runtime, native, codec = variant
    args.actors, args.lanes = args.layouts[name]
    args.source_root = args.sources.get(name)
    os.environ.update(PUBLIC_PATCH_RUNTIME=str(runtime), PUBLIC_SCHEMA13_DLL=str(native),
                      PUBLIC_ACTOR_LANES=str(args.lanes),
                      PUBLIC_SCHEMA13_ROW_REFS=str(int(name in args.row_refs)),
                      DOTNET_ReadyToRun="0" if name in args.no_ready_to_run else "1")
    started = time.perf_counter()
    workers = []
    pipes = []
    try:
        for actor in range(args.actors):
            pipe, child = mp.Pipe()
            process = mp.Process(target=worker, args=(actor, child, args, folder / str(actor),
                                                       runtime, native, codec, helper, args.roles.get(name)))
            process.start()
            child.close()
            pipes.append(pipe)
            workers.append(process)
        if any(n != args.lanes for n in receive(pipes, "ready")):
            raise RuntimeError("Lane count mismatch")
        n = args.steps * args.lanes * args.actors
        for window in range(args.windows + 2):
            check_guard(args)
            # Window zero warms the JIT. Window one absorbs first-use costs.
            seed = args.ordinal + (args.windows + 1 if not window else max(window - 2, 0))
            for pipe in pipes:
                pipe.send((number, window, seed))
            receive(pipes, "armed")
            for pipe in pipes:
                pipe.send(True)
            results = receive(pipes, "done")
            elapsed = max(r["end"] for r in results) - min(r["start"] for r in results)
            hashes = [h for r in results for h in r["hashes"]]
            diff = differences(reference.setdefault(seed, hashes), hashes)
            row = dict(trial=number, name=name, window=window, measured=window >= 2, ordinal=seed,
                       lanes_per_actor=args.lanes, actor_count=args.actors,
                       since_spawn=max(r["end"] for r in results) - started,
                       decisions=n, wall=elapsed, decisions_per_second=n / elapsed, differences=diff,
                       cycles=[sum(r["cycles"][k] for r in results) for k in (0, 1)], actors=results)
            with (args.output / "rollouts.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(number, name, window, round(n / elapsed), diff, flush=True)
    finally:
        for pipe in pipes:
            try:
                pipe.send(None)
            except OSError:
                pass
            pipe.close()
        for process in workers:
            process.join(20)
        if any(p.exitcode != 0 for p in workers) and sys.exc_info()[0] is None:
            raise RuntimeError("An actor did not exit cleanly")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", nargs=4, action="append", required=True,
                        metavar=("NAME", "RUNTIME", "ACTOR_DLL", "ENCODER"))
    parser.add_argument("--order", nargs="+", required=True)
    parser.add_argument("--variant-lanes", nargs=2, action="append", default=[], metavar=("NAME", "LANES"),
                        help="Regroup the same global lanes for a variant (e.g. 8 × 3 versus 6 × 4).")
    parser.add_argument("--roles", nargs=2, action="append", default=[], metavar=("NAME", "DIRECTORY"),
                        help="Pin a variant to an optional role extension directory or 'python'.")
    parser.add_argument("--source", nargs=2, action="append", default=[], metavar=("NAME", "DIRECTORY"),
                        help="Import each variant's complete frozen actor source from this directory.")
    parser.add_argument("--no-ready-to-run", action="append", default=[], metavar="NAME",
                        help="Disable precompiled framework code in the named variant's child processes.")
    parser.add_argument("--row-refs", action="append", default=[], metavar="NAME",
                        help="Require public row references on every lane of this variant.")
    parser.add_argument("--commit-smith", action="store_true", help="Use the main rest-site rule from v19926.")
    parser.add_argument("--actors", type=int, default=1)
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--ordinal", type=int, default=24491)
    parser.add_argument("--steps", type=int, default=352)
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--available-gib", type=float, default=5.)
    parser.add_argument("--paused-run", type=Path, help="Require a clean stop before each block. This tool never stops training.")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 14):
        parser.error("Use Windows CPython 3.14")
    if args.lanes not in (2, 3, 4) or min(args.actors, args.steps, args.windows) < 1 or args.actors * args.lanes > 24:
        parser.error("Use 2–4 lanes per actor and at most 24 lanes total")
    variants = {n: (Path(r).resolve(strict=True), Path(d).resolve(strict=True), c) for n, r, d, c in args.variant}
    if (len(variants) != len(args.variant) or set(args.order) != set(variants)
            or any(c not in ("v2", "v3", "v4") for _, _, c in variants.values())):
        parser.error("Use distinct names and v2, v3 or v4 encoders. Include each variant in the order.")
    if any(n not in variants for n, _ in args.roles) or len(dict(args.roles)) != len(args.roles):
        parser.error("Specify roles at most once per variant")
    if any(n not in variants for n, _ in args.source) or len(dict(args.source)) != len(args.source):
        parser.error("Specify a source at most once per variant")
    if set(args.row_refs) - variants.keys():
        parser.error("Unknown variant for --row-refs")
    if set(args.no_ready_to_run) - variants.keys():
        parser.error("Unknown variant for --no-ready-to-run")
    try:
        args.layouts = variant_layout(variants, args.variant_lanes, args.actors, args.lanes)
    except ValueError as exc:
        parser.error(str(exc))
    args.sources = {name: Path(root).resolve(strict=True) for name, root in args.source}
    args.roles = {n: (r if r == "python" else Path(r).resolve(strict=True)) for n, r in args.roles}
    for key in list(os.environ):
        if key.startswith(("PUBLIC_", "SILENT_", "STS2_", "PIMC_")):
            del os.environ[key]
    os.environ.update(PUBLIC_MODEL_SCHEMA="13", PUBLIC_MODEL_WIDTH="256", PUBLIC_MODEL_HEADS="8",
                      PUBLIC_MODEL_LAYERS="4", PUBLIC_GAMMA="1.0", PUBLIC_ACT_LIST="seeded",
                      PUBLIC_COMMIT_SMITH=str(int(args.commit_smith)),
                      PUBLIC_SCHEMA13_INFERENCE="native", PUBLIC_SCHEMA13_FASTWIRE="1",
                      PUBLIC_PREFIGHT_HEAD="1", PUBLIC_ACTOR_LANES=str(args.lanes),
                      PUBLIC_HORIZON=str(args.steps), PUBLIC_MINIBATCH=str(args.steps),
                      DOTNET_TieredCompilation="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", PUBLIC_PATCH_RUNTIME=str(variants[args.order[0]][0]))
    from pimc_eval import build_clone_host, lower_priority
    from settings import runtime_host

    if not args.paused_run:
        lower_priority()
    check_guard(args)
    args.output = args.output.resolve()
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    paths = {args.checkpoint}
    for runtime, native, _ in variants.values():
        paths.update((native, runtime_host(runtime)))
    for source in set(args.sources.values()):
        paths.update(path for path in source.iterdir() if path.suffix in (".py", ".pyx", ".pyd", ".dll")
                     and not path.name.startswith("test_"))
    hashes = {}
    for path in sorted(map(Path, paths)):
        with path.open("rb") as file:
            hashes[str(path)] = hashlib.file_digest(file, "sha256").hexdigest()
    (args.output / "config.json").write_text(json.dumps(dict(vars(args), sha256=hashes), default=str, indent=2))
    reference = {}
    with tempfile.TemporaryDirectory(dir=args.output, ignore_cleanup_errors=True) as scratch:
        helpers = {}
        for runtime, _, _ in variants.values():
            if runtime not in helpers:
                folder = Path(scratch) / f"helper-{len(helpers)}"
                folder.mkdir()
                helpers[runtime] = build_clone_host(folder, runtime_host(runtime), runtime=runtime)
        for i, name in enumerate(args.order):
            check_guard(args)
            variant = variants[name]
            trial(args, i, name, variant, helpers[variant[0]], Path(scratch) / f"trial-{i}", reference)


if __name__ == "__main__":
    main()
