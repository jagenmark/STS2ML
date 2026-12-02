"""Bounded, paired continuations. Resume is supported at published generation boundaries."""

import hashlib
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

from settings import PATCH_RUNTIME, REPO
from ppo_actor import Actor, Episode, EVAL_SEEDS
from history import PublicHistory
from numeric import SCHEMA
from pipeline_state import EpisodeSteps
from rollout import native, manifest, host, root, certified_host
import numpy as np

TRAIN_SEED = int(seed) if (seed := os.getenv("PUBLIC_TRAIN_SEED")) is not None else None
DIAGNOSTICS_INTERVAL = 16


def full_diagnostics(version, resume, target, checkpoint_every, stopping):
    completed = version + 1
    return (
        SCHEMA != 10 or version == resume or stopping or completed == target
        or completed % checkpoint_every == 0 or completed % DIAGNOSTICS_INTERVAL == 0
    )


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_runtime(root):
    from schema10_features import PATCH_VOCAB

    record = root / "runtime.json"
    runtime = json.loads(record.read_text(encoding="utf-8-sig"))
    if runtime["patch"] != "v0.114.0" or sha(root / "lib/sts2.dll") != PATCH_VOCAB["game_sha256"]:
        raise ValueError("The runtime game assembly does not match the model catalog")
    if not (root / "client/artifacts/upstreams/sts2-cli/lib").samefile(root / "lib"):
        raise ValueError("Runtime assets point to a different game library")
    for file, digest in runtime["files"].items():
        if sha(root / file) != digest:
            raise ValueError(f"Runtime file changed: {file}")
    return {
        "host": sha(root / host.relative_to(PATCH_RUNTIME)),
        "runtime_sha256": sha(record),
    }


def restore(game, fork):
    game._pending = None
    game._state = game._game.restore(native.ReplayFork(**fork))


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
        game.features()
        if game.phase == "card_select":
            indices = command["args"].get("indices", "")
            action = native.selected_cards(game._state, [int(i) for i in indices.split(",") if i])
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

    def reset(self, j, split, index):
        lane = self.i * 2 + j
        practice = split == "TRAIN" and self.panel and lane % 4 == 0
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
        if practice:
            item = self.panel[(index // 24 * 6 + lane // 4) % len(self.panel)]
            replay_public(self.games[j], item["fork"])
            ep.source = item["fork"]["specification"]["seed"]
        else:
            self.games[j].reset(seed)
            ep.source = seed
        ep.observe(self.games[j])
        ep.start_floor = ep.floors[0]
        self.episodes[j] = ep

    def finish(self, j, status):
        ep = self.episodes[j]
        r = super().finish(j, status)
        r.update(source=ep.source, start_floor=ep.start_floor)
        return r

    def snapshot(self):
        lanes = []
        for j, ep in enumerate(self.episodes):
            if ep is None:
                lanes.append(None)
                continue
            f = self.games[j]._game.fork()
            lanes.append(
                dict(
                    fork=vars(f),
                    history=self.games[j].observed_history.export(),
                    macro=self.games[j].macro.snapshot(),
                    selected=self.games[j].selected,
                    cursor=self.games[j].cursor,
                    previous=self.games[j].previous_choice,
                    ep={**vars(ep), "bosses": list(ep.bosses), "rng": ep.rng.bit_generator.state},
                )
            )
        return dict(lanes=lanes, ordinal=self.ordinal)

    def recover(self, data):
        self.ordinal = data["ordinal"]
        for j, lane in enumerate(data["lanes"]):
            if lane:
                restore(self.games[j], lane["fork"])
                self.games[j].observed_history = PublicHistory(lane["history"])
                from macro import MacroMemory

                self.games[j].macro = MacroMemory(self.games[j]._state)
                self.games[j].macro.restore(lane["macro"])
                self.games[j].selected = lane["selected"]
                self.games[j].cursor = lane["cursor"]
                self.games[j].previous_choice = lane["previous"]
                d = lane["ep"].copy()
                rng = np.random.default_rng()
                rng.bit_generator.state = d.pop("rng")
                ep = Episode(d["seed"], rng)
                ep.__dict__.update(d)
                ep.bosses = set(map(tuple, ep.bosses))
                self.episodes[j] = ep

    def recycle(self):
        state = self.snapshot()
        for j in range(len(self.games)):
            self.replace(j)
        self.recover(state)
        return [game._game.process.pid for game in self.games]


def worker(i, folder, pipe, panel, resumed):
    try:
        with tempfile.TemporaryDirectory() as tmp:
            actor = TimedActor(i, tmp, folder)
            try:
                actor.panel = panel
                if resumed:
                    actor.recover(resumed)
                while msg := pipe.recv():
                    mode, v, h = msg
                    if mode == "snapshot":
                        result = actor.snapshot()
                    elif mode == "recycle":
                        result = actor.recycle()
                    else:
                        path = folder / f"v{v:03d}.npz"
                        assert sha(path) == h
                        with np.load(path) as f:
                            w = dict(f)
                        result = actor.collect(v, w) if mode == "train" else actor.evaluate(w)
                    pipe.send((True, result))
            finally:
                actor.close()
    except BaseException:
        pipe.send((False, traceback.format_exc()))


def learner(folder, resume, warm_start_ema=None):
    import torch
    from ppo_learner import save, update
    from service import Net, load

    torch.manual_seed(1129 if TRAIN_SEED is None else TRAIN_SEED)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.version.hip and "9070 XT" in torch.cuda.get_device_name(0)
    net = Net().cuda()
    checkpoint = None
    if resume:
        with np.load(folder / f"v{resume:03d}.npz") as f:
            checkpoint = dict(f)
        load(net, checkpoint)
    if SCHEMA == 10:
        from schema10_torch import EMA

        if warm_start_ema:
            from schema10_model import ema_warm_start

            with np.load(warm_start_ema, allow_pickle=False) as archive:
                load(net, ema_warm_start(archive, net.width, net.heads, net.layers,
                                        seed=1129 if TRAIN_SEED is None else TRAIN_SEED))
        ema = EMA(net, checkpoint)
        if ema.steps != resume * 24:
            raise ValueError("EMA step count does not match the checkpoint generation")
    else:
        ema = None
    opt = torch.optim.Adam(net.parameters(), lr=1e-4, eps=1e-5)
    rng = np.random.default_rng(
        (18041 if os.getenv("SILENT_REPLICA") else 8041)
        if TRAIN_SEED is None else np.random.SeedSequence([TRAIN_SEED, 8041])
    )
    gen = resume
    seen = EpisodeSteps()
    if resume:
        s = torch.load(folder / f"opt-{gen}.pt", weights_only=False)
        opt.load_state_dict(s["adam"])
        seen = EpisodeSteps.restore(s)
        rng.bit_generator.state = s["numpy"]
        torch.set_rng_state(s["cpu"])
        torch.cuda.set_rng_state(s["gpu"])
        assert s["generation"] == gen and s["decisions"] == gen * 3072
        del s, checkpoint
    start_sha = sha(folder / f"v{gen:03d}.npz") if resume else save(net, folder, 0, ema=ema)
    print(json.dumps(dict(sha=start_sha, adam_states=len(opt.state),
                          ema_steps=ema.steps if ema else None)), flush=True)
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(4)
    prefetched = {}
    for line in sys.stdin:
        cmd = line.strip()
        if cmd == "done":
            pool.shutdown()
            break
        if cmd.startswith("prefetch "):
            version, index = map(int, cmd.split()[1:])
            assert version == gen

            def read_one(path):
                with np.load(path) as f:
                    return {
                        k: f[k]
                        for k in (
                            "action",
                            "logp",
                            "value",
                            "reward",
                            "next_v",
                            "done",
                            "cut",
                            "lane",
                            "seed",
                            "episode_step",
                            "parts",
                            "offsets",
                            "x",
                            "a",
                            "xo",
                            "ao",
                            "schema",
                            "p",
                            "version",
                            *(("combat", "macro_v", "next_combat", "next_macro_v") if SCHEMA == 10 else ()),
                        )
                    }

            assert index not in prefetched
            prefetched[index] = pool.submit(read_one, folder / f"g{gen:03d}-actor{index:02d}.npz")
            result = {}
        elif cmd == "save":
            destination = folder / f"opt-{gen}.pt"
            torch.save(
                dict(
                    adam=opt.state_dict(),
                    numpy=rng.bit_generator.state,
                    cpu=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state(),
                    generation=gen,
                    decisions=gen * 3072,
                    episode_steps=seen.last,
                ),
                destination.with_suffix(".tmp"),
            )
            destination.with_suffix(".tmp").replace(destination)
            result = dict(generation=gen)
        else:
            version, *options = cmd.split()
            assert int(version) == gen and options in ([], ["sparse"])
            diagnostics = not options
            if SCHEMA == 10:
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            if os.environ.get("PUBLIC_PROFILE") and gen == int(os.environ["PUBLIC_PROFILE"]):
                import cProfile
                profiler = cProfile.Profile()
                result = profiler.runcall(
                    update, prefetched, gen, net, opt, seen, rng, ema=ema, diagnostics=diagnostics,
                )
                profiler.dump_stats(str(folder / f"learner-{gen}.prof"))
            else:
                result = update(prefetched, gen, net, opt, seen, rng, ema=ema, diagnostics=diagnostics)
            gen += 1
            checkpoint_started = time.perf_counter()
            result["sha"] = save(net, folder, gen, ema=ema)
            if SCHEMA == 10:
                result.update(
                    update_seconds=checkpoint_started - started,
                    weights_checkpoint_seconds=time.perf_counter() - checkpoint_started,
                    vram_peak_allocated=torch.cuda.max_memory_allocated(),
                    vram_peak_reserved=torch.cuda.max_memory_reserved(),
                )
        print(json.dumps(result, allow_nan=False), flush=True)


def run(
    folder, panel_file=None, resume=0, checkpoint_every=128, *,
    warm_start_ema=None, recycle_every=0, boundary_stop=None, wall_started=None, log_suffix="",
    previous_runtime=None,
):
    import multiprocessing as mp
    import subprocess
    from contextlib import ExitStack

    if warm_start_ema and (resume or SCHEMA != 10):
        raise ValueError("An EMA warm start requires a new schema 10 run")
    if previous_runtime and not (resume and PATCH_RUNTIME):
        raise ValueError("Changing runtimes requires a v0.114.0 checkpoint")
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
    folder.mkdir(exist_ok=bool(resume), parents=True)
    target = int(os.getenv("PUBLIC_GENERATIONS", "32"))
    if target <= resume:
        raise ValueError("Generation target must exceed resume boundary")
    expected_protocol = dict(
        schema=SCHEMA,
        host=sha(host),
        topology=[12, 2],
        horizon=128,
        panel_sha=sha(panel_file) if panel_file else None,
    )
    if TRAIN_SEED is not None:
        expected_protocol["train_seed"] = TRAIN_SEED
    if PATCH_RUNTIME:
        expected_protocol.update(runtime_identity)
    if SCHEMA == 10:
        from schema10_features import ID_VERSION
        from schema10_model import configuration

        width, heads = configuration()
        expected_protocol.update(width=width, heads=heads, id_version=ID_VERSION)
    if not resume:
        write(folder / "protocol.json", expected_protocol)
        if warm_start_ema:
            write(folder / "warm-start.json", dict(source_sha256=sha(warm_start_ema)))
    protocol = json.loads((folder / "protocol.json").read_text())
    migrate = protocol != expected_protocol
    if migrate and not (
        previous_runtime
        and protocol == {**expected_protocol, **verify_runtime(previous_runtime)}
    ):
        raise ValueError("Incompatible checkpoint protocol")
    saved = json.loads((folder / f"boundary-{resume}.json").read_text()) if resume else None
    with ExitStack() as stack:
        log = stack.enter_context((folder / "learner.stderr").open("a"))
        proc = subprocess.Popen(
            [
                str(REPO / ".venv/rocm/Scripts/python.exe"),
                __file__,
                "learner",
                str(folder),
                str(resume),
                *([str(warm_start_ema.resolve())] if warm_start_ema else []),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
        )
        stack.callback(lambda: proc.kill() if proc.poll() is None else None)

        def gpu(cmd=None):
            if cmd is not None:
                proc.stdin.write(str(cmd) + "\n")
                proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError((folder / "learner.stderr").read_text()[-3000:])
            return json.loads(line)

        initialization = gpu()
        h = initialization["sha"]
        if not resume and warm_start_ema:
            if initialization["adam_states"] != 0 or initialization["ema_steps"] != 0:
                raise RuntimeError("EMA warm start inherited optimizer state")
            write(folder / "initialization.json", initialization)
        pipes = []
        for i in range(12):
            parent, child = mp.Pipe()
            w = mp.Process(
                target=worker, args=(i, folder, child, panel, saved["actors"][i] if saved else None)
            )
            w.start()
            child.close()
            pipes.append(parent)
            stack.callback(parent.close)
            stack.callback(lambda w=w: w.terminate() if w.is_alive() else None)

        def request(mode, v, h):
            for p in pipes:
                p.send((mode, v, h))
            if mode == "train":
                from multiprocessing.connection import wait

                active = {p: i for i, p in enumerate(pipes)}
                receipts = [None] * len(pipes)
                while active:
                    ready = wait(active, 240)
                    if not ready:
                        raise TimeoutError(mode)
                    for p in ready:
                        i = active.pop(p)
                        ok, r = p.recv()
                        if not ok:
                            raise RuntimeError(r)
                        gpu(f"prefetch {v} {i}")
                        receipts[i] = r
                return receipts
            recs = []
            for p in pipes:
                if not p.poll(240):
                    raise TimeoutError(mode)
                ok, r = p.recv()
                if not ok:
                    raise RuntimeError(r)
                recs.append(r)
            return recs

        marks = saved["marks"] if saved else [0]
        initial = saved["seconds"] if saved else 0
        if migrate:
            # Recover checks every lane's public observation digest before rebinding the copy.
            request("snapshot", resume, h)
            write(folder / "protocol.json", expected_protocol)
        start = time.monotonic() - initial if wall_started is None else wall_started
        v = resume
        # Log separate segments on recovery, retaining abandoned evidence.
        with (
            (folder / f"metrics-{resume}{log_suffix}.jsonl").open("x") as metrics,
            (folder / f"episodes-{resume}{log_suffix}.jsonl").open("x") as episodes,
        ):
            while v < target:
                dispatch = time.perf_counter()
                groups = request("train", v, h)
                barrier = time.perf_counter()
                for group in groups:
                    for ep in group:
                        episodes.write(json.dumps(dict(version=v, **ep)) + "\n")
                stopping = boundary_stop is not None and boundary_stop()
                diagnostics = full_diagnostics(v, resume, target, checkpoint_every, stopping)
                learner_start = time.perf_counter()
                r = gpu(v if diagnostics else f"{v} sparse")
                r.update(
                    dispatch=dispatch,
                    barrier=barrier,
                    learner_start=learner_start,
                    learner_end=time.perf_counter(),
                )
                h = r["sha"]
                for i in range(12):
                    (folder / f"g{v:03d}-actor{i:02d}.npz").unlink()
                if v not in marks:
                    (folder / f"v{v:03d}.npz").unlink()
                v += 1
                if recycle_every and v < target and v % recycle_every == 0:
                    recycle_start = time.perf_counter()
                    pids = request("recycle", v, h)
                    write(folder / f"recycle-{v}.json", dict(pids=pids, seconds=time.perf_counter()-recycle_start))
                sec = time.monotonic() - start
                metrics.write(json.dumps(dict(seconds=sec, **r)) + "\n")
                metrics.flush()
                episodes.flush()
                # A stop requested during a sparse update takes the next fully
                # inspected boundary. Scheduled and final saves are always full.
                stopping = stopping or (
                    diagnostics and boundary_stop is not None and boundary_stop()
                )
                if stopping or v == target or v % checkpoint_every == 0:
                    checkpoint_start = time.perf_counter()
                    gpu("save")
                    actors = request("snapshot", v, h)
                    marks.append(v)
                    write(
                        folder / f"boundary-{v}.json",
                        dict(version=v, seconds=sec, marks=marks, actors=actors),
                    )
                    write(folder / f"checkpoint-time-{v}.json", dict(seconds=time.perf_counter()-checkpoint_start))
                    print(v, sec, flush=True)
                    if stopping or boundary_stop is not None and boundary_stop():
                        target = v
                        break
        elapsed = time.monotonic() - start
        proc.stdin.write("done\n")
        proc.stdin.flush()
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
    if sys.argv[1] == "learner":
        learner(Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]) if len(sys.argv) > 4 else None)
    else:
        run(
            Path(sys.argv[1]).resolve(),
            Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None,
            int(sys.argv[3]) if len(sys.argv) > 3 else 0,
        )

