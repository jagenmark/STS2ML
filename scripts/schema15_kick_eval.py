"""KICK-01 paired monitoring, with CROSS-01 telemetry and a separate v51 safety panel."""

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("version", type=int)
    parser.add_argument("--no-entropy", action="store_true")
    args = parser.parse_args()
    if args.no_entropy and args.version != 256:
        parser.error("KICK-02 only evaluates v256")


# ruff: noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, closing
from multiprocessing.util import Finalize
from pathlib import Path
import tempfile
from time import perf_counter

import schema15_crossover as cross
import schema15_crossover_report as report
from schema15_eval_milestone import extract_actor_blob, paired_stats, run_game, guard, torch
from schema14_env import _codec
from schema15 import bundle
from schema15.accelerated import FastRows, kernels
from schema15.calc import Facts
from schema15.fast_search import Native
from schema15.fading import ARM
from schema15.native_actor import NativeActor
from schema15.overlap_collect import Lane, host
from schema15.overlap_runner import digest, write_json

MAIN = cross.LIVE


class StudentGame:
    def __init__(self, stack):
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=ARM)))
        binary = bundle.verify(bundle.ROOT / bundle.NAME)
        self.env = stack.enter_context(closing(Lane(host(work, binary))))
        self.facts = Facts(search=Native(solve=kernels().solve))

    def start(self, seed, index, evaluate):
        self.cache = FastRows(_codec().json.encode)
        return self.env.reset(seed)

    def step(self, action):
        return self.env.step(action)


def init(blobs, arm):
    global actors, session, stack, ARM
    ARM = arm
    torch.set_num_threads(1)
    guard()
    actors = {k: NativeActor(blob) for k, blob in blobs.items()}
    stack = ExitStack()
    Finalize(None, stack.close, exitpriority=10)
    session = StudentGame(stack)


def play(job, *, selector_factory=None):
    global session
    seed, i, name = job
    for attempt in range(3):
        guard()
        if (ARM / "STOP").exists():
            raise InterruptedError("KICK-01 paused")
        trace = cross.Trace(session)
        actor = cross.Router(
            actors[name], actors[name], session=session if type(session) is StudentGame else None
        )
        try:
            if selector_factory is None:
                row = run_game(trace, actor, seed, i)
            else:
                selector = selector_factory(session.env)
                row = run_game(trace, actor, seed, i, selector=selector)
                row["grouping"] = selector.stats
        except TimeoutError:
            stack.close()
            session = StudentGame(stack)
            continue
        if sum(actor.counts.values()) != row["steps"]:
            raise ValueError("Incomplete evaluation")
        return dict(
            row,
            seed=seed,
            fights=trace.fights,
            last=trace.last,
            choices=trace.choices,
            routed=actor.counts,
            retries=attempt,
        )
    raise TimeoutError("Repeated host timeout")


def checkpoint(root, v):
    path = root / "train" / f"v{v}.pt"
    if digest(path) != report.read(path.with_suffix(".json"))["sha256"]:
        raise ValueError("Invalid evaluation checkpoint")
    return path


def baseline(version, block):
    ref = report.read(
        MAIN / f"eval_v{version}_192.json"
        if version != 51
        else cross.ROOT / "s15-exp-ctrl-T0.5/eval_192.json"
    )
    if block != ref["seeds"] or len(ref["v0_wins"]) != 192 or sum(ref["v0_wins"]) != 104:
        raise ValueError("Changing Block 1 baseline")
    for key in ("raw", "ema"):
        if version == 51:
            ref[key] = ref["v51_" + key]
        if [r["seed"] for r in ref[key]] != block:
            raise ValueError("Unpaired control")
    return ref


def collect(pool, tasks, games, version, arm, limit):
    """Persist completed games promptly, retaining the panel's original seed order."""
    remaining = iter(tasks)
    pending = {}
    completed = 0
    try:
        while True:
            while len(pending) < limit:
                task = next(remaining, None)
                if task is None:
                    break
                if (arm / "STOP").exists():
                    raise InterruptedError("KICK-01 paused")
                pending[pool.submit(play, task[2])] = task
            if (arm / "STOP").exists():
                raise InterruptedError("KICK-01 paused")
            if not pending:
                return
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            # Save successful results from the same wait even if a peer failed.
            for future in sorted(done, key=lambda f: f.cancelled() or f.exception() is not None):
                panel, file, (seed, i, name) = pending.pop(future)
                row = future.result()
                if row["seed"] != seed:
                    raise ValueError("Unpaired evaluation result")
                write_json(file, row)
                games[panel][name][i] = row
                completed += 1
                if completed % 64 == 1:
                    print(version, completed, len(tasks), flush=True)
    finally:
        for future in pending:
            future.cancel()


def evaluate(version, arm=ARM):
    torch.set_num_threads(1)
    guard()
    start = perf_counter()
    if version not in (51, 128, 256, 512):
        raise ValueError("Unknown evaluation")
    ck = checkpoint(arm, version)
    panels = report.read(cross.PHASE / "seeds.json")["panels"]
    block, safety = panels["block1"], panels["safety"]
    if (
        len(set(block + safety)) != 384
        or any(len(x) != 192 for x in (block, safety))
        or set(block + safety).intersection(panels["final"])
    ):
        raise ValueError("Seed partition drift")
    ref = baseline(version, block)
    blobs = {k: extract_actor_blob(ck, k) for k in ("raw", "ema")}
    plans = {"block1": (block, ["raw", "ema"])}
    if version == 51:
        blobs["initial"] = extract_actor_blob(checkpoint(ARM, 0), "raw")
        for key in ("raw", "ema"):
            name = "main_" + key
            blobs[name] = extract_actor_blob(checkpoint(MAIN, 51), key)
            plans["block1"][1].append(name)
        plans["safety"] = (safety, ["initial", "raw"])
    out = arm / f"paired-v{version}"
    out.mkdir(exist_ok=True)
    games = {}
    tasks = []
    for panel, (seeds, names) in plans.items():
        games[panel] = {k: [None] * 192 for k in names}
        for i, seed in enumerate(seeds):
            for name in names:
                file = out / f"{panel}-{name}-{i:03}.json"
                if file.exists():
                    row = report.read(file)
                    if row["seed"] != seed:
                        raise ValueError("Cached seed mismatch")
                    games[panel][name][i] = row
                else:
                    tasks.append((panel, file, (seed, i, name)))
    if tasks:
        workers = min(6, len(tasks))
        with ProcessPoolExecutor(workers, initializer=init, initargs=(blobs, arm)) as pool:
            collect(pool, tasks, games, version, arm, limit=2 * workers)

    def wins(rows):
        return [r["won"] for r in rows]

    rows = games["block1"]
    summary = {k: report.describe(k, v, {}) for k, v in rows.items()}
    comparisons = {}
    for key in ("raw", "ema"):
        current = wins(rows[key])
        comparisons[key + "_vs_v0"] = paired_stats(current, ref["v0_wins"])
        comparisons[key + "_vs_main"] = paired_stats(
            current, wins(rows["main_" + key] if version == 51 else ref[key])
        )
        if version == 51:
            comparisons[key + "_vs_ctrl"] = paired_stats(current, wins(ref[key]))
    if version == 51:
        pair = games["safety"]
        comparisons["safety"] = paired_stats(wins(pair["raw"]), wins(pair["initial"]))
    write_json(
        arm / f"eval-v{version}.json",
        dict(
            version=version,
            checkpoint=digest(ck),
            seconds=perf_counter() - start,
            summary=summary,
            paired=comparisons,
        ),
    )


if __name__ == "__main__":
    if args.no_entropy:
        from schema15.no_entropy import ARM
    evaluate(args.version, ARM)
