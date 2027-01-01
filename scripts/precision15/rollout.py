"""PERF-19. Private full-size overlapped PPO timings. No publication or live journal."""

from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time

from common import LIVE, ROOT, SHAPE, TRAIN, digest, save
from rollout_actor import PIN, actor_worker, check_lib, compare
from schema15 import overlap_runner as run
from schema15.s15_main import exclusive

EARLY = dict(
    version=4100, receipt="a8c88ca545ce9abd6020f7518ac43172d35d147930d86764795dbf9edb6ddac2"
)
PLAN = (("early", "bf16"), ("early", "ffn"), ("late", "ffn"), ("late", "bf16"))
TOKEN = b"PERF-19-20261227-5d2a8d01"
STOP = LIVE / "STOP"
PAUSE = Path(os.environ["LOCALAPPDATA"]) / "STS2Evaluator/PAUSE"
LIMIT = 18 * 60
MICRO = 512
STEPS = 6


def clone(folder, pointer):
    version = pointer["version"]
    receipt = TRAIN / f"v{version}.json"
    if digest(receipt) != pointer["receipt"]:
        raise ValueError("Source receipt changed")
    info = json.loads(receipt.read_bytes())
    c = info["contract"]
    if (
        c["clock"]["version"] != version
        or c["native"] != run.verify_native_parity(SHAPE)
        or c["scratch"] != dict(shuffle_chunk=8, effective_rows=4096, practice_lanes=6)
        or c["clock"]["lr"] != c["clock"]["normuon_lr"]
        or c["clock"]["lr"] != 0.00015
    ):
        raise ValueError("Unexpected checkpoint contract")
    folder.mkdir()
    for path in (
        receipt,
        receipt.with_suffix(".pt"),
        TRAIN / "protocol.json",
        TRAIN / "protocol-practice.json",
    ):
        shutil.copyfile(path, folder / path.name)
    if (
        digest(folder / receipt.name) != pointer["receipt"]
        or digest(folder / f"v{version}.pt") != info["sha256"]
    ):
        raise ValueError("Unexpected snapshot")
    save(folder / "latest.json", pointer)
    return dict(**pointer, checkpoint=info["sha256"], contract=c)


def record(out, phase, **fields):
    item = dict(time=time.time(), phase=phase, **fields)
    with (out / "progress.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
    print(
        phase,
        fields.get("origin"),
        fields.get("arm"),
        fields.get("step"),
        fields.get("elapsed"),
        fields.get("collect_s"),
        flush=True,
    )


def check_window(out):
    if (out / "ABORT").exists() or STOP.read_bytes() != TOKEN or PAUSE.read_bytes() != TOKEN:
        raise InterruptedError("No matching PERF-19 stop")
    if not 0 <= time.time() - STOP.stat().st_mtime < LIMIT:
        raise TimeoutError("Returning the compute window")
    if not run.psutil.pid_exists(int((out / "watch.pid").read_text())):
        raise RuntimeError("Independent watcher missing")


class Monitor(run.Monitor):
    def __init__(self, out):
        self.out = out
        super().__init__(mp.get_context("spawn").Event())

    def sample(self):
        check_window(self.out)
        super().sample()


def collect_stats(batch):
    practice = sum(x["practice"] for x in batch.lanes.values())
    replay = sum(x["replay"] for x in batch.lanes.values())
    if not 0 <= practice + replay <= 6 * run.PER_LANE or replay != batch.metrics["gap_seed_rows"]:
        raise ValueError("Invalid collection counts")
    return dict(
        fresh=run.ROWS - practice - replay,
        practice=practice,
        seed_replay=replay,
        counts=batch.counts,
        episodes=sum(len(x["episodes"]) for x in batch.lanes.values()),
    )


def validate(row, origin, step):
    if (
        row["nonfinite"]
        or not math.isfinite(row["loss"])
        or row["lr"] != 0.00015
        or row["normuon_lr"] != 0.00015
        or row["version"] != origin + step
        or row["steps"] != 48
        or row["epochs"] != 2
        or row["rows"] != 98304
        or row["lag"] != int(step > 1)
        or row["fresh"] + row["practice"] + row["seed_replay"] != run.ROWS
    ):
        raise RuntimeError("Unexpected update or nonfinite loss")


def block(out, label, arm, n):
    import torch
    from schema14_main import release_update_cache
    from schema15.packed_learner import ScratchLearner
    from schema15.packed_model import PackedSchema15Model

    root = out / label
    folder = root / arm
    folder.mkdir()
    torch.manual_seed(515)
    with Monitor(out) as monitor:
        model = PackedSchema15Model(SHAPE, bf16=True).to("cuda")
        learner = ScratchLearner(model, effective_rows=4096, practice_lanes=6)
        learner.fading = None
        ema = {
            k: t.clone() for k, t in model.state_dict().items() if not k.startswith("aux_heads.")
        }
        bank, streams, proof = run.restore(root, SHAPE, MICRO, learner, ema)
        origin = learner.version
        context = dict(origin=origin, arm=arm)
        if origin // 64 != (origin + n) // 64:
            raise ValueError("Cannot time through a publication boundary")
        record(out, "restored", **context, proof=proof, streams=len(streams), steps=n)
        with (
            run.Groups(folder, SHAPE, monitor, bank, streams) as groups,
            ThreadPoolExecutor(1) as pool,
        ):
            actor = run.snapshot(model, SHAPE, origin)
            batch = groups.collect(origin, actor, run.PER_LANE, 2 * MICRO)
            try:
                record(
                    out,
                    "initial",
                    **context,
                    step=0,
                    collect_s=batch.seconds,
                    sample=compare(batch, actor, arm),
                    collection=collect_stats(batch),
                )
                for step in range(1, n + 1):
                    monitor.check()
                    start = time.perf_counter()
                    version = learner.version
                    actor = run.snapshot(model, SHAPE, version)
                    pending = pool.submit(groups.collect, version, actor, run.PER_LANE, 2 * MICRO)
                    try:
                        row = run.update(batch, learner, ema, SHAPE, MICRO, monitor)
                        end = time.perf_counter()
                        if (
                            step == 1
                            and torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
                            >= 1.5 * run.GIB
                        ):
                            row["trim"] = release_update_cache(torch, desktop=False)
                        batch.close()
                        batch = pending.result()
                        elapsed = time.perf_counter() - start
                    except BaseException:
                        monitor.cancel.set()
                        raise
                    monitor.check()
                    validate(row, origin, step)
                    # end and elapsed follow the production timer. No shadow
                    # scoring, file I/O or result formatting is on that path.
                    record(
                        out,
                        "overlap",
                        **context,
                        step=step,
                        warm=step > 1,
                        elapsed=elapsed,
                        collect_s=batch.seconds,
                        learner_last=end >= batch.finished,
                        sample=compare(batch, actor, arm),
                        collection=collect_stats(batch),
                        update=row,
                        memory=monitor.metrics(),
                    )
                record(out, "completed", **context, clock=run.clocks(learner, MICRO))
            finally:
                batch.close()


def run_all(out, *, late_only=False):
    check_window(out)
    state = json.loads((LIVE / "supervisor_state.json").read_bytes())
    if state["status"] != "stopped_by_user" or state["config"]["mode"] != "scratch":
        raise RuntimeError("Live training not paused in scratch mode")
    if os.environ.get("S15_PROFILE_GROUPS") == "1":
        raise RuntimeError("Unexpected group profiler")
    pointer = json.loads((TRAIN / "latest.json").read_bytes())
    if pointer["version"] <= EARLY["version"] + STEPS:
        raise ValueError("Second origin too early")
    if late_only:
        original = out.with_name("perf19-20261227")
        previous = [
            json.loads(line) for line in (original / "progress.jsonl").read_bytes().splitlines()
        ]
        if (
            previous[-1]["phase"] != "restored"
            or previous[-1]["origin"] != pointer["version"]
            or previous[0]["late"]["receipt"] != pointer["receipt"]
            or [r["arm"] for r in previous if r["phase"] == "completed"] != ["bf16", "ffn"]
        ):
            raise RuntimeError("Not a restart of the unmeasured second pair")
    with exclusive():
        check_lib()
        preflight = run.restart_gate(timeout=75)
        record(out, "preflight", samples=preflight, dll=PIN, late=clone(out / "late", pointer))
        import torch
        from schema15.accelerated import kernels

        run.configure_curriculum(6)
        kernels()
        torch.set_num_threads(1)
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("Require ROCm")
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        run.worker = actor_worker
        record(
            out,
            "device",
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            gap=os.environ["STS2_S14_GAP"],
        )
        steps = STEPS
        for label, arm in PLAN[2:] if late_only else PLAN:
            check_window(out)
            if (label, arm) == ("late", "ffn"):
                left = LIMIT - (time.time() - STOP.stat().st_mtime)
                steps = min(STEPS, int((left / 2 - 60) / 33), 63 - pointer["version"] % 64)
                if steps < 3:
                    record(out, "reserve", seconds_left=left)
                    break
            block(out, label, arm, steps)
            gc.collect()
            torch.cuda.empty_cache()
        if json.loads((TRAIN / "latest.json").read_bytes()) != pointer:
            raise RuntimeError("Live checkpoint pointer changed")
        record(out, "done", free=run.free())


if __name__ == "__main__":
    output = Path(sys.argv[1]).resolve(strict=True)
    if output.parent != ROOT / "artifacts" or not output.name.startswith("perf19-"):
        raise ValueError("Use a new private PERF-19 output folder")
    if sys.argv[2:] == ["--prepare"]:
        check_lib()
        save(output / "early.json", clone(output / "early", EARLY))
    elif sys.argv[2:] in ([], ["--late-only"]):
        run_all(output, late_only=bool(sys.argv[2:]))
    else:
        raise ValueError("Unknown argument")
