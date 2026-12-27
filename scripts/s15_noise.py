"""Private CPU diagnostic on a verified scratch snapshot. Never publish model state."""

from pathlib import Path
import json
import multiprocessing as mp
import pickle
import shutil
import sys
import time
import zlib

import psutil

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/silent_online/public_ppo")
)
from schema15 import overlap_runner as r

ROOT = r.bundle.ROOT / "s15-noise-v4381"
V = 4381
SHAPE = r.SHAPES[1]
RECEIPT = "65d23d6cd9be7b2778014628269691fb0054dfff9b4461330c6c988e87748e2f"


def restore(device="cpu"):
    import torch
    from schema15.packed_learner import ScratchLearner
    from schema15.packed_model import PackedSchema15Model

    torch.set_num_threads(2)
    r.configure_curriculum(6)
    r.verify_native_parity(SHAPE)
    if not (ROOT / "latest.json").exists():
        for name in ("v4381.json", "v4381.pt", "protocol.json", "protocol-practice.json"):
            dest = ROOT / name
            if not dest.exists():
                shutil.copyfile(r.LIVE / "train" / name, dest)
        (ROOT / "latest.json").write_text(json.dumps(dict(version=V, receipt=RECEIPT)))
    if r.digest(ROOT / "v4381.json") != RECEIPT:
        raise ValueError("Unexpected source")
    model = PackedSchema15Model(SHAPE, bf16=True).to(device)
    learner = ScratchLearner(model, practice_lanes=6)
    ema = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("aux_heads.")}
    bank, streams, proof = r.restore(ROOT, SHAPE, 512, learner, ema)
    if learner.version != V or len(streams) != 24:
        raise ValueError("Unexpected clock")
    return learner, bank, streams


def capture():
    learner, bank, streams = restore()
    actor = r.snapshot(learner.model, SHAPE, V)
    plans = bank.plan()
    ctx = mp.get_context("spawn")
    reports = {}
    with r.ExitStack() as stack:
        block = r.SharedMemory(create=True, size=len(actor))
        stack.callback(block.close)
        block.buf[:] = actor
        publication = block.name, len(actor), zlib.crc32(actor)
        for start in range(0, 8, 2):
            with DiagnosticMonitor(ctx.Event()) as mon:
                groups = r.Groups(ROOT, SHAPE, mon, bank, streams)
                try:
                    for i in range(start, start + 2):
                        parent, child = ctx.Pipe()
                        subset = {j: streams[j] for j in range(i, 24, 8)}
                        proc = ctx.Process(
                            target=r.worker, args=(child, mon.cancel, ROOT, i, SHAPE, subset, None)
                        )
                        proc.start()
                        child.close()
                        groups.procs[parent] = (i, proc)
                    for conn, msg in groups.receive():
                        if msg != "ready":
                            raise ValueError(msg)
                        i = groups.procs[conn][0]
                        conn.send((V, V, publication, plans.get(i, []), r.PER_LANE, 1024, 1.0))
                    results = {}
                    for conn, (lanes, desc, report, metrics, counts, keys) in groups.receive():
                        i = groups.procs[conn][0]
                        reports[i] = report
                        if set(lanes) != set(range(i, 24, 8)) or any(
                            len(lane["choice"]) != r.PER_LANE or lane["stream"]["last_version"] != V
                            for lane in lanes.values()
                        ):
                            raise ValueError("Missing or stale lane")
                        batch = r.Rollout(V, r.PER_LANE)
                        batch.accept(desc)
                        try:
                            blocks = {k: batch.pop(k) for k in desc}
                        finally:
                            batch.close()
                        results[i] = lanes, blocks, metrics, counts, keys
                        conn.send({key for bucket in keys for _, key in bucket})
                    for conn, samples in groups.receive():
                        i = groups.procs[conn][0]
                        save(f"group{i}", (*results.pop(i), samples))
                        print("collected", i, time.ctime(), r.free())
                finally:
                    groups.__exit__()
    bank.finish(reports, plans)
    save("complete", RECEIPT)


class DiagnosticMonitor(r.Monitor):
    def sample(self):
        super().sample()
        if not r.safe(self.minimum, (7, 10, 25)) or self.peak > 3 * r.GIB:
            raise RuntimeError(f"Reserve memory for main: {self.minimum}, {self.peak}")


class LimitedWriter:
    def __init__(self, stream, limit):
        self.stream, self.limit = stream, limit

    def write(self, data):
        if self.stream.tell() + memoryview(data).nbytes > self.limit:
            raise ValueError("Oversized private artifact")
        return self.stream.write(data)


def save(name, value):
    path = ROOT / name
    with path.open("xb") as f:
        limit = (32 if name.startswith("slice") else 96) * 2**20
        pickle.dump(value, LimitedWriter(f, limit), protocol=5)
    path.with_suffix(".sha256").write_text(r.digest(path))


def load(name):
    path = ROOT / name
    if r.digest(path) != path.with_suffix(".sha256").read_text():
        raise ValueError("Private artifact checksum mismatch")
    with path.open("rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    ROOT.mkdir(exist_ok=True)
    capture()
