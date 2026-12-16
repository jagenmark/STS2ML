"""Matched GPU-load screen. One private learner, fresh weights for each arm, no model writes."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import copy
import gc
import hashlib
import json
import math
import time

from perf07_workers import arm, pipeline


def desktop_reference(path, version):
    """Reuse only matched controls after the device passed the strict frozen check."""
    events = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    controls = [r for r in events if r.get("arm") == "full"]
    parity = [r for r in events if r.get("event") == "parity"]
    versions = [r["behavior"] for r in events if r.get("event") == "device"]
    if (versions != [version] or len(parity) != 1 or len(controls) != 3
            or [(r["version"], r["index"], r["rows"]) for r in controls]
            != [(version, i, 24*n) for i, n in enumerate((128, 512, 1024))]):
        raise ValueError("Unmatched PERF-07 trial")
    check = parity[0]
    if (not check["passed"] or not check["same_rng"] or check["changed_actions"]
            or check["changed_argmax"] or check["menus"] != 768
            or any(check["exact_menus"][k] != check["menus"] for k in ("logit", "logp"))):
        raise ValueError("Unverified PERF-07 GPU actor")
    for arm in ("desktop", "full-gpu"):
        cuts = [r for r in events if r.get("arm") == arm]
        if (len(cuts) != 3 or any(r[k] != ref[k] for r, ref in zip(cuts, controls)
                                  for k in ("version", "index", "rows", "receipt"))):
            raise ValueError("Incomplete or mismatched worker receipts")
    return controls


class ConcurrentUpdate:
    """Train on one identical frozen batch while workers collect an independent timed cut."""

    def __init__(self, path, p, batch, guard):
        self.path, self.p, self.batch, self.guard = path, p, batch, guard

    def load(self):
        import torch
        import schema14_main as m
        from schema14_pipeline import Pipeline, Plan, Shape
        from schema14_heads import configure_heads
        self.guard()
        c = self.p.contract
        replica = Pipeline(c["lanes"], dll=self.p.dll, vocab=c["vocab"],
                           runtime_id=c["runtime"], seed=c["seed"], private_vocab=c["private_vocab"],
                           capture_private=True, plan=Plan(**c["plan"]), shape=Shape(**c["shape"]),
                           device="cuda", resume=self.path, remote=True)
        run = replica.run
        if (replica.manifest != m.COMBAT_MANIFEST or m.configure_stage(run) != (49152, 1e-4, 24)
                or run.behavior_version != self.batch.behavior_version):
            raise ValueError("Unexpected concurrent training contract")
        for block in run.learner.actor.trunk.blocks:
            block.bf16 = True
        configure_heads(run.learner, True)
        torch.cuda.synchronize()
        self.guard()
        return run

    def update(self, run):
        import torch
        start = time.perf_counter()
        # The device uploader clears references on its view. Arrays are read-only here.
        metrics = run.update(copy(self.batch), guard=self.guard)
        torch.cuda.synchronize()
        end = time.perf_counter()
        if (metrics["optimizer_steps"] != 24 or metrics["micro_rows"] != 512
                or metrics["target_rows"] != 1024 or metrics["policy_lag"] != 1):
            raise RuntimeError("Unexpected learner schedule")
        return dict(seconds=end-start, loss=metrics["loss"], peak_grad_norm=metrics["peak_grad_norm"],
                    optimizer_steps=metrics["optimizer_steps"], rows=metrics["rows"],
                    learner_cache_releases=metrics["learner_cache_releases"], free=self.guard())

    def __call__(self, workers, behavior, count):
        def collect():
            start = time.perf_counter()
            result = workers.collect(behavior, count, None)
            return result, time.perf_counter()-start

        run = self.load()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(collect)
            try:
                metrics = self.update(run)
                result, seconds = pending.result()
            except BaseException:
                workers.cancel.set()
                raise
        return result, seconds, metrics


def screen(args, guard, emit, fixtures, check_samples, time_device):
    import torch
    from schema14_gfx import DeviceActor
    from schema14_gfx_queue import Broker

    p, behavior = pipeline(args.checkpoint, torch)
    actor = behavior.actor
    counts = [128, 512, 1024]
    keep = []
    reference = arm(p, behavior, guard, "full", counts, retain=keep)
    joint = ConcurrentUpdate(args.checkpoint, p, keep.pop(), guard)
    emit(event="private_learner", version=behavior.version, **joint.update(joint.load()))
    for label in ("full-reference", "full-grouped", "full-overlap", "desktop"):
        gc.collect()
        arm(p, behavior, guard, label, counts, reference, joint=joint)
    guard()
    samples = fixtures(p, actor, guard)
    stream = torch.cuda.Stream()
    emit(event="device", name=torch.cuda.get_device_name(), behavior=behavior.version, free=guard())
    with closing(DeviceActor(args.folder, actor, stream)) as device:
        if not check_samples(samples, device, actor, guard):
            emit(event="retain_native", reason="frozen public scores differ")
            return
        time_device(samples, device, actor, guard)
        del samples
        # The staggered desktop startup can overrun a joint slot. Give the
        # separate desktop-only check its own short deadline, with saved controls.
        gc.collect()
        arm(p, behavior, guard, "full-gpu", counts, reference, broker=Broker(args.folder, device),
            joint=joint)


def report(joint_path, desktop_path):
    """Audit the two private logs without loading a model or starting any worker."""
    events, desktop = [
        [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
        for path in (joint_path, desktop_path)]
    version = next(r["behavior"] for r in events if r.get("event") == "device")
    controls = desktop_reference(joint_path, version)
    labels = ("full", "full-reference", "full-grouped", "full-overlap", "desktop", "full-gpu")
    cuts = {}
    for label in (*labels, "desktop-gpu"):
        separate = label == "desktop-gpu"
        count = 2 if separate else 3
        samples = [r for r in (desktop if separate else events) if r.get("arm") == label]
        if len(samples) != count:
            raise ValueError(f"Incomplete {label} screen")
        for i, (row, control) in enumerate(zip(samples, controls[:count], strict=True)):
            if (any(row[k] != control[k] for k in ("version", "index", "rows", "receipt", "bytes"))
                    or row["active_groups"] != (4 if label.startswith("desktop") else 8)
                    or row["hosts"] != 24 or row["python_children"] != 8 or row["cold"] != (i == 0)
                    or (i and not row["same_process_set"]) or row["seconds"] <= 0
                    or not math.isclose(row["decisions_per_second"], row["rows"]/row["seconds"])):
                raise ValueError(f"Unmatched {label} cut {i}")
            update = row.get("concurrent_update")
            if ((update is not None) != (i == 2 and label != "full")
                    or update and (update["optimizer_steps"] != 24 or update["rows"] != 49152)):
                raise ValueError(f"Unexpected learner workload for {label} cut {i}")
        cuts[label] = samples
    cpu, gpu = cuts["desktop"][1], cuts["desktop-gpu"][1]
    return dict(behavior_version=version, checkpoint_version=version+1,
                source_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (joint_path, desktop_path)],
                method="Same 24 restored streams. Cut 0 includes startup. Cut 1 measures collection. "
                       "Cut 2 adds an independent frozen 49,152-row update except in full. "
                       "Desktop GPU has only cuts 0 and 1 in a separate process.",
                desktop_cpu_seconds_saved_fraction=1-gpu["cpu_seconds"]/cpu["cpu_seconds"],
                desktop_speed_lost_fraction=1-gpu["decisions_per_second"]/cpu["decisions_per_second"],
                diagnostics=[r for r in events if "event" in r], matched_cuts=cuts)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=report.__doc__)
    parser.add_argument("joint_log", type=Path)
    parser.add_argument("desktop_log", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.joint_log, args.desktop_log), indent=2, allow_nan=False))
