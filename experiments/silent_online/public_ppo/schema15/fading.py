"""KICK-01. Run isolated calibration or a bounded segment of the locked arm."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path

from . import bundle
from .fading_collect import HASH, VERSION, HORIZON, publication, active
from .kickstart import STUDENT, SHA256
from .overlap_runner import SHAPES, digest, restart_gate, run, write_json
from .s15_main import exclusive

ROOT = bundle.ROOT / "s15-kick01"
CAL = ROOT / "calibration"
ARM = ROOT / "online"
LOCK = ROOT / "lock.json"
KEEP = (0, 2, 16, 32, 51, 64, 128, 130, 192, 256, 512)


def beta(beta0, u):
    if u <= 0:
        return 0.0
    return beta0 * max(0.0, 1 - (u - 1) / (HORIZON - 1))


def groups(learner):
    adam, muon = learner.optimizer.param_groups
    expected = 1e-5 + 4e-5 * min(1, max(0, learner.controller.completed - 1) / 63)
    if (
        learner.temperature != 0.5
        or learner.kind != "normuon"
        or learner.optimizer.adam.param_groups[0] is not adam
        or muon["lr_scale"] != 1.0
        or learner.optimizer.scale != 1.0
        or adam["eps"] != 1e-5
        or adam["lr"] != expected
        or muon["lr"] != expected
    ):
        raise ValueError("Unexpected optimizer groups or temperature")
    return dict(
        adam_lr=adam["lr"],
        adam_peak=5e-5,
        normuon_lr=muon["lr"],
        lr_scale=muon["lr_scale"],
        adam_tensors=len(adam["params"]),
        normuon_tensors=len(muon["params"]),
    )


def coverage(batch):
    rows = [r["teacher"] for r in batch.lanes.values()]
    counts = [sum(t["eligible"][i] for t in rows) for i in range(2)]
    n = sum(t["labelled"] for t in rows)
    fresh = sum(t["fresh"] for t in rows)
    if (
        sum(counts) != n
        or fresh != sum(batch.count - r["practice"] - r["replay"] for r in batch.lanes.values())
        or not min(counts)
    ):
        raise ValueError("Incomplete fresh labels")
    return dict(
        combat=counts[0],
        macro=counts[1],
        labelled=n,
        eligible=sum(counts),
        failures=sum(t["failures"] for t in rows),
        fresh=fresh,
        label_worker_s=sum(t["label_s"] for t in rows),
        inference_worker_s=sum(t["inference_s"] for t in rows),
    )


class Arm:
    keep = KEEP

    def __init__(self, mode):
        self.mode = mode
        self.dry = mode in ("reference", "measure")
        self.folder = ARM if mode == "online" else CAL
        self.panel = None
        self.beta0 = None
        if mode == "online":
            lock = json.loads(LOCK.read_bytes())
            self.beta0 = lock["beta0"]
            if (
                not 0 < self.beta0 <= 1
                or lock["teacher"] != HASH
                or lock["student"] != SHA256
                or lock["horizon"] != HORIZON
                or lock["measurement"] != digest(CAL / "measure.json")
            ):
                raise ValueError("Invalid calibration lock")

    def teacher(self, origin):
        return publication() if origin < 129 and self.mode != "reference" else nullcontext()

    def contract(self, clock):
        u = clock["policy_updates"]
        if u != max(0, clock["version"] - 2):
            raise ValueError("Wrong policy clock")
        return dict(
            teacher=HASH,
            version=VERSION,
            student=SHA256,
            beta0=self.beta0,
            schedule="linear",
            horizon=HORIZON,
            policy_updates=u,
            temperature=0.5,
            anchor_temperature=1.0,
            macro_weight=2,
            lr_scale=1.0,
            lock=digest(LOCK) if self.beta0 else None,
            sources={
                n: digest(Path(__file__).with_name(n))
                for n in (
                    "fading.py",
                    "fading_loss.py",
                    "dual_menu.py",
                    "fading_collect.py",
                    "distill_collect.py",
                )
            }
            if self.beta0
            else None,
        )

    def begin(self, learner, batch, fixed):
        groups(learner)
        enabled = active(learner.version) and self.mode != "reference"
        if any(("teacher" in r) != enabled for r in batch.lanes.values()):
            raise ValueError("Label clock mismatch")
        self.coverage = coverage(batch) if enabled else None
        if self.dry:
            import hashlib
            from schema14_collect import _digest

            self.inputs = dict(
                collect_s=batch.seconds,
                decisions={
                    k: hashlib.sha256(batch.join(k).tobytes()).hexdigest()
                    for k in ("choice", "logp", "reward", "terminal", "macro")
                },
                rng=_digest([batch.lanes[i]["stream"]["rng"] for i in range(24)]),
            )
            import numpy as np

            np.savez(
                CAL / (self.mode + "-rows.npz"),
                **{k: batch.join(k) for k in ("choice", "logp", "reward", "terminal", "macro")},
            )
            write_json(
                CAL / (self.mode + "-inputs.json"), dict(self.inputs, coverage=self.coverage)
            )
        if self.mode == "online":
            from .fading_loss import Anchor, panel_v0

            if self.panel is None:
                self.panel = panel_v0(self.folder, fixed, learner.version)
            if not learner.warming:
                u = learner.controller.completed + 1
                learner.anchor = Anchor(learner, beta(self.beta0, u))

    def measure(self, learner, training, group, monitor):
        from .fading_loss import measure

        if learner.version != 2:
            raise ValueError("Calibration requires the verified warmed student")
        result = measure(self, learner, training, group, monitor)
        result.update(coverage=self.coverage, groups=groups(learner), **self.inputs)
        write_json(CAL / (self.mode + ".json"), result)

    def metrics(self, learner, batch):
        episodes = [
            e
            for lane in batch.lanes.values()
            for e in lane["episodes"]
            if not e.get("practice") and not e.get("seed_replay")
        ]
        wins = sum(bool(e.get("win")) and not e.get("step_limit") for e in episodes)
        reached = [
            len(episodes),
            *(sum((e.get("act") or 0) >= a for e in episodes) for a in (2, 3)),
            wins,
        ]
        sampled = dict(
            games=len(episodes),
            wins=wins,
            wr=wins / len(episodes) if episodes else None,
            conversion=[b / a if a else None for a, b in zip(reached, reached[1:])],
        )
        result = dict(optimizer_groups=groups(learner), teacher=self.coverage, sampled=sampled)
        if self.panel is not None:
            from .fading_loss import drift

            result["v0_panel"] = drift(learner.model, self.panel)
        if learner.anchor is not None:
            result["anchor"] = learner.anchor.metrics(self.coverage)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("warm", "reference", "measure", "online"))
    parser.add_argument("--until", type=int)
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    ROOT.mkdir(exist_ok=True)
    arm = Arm(args.mode)
    with exclusive():
        preflight = restart_gate()
        latest = arm.folder / "train/latest.json"
        resume = latest.exists()
        origin = json.loads(latest.read_bytes())["version"] if resume else 0
        if (arm.dry and origin != 2) or (args.mode == "warm" and resume):
            raise ValueError("Invalid calibration start")
        end = args.until if args.mode == "online" else (3 if arm.dry else 2)
        if args.mode == "online" and end not in (51, 128, 256, 512):
            raise ValueError("Unknown milestone")
        if not 1 <= end - origin <= 256:
            raise ValueError("Invalid segment length")
        print(args.mode, origin, end, preflight, flush=True)
        run(
            arm.folder,
            SHAPES[1],
            512,
            end - origin,
            resume,
            preflight=preflight,
            optimizer="normuon",
            normuon_lr=5e-5,
            temperature=0.5,
            init_from_student=None if resume else STUDENT,
            live=True,
            fading=arm,
        )


if __name__ == "__main__":
    main()
