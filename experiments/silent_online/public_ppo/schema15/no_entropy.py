"""KICK-02. Resume KICK-01 v128 without either entropy bonus."""

import json
from pathlib import Path
import shutil

from . import fading
from .overlap_runner import SHAPES, digest, restart_gate, run, write_json
from .s15_main import exclusive

ROOT = fading.ROOT.with_name("s15-kick01-noent")
ARM = ROOT / "online"
KEEP = (128, 130, 192, 256)
PARENT = "3827e87766be58b53496d9548198e462a9923cdff461f367d9cf8231aa1900c5"
PANEL = "fd9046e152fc3ad9d05118e0513529e2dc8eb07a9f14f5f18449d46726bfa374"


def treatment():
    return dict(parent_sha256=PARENT, panel_sha256=PANEL, after_version=128,
                combat_entropy_bonus=0.0, macro_entropy_bonus=0.0,
                source=digest(Path(__file__)))


def prepare():
    """Copy the published endpoint once. Never alias mutable files into the parent."""
    src = fading.ARM
    train = ARM / "train"
    if ROOT.resolve() != ROOT or ARM.resolve() != ARM or train.resolve() != train:
        raise ValueError("Unexpected branch path")
    if not ARM.exists():
        stage = ROOT / "initializing"
        stage.mkdir()
        (stage / "train").mkdir()
        for name in ("panel.pt", "panel.sha256", "train/v128.pt", "train/v128.json",
                     "train/v128.pin", "train/protocol.json"):
            shutil.copyfile(src / name, stage / name)
        write_json(stage / "train/latest.json",
                   dict(version=128, receipt=digest(stage / "train/v128.json")))
        write_json(stage / "treatment.json", treatment())
        stage.rename(ARM)
    if (digest(train / "v128.pt") != PARENT
            or digest(train / "v128.json") != digest(src / "train/v128.json")
            or digest(ARM / "panel.pt") != PANEL
            or (ARM / "panel.sha256").read_text() != PANEL
            or json.loads((ARM / "treatment.json").read_bytes()) != treatment()):
        raise ValueError("Changed KICK-02 inputs")


def record_rewards(lanes, carry):
    """Sum actual fresh rollout rewards across cuts. Mark any pre-resume prefixes."""
    for lane, data in lanes.items():
        total, steps = carry.get(lane, (0.0, 0))
        start = 0
        rewards = data["reward"]
        for e in data["episodes"]:
            stop = e["offset"] + 1
            if not e.get("practice") and not e.get("seed_replay"):
                total += float(rewards[start:stop].sum(dtype="float64"))
                steps += stop - start
                e.update(observed_return=total, observed_steps=steps)
            total, steps, start = 0.0, 0, stop
        carry[lane] = (total + float(rewards[start:].sum(dtype="float64")),
                       steps + len(rewards) - start)


class Arm(fading.Arm):
    keep = KEEP
    entropy_bonus = False

    def __init__(self):
        super().__init__("online")
        self.folder = ARM
        self.carry = {}

    def contract(self, clock):
        result = super().contract(clock)
        if not 128 <= clock["version"] <= 256:
            raise ValueError("Outside KICK-02 budget")
        if clock["version"] > 128:
            result["treatment"] = treatment()
        return result

    def begin(self, learner, batch, fixed):
        super().begin(learner, batch, fixed)
        record_rewards(batch.lanes, self.carry)

    def metrics(self, learner, batch):
        row = super().metrics(learner, batch)
        if any(g["entropy"] != 0 for g in row["anchor"]["gradients"].values()):
            raise ValueError("Unexpected entropy gradient")
        return dict(row, combat_entropy_bonus=0.0, macro_entropy_bonus=0.0)


if __name__ == "__main__":
    with exclusive():
        prepare()
        origin = json.loads((ARM / "train/latest.json").read_bytes())["version"]
        if not 128 <= origin < 256:
            raise ValueError("Invalid KICK-02 start")
        preflight = restart_gate()
        print("KICK-02", origin, 256, preflight, flush=True)
        run(ARM, SHAPES[1], 512, 256 - origin, True, preflight=preflight,
            optimizer="normuon", normuon_lr=5e-5, temperature=0.5, live=True, fading=Arm())
