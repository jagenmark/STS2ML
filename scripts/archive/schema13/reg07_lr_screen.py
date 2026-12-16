"""Single-use CPU screen after the agreed PIMC release, local CET."""
import argparse
import copy
from datetime import datetime
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from zipfile import ZipFile

from reg07_lr_capture import ART, LAB, MODELS, SOURCE, SEEDS, capture
from reg07_lr_build import ARMS

ROOT = ART.parent
OUT = ART / "reg07-lr-20261212"
RELEASE = ART / "pimc-released-20261212.txt"
START = datetime(2026, 12, 13, 0, 10)
END = datetime(2026, 12, 13, 1, 15)
CPU = ROOT / ".venv/cpu/Scripts/python.exe"


def guard():
    if not START <= datetime.now() < END or (OUT / "STOP").exists():
        raise RuntimeError("Outside CPU window or private stop")
    if (not RELEASE.is_file() or RELEASE.read_text(encoding="utf-8-sig").strip() != "RELEASED"
            or datetime.fromtimestamp(RELEASE.stat().st_mtime) >= START):
        raise RuntimeError("PIMC did not release before the reserved window")
    if ("Manual pause requested" not in (MODELS.parent / "STOP").read_text(encoding="utf-8-sig")
            or shutil.disk_usage(ART).free < 23.3 * 2**30):
        raise RuntimeError("Main pause or disk margin missing")


def worker(version):
    import torch
    sys.path[:0] = [str(LAB / "update-src"), str(SOURCE)]
    import critic_update as study
    from reg07_lr_step import train_group
    if torch.version.cuda or torch.version.hip:
        raise RuntimeError("CPU only")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(study.step.SEED)
    with ZipFile(BytesIO(sys.stdin.buffer.read())) as archive:
        rows, fields, probes = study.read_rollout(archive)
    guard()
    models, order, info, actor, start = study.initialize(MODELS, version, probes)
    prior = json.loads((LAB / f"paired-update-{version+1}.json").read_text())
    for key in ("weights", "order", "optimizer"):
        if info[key] != prior["info"][key]:
            raise ValueError(f"Different {key}")
    for key, sha in prior["info"]["policy_inputs"].items():
        if sha != study.step.tensor_hash(fields[key]):
            raise ValueError(f"Different {key}")
    for key, sha in prior["info"]["labels"]["behavior"].items():
        if sha != study.step.tensor_hash(fields["behavior_" + key]):
            raise ValueError(f"Different label {key}")
    if len(order) != 48:
        raise ValueError("Incomplete permutation")
    copies = list(models.values())
    copies.append(copy.deepcopy(copies[0]))
    stats, predictions = {}, {}
    for (arm, (factor, lr)), (net, opt) in zip(ARMS.items(), copies, strict=True):
        if [id(p) for g in opt.param_groups for p in g["params"]] != [id(p) for p in net.parameters()]:
            raise ValueError("Optimizer mismatch")
        for group in opt.param_groups:
            group["lr"] = lr
        steps = []
        for i in range(0, len(order), factor):
            guard()
            study.require_resources(OUT, 5.5)
            item = train_group(net, opt, rows, fields, order[i:i+factor], check=i == 0)
            if arm == "control":
                for key in ("loss", "norm"):
                    if abs(item[key] - prior["updates"][i]["behavior"][key]) > 1e-5:
                        raise ValueError(f"Control drift at step {i} in {key}")
            steps.append(item)
        stats[arm] = dict(lr=lr, factor=factor, steps=steps)
        predictions[arm] = study.step.probe(net, probes)
    measures = study.on_probes(actor, start, predictions)
    for panel in measures.values():
        for arm in ARMS:
            row = panel[arm]
            gap = panel["initial_policy"]["tv"]
            motion = row["vs_start"]["tv"]
            row["return_value"] = row["projection"] * panel["initial_rms"]
            row["retraced"] = (gap + motion - row["vs_actor"]["tv"]) / (2 * gap)
    return dict(info=info, stats=stats, measures=measures)


def panel(version):
    memory = capture(version)
    guard()
    env = dict(os.environ, PUBLIC_SCHEMA13_FASTWIRE="0")
    for key in ("PUBLIC_SCHEMA13_INFERENCE", "PUBLIC_SCHEMA13_DLL"):
        env.pop(key, None)
    result = subprocess.run([str(CPU), "-B", __file__, "--worker", str(version)],
                            input=memory.getvalue(), stdout=subprocess.PIPE, check=True, env=env)
    return json.loads(result.stdout)


def screen(results):
    if set(results) != set(SEEDS):
        raise ValueError("Both panels required")
    def passes(panel, name):
        a, b = panel["control"], panel[name]
        return (b["vs_start"]["tv"] >= .5 * a["vs_start"]["tv"]
                and b["vs_start"]["kl"] <= a["vs_start"]["kl"]
                and b["retraced"] <= a["retraced"] - .10
                and abs(b["return_value"]) <= abs(a["return_value"]))
    return [arm for arm in ("ga4-2x", "ga4-4x")
            if all(passes(r["measures"]["combat"], arm) for r in results.values())]


def once():
    OUT.mkdir(exist_ok=False)
    try:
        guard()
        if datetime.now() >= START.replace(minute=12):
            raise RuntimeError("Missed launch")
        results = {}
        for version in SEEDS:
            guard()
            if datetime.now() >= START.replace(minute=49):
                raise RuntimeError("Insufficient time for next panel")
            with (OUT / f"{version}.log").open("xb") as log:
                subprocess.run([sys.executable, "-B", __file__, "--panel", str(version)],
                               stdout=log, stderr=log, check=True)
            results[version] = json.loads((OUT / f"{version}.json").read_text())
        guard()
        save("decision", dict(eligible_for_private_test=screen(results), strength="unmeasured"))
    except Exception:
        (OUT / "hold.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def save(name, value):
    data = json.dumps(value, indent=2, allow_nan=False)
    with (OUT / f"{name}.json").open("x", encoding="utf-8") as file:
        file.write(data + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--panel", type=int, choices=SEEDS)
    mode.add_argument("--worker", type=int, choices=SEEDS)
    args = cli.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if args.once:
        once()
    else:
        guard()
        if args.panel:
            save(args.panel, panel(args.panel))
        else:
            print(json.dumps(worker(args.worker), allow_nan=False))
