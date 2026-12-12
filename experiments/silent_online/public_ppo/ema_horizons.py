"""Build evaluation-only generation-end EMA shadows from contiguous Schema 13 snapshots."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HALVES = (2_000_000, 8_000_000, 32_000_000)


def build(source, first, last, output):
    if last <= first or first < 0:
        raise ValueError("Provide at least two consecutive checkpoints")
    if (source.resolve() in output.resolve().parents or
            "public-ppo-schema13-v114-main" in output.resolve().parts):
        raise ValueError("Use a separate evaluation directory")
    if output.exists():
        raise FileExistsError(output)
    shadows = {}
    for version in range(first, last + 1):
        with np.load(source / f"v{version}.npz", allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files}
        cfg = tuple(int(data[k]) for k in ("schema", "width", "heads", "layers", "id_version"))
        keys = sorted(k for k in data if k.startswith("ema__"))
        if cfg[0] != 13 or not keys:
            raise ValueError("Expected paired Schema 13 weights")
        steps = int(data["ema_steps"])
        if version == first:
            initial, initial_steps, names = cfg, steps, keys
            shadows = {h: {key: data[key].copy() for key in keys} for h in HALVES}
        if cfg != initial or keys != names or steps != initial_steps + (version-first)*48:
            raise ValueError(f"Unexpected checkpoint or optimizer cadence at v{version}")
        for key in keys:
            raw = data[key[5:]]
            if (raw.shape != shadows[HALVES[0]][key].shape or raw.dtype != np.float32
                    or data[key].shape != raw.shape or data[key].dtype != np.float32
                    or not np.isfinite(raw).all() or not np.isfinite(data[key]).all()):
                raise ValueError(f"Invalid parameter {key}")
            if version > first:
                for h, shadow in shadows.items():
                    shadow[key] += (raw - shadow[key]) * (-math.expm1(-math.log(2)*24576/h))
    output.mkdir(parents=True, exist_ok=False)
    for h, shadow in shadows.items():
        np.savez(output / f"eval-only-v{last}-half-{h}.npz", **(data | shadow))
    receipt = dict(first=first, last=last, initialization="first checkpoint EMA", schema=13,
                   evaluation_only=True, decisions_per_publication=24576, optimizer_steps=48,
                   remaining_initial_weight={h: math.exp2(-(last-first)*24576/h) for h in HALVES})
    (output / "manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("first", type=int)
    cli.add_argument("last", type=int)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    build(args.source, args.first, args.last, args.output)
