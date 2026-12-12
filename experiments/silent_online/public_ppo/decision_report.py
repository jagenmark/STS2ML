"""Audit and summarize complete blocks of the CPU decision panel."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from policy_pilot import digest, paired_win_summary, read, validate, write


def load_panel(folder, *, partial=False):
    path = folder / "manifest.json"
    cfg, identity = read(path), digest(path)
    modes = cfg["action_selection"]
    panel = {mode: [] for mode in modes}
    stop = cfg["seed_start"] + cfg["seeds"]
    for first in range(cfg["seed_start"], stop, cfg["block"]):
        files = {mode: folder / f"{mode}-{first:07d}.json" for mode in modes}
        if partial and not all(f.is_file() for f in files.values()):
            break
        for mode, file in files.items():
            block = read(file)
            if block["manifest"] != identity or block["mode"] != mode:
                raise ValueError(f"Different protocol in {file}")
            validate(block["rows"], dict(first=first, seeds=min(stop - first, cfg["block"])))
            for row in block["rows"]:
                if sum(row["phases"].values()) != row["steps"]:
                    raise ValueError(f"Missing steps for {row['seed']}")
                if row["win"] and (not row["a2"] or not row["a1"]):
                    raise ValueError(f"Missing act clear for {row['seed']}")
            panel[mode].extend(sorted(block["rows"], key=lambda row: row["seed"]))
    if not all(panel.values()):
        raise ValueError("No complete seed blocks")
    return cfg, panel


def milestones(row):
    act3 = sum(boss["key"][0] == 3 for boss in row["bosses"])
    return dict(a1=row["a1"], a2=row["a2"], boss1=act3 >= 1, boss2=act3 >= 2, win=row["win"])


def summarize(rows):
    reach = [milestones(row) for row in rows]
    choices = Counter()
    for row in rows:
        choices.update(row["choices"])
    capped = [row for row in rows if row["status"] == "step_limit"]
    return dict(seeds=len(rows), **{k: sum(stage[k] for stage in reach) for k in reach[0]},
                mean_floor=mean(row["floor"] for row in rows),
                mean_steps=mean(row["steps"] for row in rows),
                repeat_count=sum(row["first_repeat"] is not None for row in rows),
                caps=[dict(seed=row["seed"], last=row["last"], repeat=row["first_repeat"]) for row in capped],
                loss_rooms=dict(Counter(row["last"][1] or "unknown" for row in rows
                                        if not row["win"] and row["status"] == "terminal")),
                choices=dict(choices))


def factorial(panel):
    """Effects averaged over the other rule, retaining within-seed dependence."""
    import numpy as np

    names = ("sample", "combat", "macro", "greedy")
    if not all(name in panel for name in names):
        return {}
    rows = [sorted(panel[name], key=lambda row: row["seed"]) for name in names]
    if len({tuple(row["seed"] for row in arm) for arm in rows}) != 1:
        raise ValueError("Unpaired factorial panel")
    stages = [[milestones(row) for row in arm] for arm in rows]
    out = {}
    for key in stages[0][0]:
        s, c, m, g = np.array([[row[key] for row in arm] for arm in stages], dtype=float)
        out[key] = {}
        for name, effect in (("combat", (c - s + g - m) / 2), ("macro", (m - s + g - c) / 2),
                             ("interaction", g - m - c + s)):
            levels, counts = np.unique(effect, return_counts=True)
            rng = np.random.default_rng(17920)
            draws = rng.multinomial(len(s), counts / len(s), size=20_000)
            boot = (draws * levels).sum(axis=1) / len(s)
            out[key][name] = dict(delta=float(effect.mean()),
                                  bootstrap95=np.quantile(boot, [.025, .975]).tolist())
    return out


def report(folder, partial=False):
    cfg, panel = load_panel(folder, partial=partial)
    control = "sample" if "sample" in panel else next(iter(panel))
    summary = {k: summarize(rows) for k, rows in panel.items()}
    return dict(protocol=cfg, modes=summary, control=control, paired={
        k: paired_win_summary(panel[control], rows) for k, rows in panel.items() if k != control
    }, factorial=factorial(panel))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--partial", action="store_true", help="Only inspect matching blocks, no report written")
    args = cli.parse_args()
    result = report(args.folder, args.partial)
    if not args.partial:
        write(args.folder / "report.json", result)
    for name, arm in result["modes"].items():
        print(name, *(f"{k}={arm[k]}" for k in ("seeds", "a1", "a2", "boss1", "boss2", "win")),
              f"caps={len(arm['caps'])}", f"mean_floor={arm['mean_floor']:.2f}")
    print(json.dumps(result["paired"]))
    print(json.dumps(result["factorial"].get("win")))
