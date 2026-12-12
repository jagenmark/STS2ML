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


def report(folder, partial=False, *, export=False):
    cfg, panel = load_panel(folder, partial=partial)
    control = "sample" if "sample" in panel else next(iter(panel))
    summary = {k: summarize(rows) for k, rows in panel.items()}
    result = dict(protocol=cfg, modes=summary, control=control, paired={
        k: paired_win_summary(panel[control], rows) for k, rows in panel.items() if k != control
    }, factorial=factorial(panel))
    if export:
        result.update(evidence(panel))
    return result


def verify_ema(folder, archive):
    """Verify common episode receipt fields against a scheduled frozen EMA evaluation."""
    cfg, panel = load_panel(folder)
    protocol = archive / "eval-protocol.json"
    saved = read(protocol)
    if (cfg["weights"] != "ema" or cfg["action_selection"].get("sample") != [1., 1.]
            or saved.get("action_selection") != "sample" or saved.get("long_diagnostic")
            or cfg.get("search_gamma") is not None or saved.get("search_gamma") is not None):
        raise ValueError("Require standard sampled EMA without search")
    for k in ("checkpoint_sha256", "schema", "weights", "act_list", "panel", "seed_start", "seeds",
              "rng_entropy", "max_episode", "host_sha256", "actor_dll_sha256", "policy_options"):
        if k not in cfg or k not in saved or cfg[k] != saved[k]:
            raise ValueError(f"Different archived condition: {k}")
    path = archive / "receipts.json"
    receipts = read(path)
    validate(receipts, dict(first=cfg["seed_start"], seeds=cfg["seeds"]))
    by_seed = {r["seed"]: r for r in panel["sample"]}
    fields = ("seed", "source", "start_floor", "status", "steps", "win", "act", "act1_name", "act_floor",
              "floor", "floors", "reached_a1_boss", "a1", "a2")
    for row in receipts:
        replay = by_seed[row["seed"]]
        for field in fields:
            if field not in row or field not in replay or row[field] != replay[field]:
                raise ValueError(f"Different receipt for {row['seed']} at {field}")
    return dict(protocol=digest(protocol), receipts=digest(path), fields=fields, matched=len(receipts))


def compare_rules(original, trial, *, allow_source_change=False):
    """A rule experiment may change the menus, never the game or weights."""
    before, base = load_panel(original)
    after, variant = load_panel(trial)
    for k in ("checkpoint_sha256", "schema", "weights", "act_list", "panel", "seed_start", "seeds",
              "rng_entropy", "max_episode", "host_sha256", "actor_dll_sha256", "runtime_sha256", "lanes", "block"):
        if before[k] != after[k]:
            raise ValueError(f"Different evaluation condition: {k}")
    a, b = before.get("source", {}), after.get("source", {})
    changed_source = {k: [a.get(k), b.get(k)] for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)}
    if changed_source and not allow_source_change:
        raise ValueError("Different panel source")
    permitted = {"commit_smith", "commit_removal", "direct_smith", "retry_smith"}
    for k in set(before.get("policy_options", {})) | set(after.get("policy_options", {})):
        if k not in permitted and before.get("policy_options", {}).get(k) != after.get("policy_options", {}).get(k):
            raise ValueError(f"Different non-menu option: {k}")
    pairs = {}
    for mode, rows in variant.items():
        if before["action_selection"].get(mode) != after["action_selection"][mode]:
            raise ValueError(f"Different policy selection for {mode}")
        old = {r["seed"]: r for r in base[mode]}
        changed = [r for r in rows if any(r[k] != old[r["seed"]][k]
                                          for k in ("win", "floor", "status", "steps"))]
        pairs[mode] = dict(paired=paired_win_summary(base[mode], rows), changed=len(changed),
                           old_caps_won=sum(r["win"] and old[r["seed"]]["status"] == "step_limit" for r in rows),
                           old_caps=sum(r["status"] == "step_limit" for r in old.values()),
                           new_caps=sum(r["status"] == "step_limit" for r in rows),
                           earlier_wins_lost=[r["seed"] for r in rows if old[r["seed"]]["win"] and not r["win"]])
        if changed_source:
            pairs[mode]["changed_source"] = changed_source
    return pairs


def evidence(panel):
    """Compact seed outcomes for recomputing paired effects without the local runs."""
    result = {}
    result["seed_columns"] = ["index", "a1", "a2", "boss1", "boss2", "win", "floor", "steps"]
    result["seed_rows"] = {
        k: [[int(r["seed"].split("_")[-1]), *map(int, milestones(r).values()), r["floor"], r["steps"]]
            for r in sorted(rows, key=lambda x: x["seed"])] for k, rows in panel.items()}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--partial", action="store_true", help="Only inspect matching blocks, no report written")
    cli.add_argument("--compare", type=Path, help="Paired control with the same seeds and policy")
    cli.add_argument("--verify-ema", type=Path, help="Require a matching scheduled EMA protocol and all episode results")
    cli.add_argument("--allow-source-change", action="store_true",
                     help="Record differing Python source hashes for historical menu comparisons")
    cli.add_argument("--evidence", type=Path, help="Export compact per-seed outcomes")
    args = cli.parse_args()
    if args.partial and (args.compare or args.evidence or args.verify_ema):
        cli.error("Comparison and evidence require all blocks")
    result = report(args.folder, args.partial, export=bool(args.evidence))
    if not args.partial:
        if args.verify_ema:
            result["verified_ema"] = verify_ema(args.folder, args.verify_ema)
        if args.compare:
            result["menu_comparison"] = compare_rules(args.compare, args.folder,
                                                        allow_source_change=args.allow_source_change)
            print(json.dumps(result["menu_comparison"]))
        write(args.folder / "report.json", result)
        if args.evidence:
            args.evidence.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False)
                                     + "\n", encoding="utf-8")
    for name, arm in result["modes"].items():
        print(name, *(f"{k}={arm[k]}" for k in ("seeds", "a1", "a2", "boss1", "boss2", "win")),
              f"caps={len(arm['caps'])}", f"mean_floor={arm['mean_floor']:.2f}")
    print(json.dumps(result["paired"]))
    print(json.dumps(result["factorial"].get("win")))
