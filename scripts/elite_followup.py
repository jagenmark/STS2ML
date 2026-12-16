"""Read completed S14 panels only. Print a baseline CSV or paired changes."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/public-ppo-schema14-v114-main"
BASE = ROOT / "docs/evidence/elite-panels.csv"
MODES = ("greedy", "sampled")
OUTCOMES = ("a1", "a2", "reached_a3_boss", "act3_boss1_clear", "win")
TARGETS = ("INFESTED_PRISM", "DECIMILLIPEDE_SEGMENT_BACK", "MECHA_KNIGHT", "SOUL_NEXUS")


def read(path):
    return json.loads(path.read_bytes())


def panel(version):
    tag = f"v{version}"
    p = read(RUN / f"paired-evals/{tag}-192.json")
    if (p["checkpoint"] != tag or p["games"] != 192 or p["weights"] != "ema"
            or p["act_list"] != "seeded" or p["menu_rules"] != "s14-fast18b-seeded-a10-v2"
            or p["manifest"] != "bd10589fa1d1b9d00bf8831a387a9a3e7c08ca030865e094fec177e8abd69770"):
        raise ValueError("Panel protocol changed")
    for mode in MODES:
        suffix = "-greedy" if mode == "greedy" else ""
        report = read(RUN / f"ema-eval-{tag}{suffix}.json")
        games = sorted(p[mode], key=lambda g: g["seed"])
        if ([g["seed"] for g in games] != [f"S14_EVAL_{i:07d}" for i in range(192)]
                or report["checkpoint"] != tag or report["policy"] != mode
                or report["panel"] != "S14_EVAL" or report["weights"] != "ema"
                or report["runtime"] != "schema14-combat-v2" or report["seeds"] != 192
                or report["host_errors"] or report["step_limits"]
                or any(g["status"] != "terminal" or g["step_limit"] for g in games)):
            raise ValueError(f"Incomplete or incompatible {tag} {mode}")
        rest = report["rest_site"]
        row = dict(version=version, mode=mode, decisions=p["decisions"],
                   smith=rest["smith_chosen"], offered=rest["smith_offered"],
                   smith_pct=rest["smith_rate_pct"], removals=report["shop"]["removals"])
        for key in OUTCOMES:
            row[key] = sum(g[key] for g in games)
        if row["win"] != report["strength"]["wins"]["count"]:
            raise ValueError("Report and panel disagree")
        for act in "123":
            route = report["route"]["by_act"][act]
            pot = report["potions"]["by_act_room"][act]["Elite"]
            row.update({f"a{act}_{k}": v for k, v in (
                ("boss_runs", route["runs_reached_boss"]), ("elites", route["avg_elites"]),
                ("fights", pot["fights"]), ("uses", pot["used"]), ("uses_per_fight", pot["avg_used"]))})
        for name in TARGETS:
            fight, = (e for e in report["encounters"] if e["room_type"] == "Elite"
                      and "MONSTER."+name in e["id"].split("+"))
            for k in ("fights", "deaths", "avg_hp_loss", "avg_hp_loss_survived"):
                row[name.lower()+"_"+k] = fight[k]
        # Preserve matched outcomes in ascending panel order, without private trajectories.
        for key in OUTCOMES:
            row[key+"_bits"] = "".join(str(int(g[key])) for g in games)
        yield row


def compare(old, new):
    if old["mode"] != new["mode"]:
        raise ValueError("Mixed policies")
    print(new["mode"], old["version"], "->", new["version"])
    for k in OUTCOMES:
        pairs = list(zip(old[k+"_bits"], new[k+"_bits"], strict=True))
        print(k, old[k], new[k], "gained", pairs.count(("0","1")), "lost", pairs.count(("1","0")))
    for k, v in new.items():
        if k not in OUTCOMES and k not in ("version", "mode") and not k.endswith("_bits"):
            print(k, old[k], v, f"{float(v)-float(old[k]):+.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", type=int, nargs="?")
    args = parser.parse_args()
    if args.version is None:
        rows = [r for version in (15936, 16080) for r in panel(version)]
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    else:
        with BASE.open(encoding="utf-8-sig") as f:
            baseline = {r["mode"]: r for r in csv.DictReader(f) if r["version"] == "16080"}
        for result in list(panel(args.version)):
            compare(baseline[result["mode"]], result)
