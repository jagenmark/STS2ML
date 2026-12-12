"""Audit one or both complete PIMC-01 panels and print aggregate evidence.

The registered decisions use all seeds. Attribution by first different move
is descriptive and stops before the two games can follow different paths.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_budget_report as report
from pimc_budget_report import require
from pimc_paired_budget import conservative_win_interval


def split_point(a, b, name):
    """Compare only like-for-like search roots while the decisions still agree."""
    for x, y in zip(a["roots"], b["roots"]):
        keys = ("step", "stage", "fight", "digest", "baseline")
        if any(x[k] != y[k] for k in keys):
            return "unmatched_root"
        if x["choice"] != y["choice"]:
            if name == "early" and not y["audit"]["stopped"]:
                return "unexpected_choice"
            if name == "act2" and x["fight"][0] != 2:
                return "unexpected_choice"
            return report.stage_key(x)
    if len(a["roots"]) != len(b["roots"]):
        return "unmatched_root"
    if a["receipt"] != b["receipt"]:
        return "unmatched_receipt"
    return "same"


def audit(rows, name):
    counts = {}
    for row in rows:
        a, b = [row["arms"][k] for k in ("default", name)]
        where = split_point(a, b, name)
        c = counts.setdefault(where, Counter(games=0, gained=0, lost=0))
        c["games"] += 1
        change = int(b["receipt"]["win"]) - int(a["receipt"]["win"])
        if change:
            c["gained" if change > 0 else "lost"] += 1
    return counts


def interventions(rows, name):
    """Descriptive only. All later play, including further switches, counts here."""
    counts = {}
    for row in rows:
        policy, search = [row["arms"][k] for k in ("policy", name)]
        changed = next((r for r in search["roots"] if r["switch"]), None)
        if changed is None:
            require(policy["receipt"] == search["receipt"], "Outcome changed without a switch")
            continue
        group = report.stage_key(changed)
        counts.setdefault(group, Counter(games=0, gained=0, lost=0, later_switches=0))
        c = counts[group]
        c["games"] += 1
        c["later_switches"] += sum(root["switch"] for root in search["roots"]) - 1
        delta = int(search["receipt"]["win"]) - int(policy["receipt"]["win"])
        if delta:
            c["gained" if delta > 0 else "lost"] += 1
    return counts


def policy_comparison(rows, draws):
    """Use one set of paired resamples for all three comparisons to no search."""
    import numpy as np
    values = np.array([[int(row["arms"][name]["receipt"]["win"])
                        for name in report.ARMS] for row in rows], dtype=np.int8)
    delta = values[:, 1:] - values[:, :1]
    rng = np.random.default_rng(1285)
    parts = []
    for i in range(0, draws, 128):
        indices = rng.integers(len(rows), size=(min(128, draws-i), len(rows)))
        parts.append(delta[indices].mean(axis=1))
    limits = np.quantile(np.concatenate(parts), [.025, .975], axis=0)
    out = {}
    for i, name in enumerate(report.VARIANTS):
        gained, lost = (int((delta[:, i] == x).sum()) for x in (1, -1))
        out[name] = dict(gained=gained, lost=lost, first_switch=interventions(rows, name),
                         win_pp=[100 * float(x) for x in (delta[:, i].mean(), *limits[:, i])],
                         conservative_win_pp=[100*x for x in conservative_win_interval(len(rows), gained, lost)])
    return out


def describe(rows, draws):
    import numpy as np

    result = report.summarize(rows, draws=draws)
    result["vs_policy"] = policy_comparison(rows, draws)
    for name in report.VARIANTS:
        stats = result["arms"][name]
        roots = [r for row in rows for r in row["arms"][name]["roots"]]
        wall = stats["search_ms"] / 1000
        cpu = stats["search_cpu_seconds"]
        require(cpu > 0 and wall > 0, "No timed searches")
        stats.update(steps_per_cpu_second=stats["steps"] / cpu, steps_per_second=stats["steps"] / wall,
                     searches_per_second=len(roots) / wall,
                     median_p95_ms=np.quantile([r["ms"] for r in roots], [.5, .95]).tolist())
    for name, result_pair in result["vs_default"].items():
        points = audit(rows, name)
        result_pair["first_different_action"] = points
        require(sum(p["gained"] for p in points.values()) == result_pair["won_instead"]
                and sum(p["lost"] for p in points.values()) == result_pair["lost_instead"],
                "Unaccounted change in outcome")
        if set(points) - {"same", *report.STAGES}:
            result_pair["review"].append("divergence_before_changed_action")
            result_pair["screen"] = report.screen(result_pair, 15 if name == "early" else 8)
            if name == "act2":
                result_pair["screen_15"] = report.screen(result_pair, 15)
    return result


def same_design(protocols):
    from pimc_budget_panel import MODEL_SHA
    import pimc_ticket_host as ticket

    require([p["first"] for p in protocols] in ([6710000], [6710000, 6720000]), "Wrong panel sequence")
    first = protocols[0]
    require(first["model"] == MODEL_SHA and first["runtime"] == dict(
        host=ticket.HOST_SHA, actor=ticket.t.ACTOR_SHA, manifest=ticket.MANIFEST_SHA), "Wrong policy or runtime")
    require(first["seeds"] == 1536 and first["row_references"] is False
            and first["policy_options"] == report.OPTIONS and first["workers"] in range(1, 9),
            "Wrong panel size, transport or policy")
    require(all(p == dict(first, first=p["first"]) for p in protocols), "Panel protocols differ")


def evidence(folders):
    loaded = [report.load_panel(f) for f in folders]
    protocols = [p for p, _ in loaded]
    same_design(protocols)
    panels = {}
    designs = []
    together = []
    for p, rows in loaded:
        pin, = {r["protocol_sha"] for r in rows}
        digest = hashlib.sha256(b"".join(bytes.fromhex(r["checksum"]) for r in rows)).hexdigest()
        designs.append(dict(first=p["first"], protocol_sha=pin, ordered_rows_sha=digest))
        panels[str(p["first"])] = describe(rows, report.DRAWS)
        together.extend(rows)
    if len(loaded) > 1:
        panels["pooled"] = describe(together, report.DRAWS)
    return dict(experiment="PIMC-01", model=protocols[0]["model"], runtime=protocols[0]["runtime"],
                workers=protocols[0]["workers"], design=designs, panels=panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path, nargs="?")
    args = parser.parse_args()
    print(json.dumps(evidence([p for p in (args.first, args.second) if p]), indent=2, allow_nan=False))
