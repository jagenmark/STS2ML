"""Audit PIMC-03 paired game receipts, ignoring all timing data."""

import argparse
from collections import Counter
import hashlib
import json
from math import comb
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pimc_boss_panel as panel

require = panel.require
sys.path.insert(0, str(panel.base.t.CODE))
DRAWS = 8192
PROTOCOL_SHA = "b1f8814b33809a94b465e3f563b7f1d28fbe5c60054cf2d42cb6874331fce791"
METRICS = ("win", "a2", "reached_a2_boss", "reached_a3_boss", "act3_boss1_clear")
PAIRS = (("boss", "standard"), ("standard", "policy"), ("boss", "policy"))


def exact_p(gained, lost):
    """Two-sided exact binomial test conditional on the number of discordant pairs."""
    n = gained + lost
    return min(1.0, (2 * sum(comb(n, k) for k in range(min(gained, lost) + 1))) / (1 << n))


def paired(counts):
    """Stratified seed bootstrap through the empirical {-1, 0, 1} contrasts."""
    from pimc_paired_budget import conservative_win_interval

    rng = np.random.default_rng(2201603)
    samples = np.zeros(DRAWS, np.int32)
    total = gained = lost = 0
    for n, plus, minus in counts:
        require(n > 0 and min(plus, minus) >= 0 and plus + minus <= n, "Invalid discordant counts")
        p = np.array([plus, minus, n - plus - minus], np.float64) / n
        draw = rng.multinomial(n, p, size=DRAWS)
        samples += draw[:, 0] - draw[:, 1]
        total += n
        gained += plus
        lost += minus
    require(total > 0, "Empty panel")
    return dict(
        n=total,
        gained=gained,
        lost=lost,
        pp=[
            100.0 * x / total
            for x in (gained - lost, *np.quantile(samples, [0.025, 0.975]).tolist())
        ],
        conservative_pp=[100.0 * x for x in conservative_win_interval(total, gained, lost)],
        exact_p=exact_p(gained, lost),
    )


def roots(arm):
    return [r for r in arm["roots"] if r["baseline"] != r["choice"]]


def stage(r):
    if r["stage"] != "other":
        return r["stage"]
    return f"act{r['fight'][0]}_{r['fight'][2].lower()}"


def first_change(row, candidate="boss", control="standard"):
    """Find the first actual action change, including skipped eligible searches."""
    a, b = (row["arms"][k] for k in (candidate, control))
    selected = [{r["step"]: r for r in roots(arm)} for arm in (a, b)]
    for t in sorted(set(selected[0]) | set(selected[1])):
        x, y = (moves.get(t) for moves in selected)
        if x and y:
            require(x == y, "Shared intervention differs under identical search settings")
            continue
        r = x or y
        if control != "policy":
            require(
                (x and r["fight"][2] == "Boss") or (y and r["fight"][2] == "Elite"),
                "Unexpected first action difference",
            )
        return (candidate if x else control) + "_" + stage(r)
    require(a["receipt"] == b["receipt"], "Different terminal receipts without intervention")
    return "same"


def validate(row):
    panel.verify(row)
    for k, arm in row["arms"].items():
        rec = arm["receipt"]
        require(
            all(type(rec[m]) is bool for m in METRICS)
            and rec["a2"] == (rec["act"] >= 3)
            and (not rec["win"] or rec["act3_boss1_clear"])
            and rec["act1_name"] == row["arms"]["policy"]["receipt"]["act1_name"]
            and 0 < rec["steps"] <= 3000,
            "Inconsistent game receipt",
        )
        require(all(type(n) is int and n > 0 for n in arm["skipped"].values()), "Bad skip count")
        for r in arm["roots"]:
            act, _, room = r["fight"]
            valid = ("act3_boss1", "act3_boss2") if act == 3 and room == "Boss" else ("other",)
            require(
                r["stage"] in valid
                and type(r["trees"]) is int
                and 12 <= r["trees"] <= 32
                and min(r["baseline"], r["choice"]) >= 0,
                "Unexpected search work",
            )
    first_change(row)


def load():
    # The collector hashes the live bindings at both ends of the run. The
    # report needs only its pinned manifest and the small completed receipts.
    cfg = json.loads((panel.LAB / "protocol.json").read_bytes())
    pin = panel.base.checksum(cfg)
    require(pin == PROTOCOL_SHA and cfg["model"] == panel.base.MODEL_SHA, "Game protocol changed")
    for path in (Path(panel.__file__), Path(panel.q.__file__), panel.q.ARCHIVE):
        require(panel.base.t.digest(path) == cfg["sources"][path.name], "Collection source changed")
    wanted = panel.indices()
    require(len(wanted) == len(set(wanted)) == 2 * panel.N, "Overlapping panels")
    require(
        {x.name for x in panel.LAB.glob("game-*.z")} == {panel.out(i).name for i in wanted}
        and not (panel.LAB / "STOP").exists()
        and not (panel.LAB / "active.lock").exists()
        and not any(panel.LAB.glob("*.partial")),
        "Unfinished or mixed collection",
    )
    rows = {start: [] for start in panel.STARTS}
    full = hashlib.sha256()
    for i in wanted:
        row = panel.q.read(panel.out(i), pin)
        require(i == row["index"], "Misfiled seed")
        validate(row)
        full.update(bytes.fromhex(panel.base.t.digest(panel.out(i))))
        start = next(start for start in panel.STARTS if start <= i < start + panel.N)
        rows[start].append(row)
    return rows, dict(
        protocol=pin,
        ordered_results=full.hexdigest(),
        model=cfg["model"],
        runtime=cfg["runtime"],
        report_sha=panel.base.t.digest(Path(__file__)),
    )


def count_pairs(rows, candidate, control, key):
    delta = [
        int(r["arms"][candidate]["receipt"][key]) - int(r["arms"][control]["receipt"][key])
        for r in rows
    ]
    return len(rows), delta.count(1), delta.count(-1)


def attributed(rows, candidate, control):
    result = {}
    for r in rows:
        key = first_change(r, candidate, control)
        bucket = result.setdefault(
            key, Counter(seeds=0, win_gained=0, win_lost=0, a2_gained=0, a2_lost=0)
        )
        bucket["seeds"] += 1
        for metric in ("win", "a2"):
            _, plus, minus = count_pairs([r], candidate, control, metric)
            bucket[metric + "_gained"] += plus
            bucket[metric + "_lost"] += minus
    return result


def describe(panels):
    rows = [r for block in panels for r in block]
    result = dict(seeds=len(rows), arms={}, contrasts={})
    for k in panel.ARMS:
        arms = [r["arms"][k] for r in rows]
        searched = [r for arm in arms for r in arm["roots"]]
        changes = [r for arm in arms for r in roots(arm)]
        stats = {m: sum(a["receipt"][m] for a in arms) for m in METRICS}
        result["arms"][k] = dict(
            **stats,
            caps=sum(a["receipt"]["status"] == "step_limit" for a in arms),
            searches=len(searched),
            switches=len(changes),
            games_changed=sum(bool(roots(a)) for a in arms),
            trees=sum(r["trees"] for r in searched),
            by_stage=Counter(map(stage, searched)),
            changed_by_stage=Counter(map(stage, changes)),
            skipped=sum(a["skipped"].get("remembered_draw_order", 0) for a in arms),
        )
    for a, b in PAIRS:
        effect = {m: paired([count_pairs(p, a, b, m) for p in panels]) for m in METRICS}
        breakdown = attributed(rows, a, b)
        for key in ("win", "a2"):
            for name in ("gained", "lost"):
                require(
                    sum(g[key + "_" + name] for g in breakdown.values()) == effect[key][name],
                    "Unattributed difference",
                )
        result["contrasts"][a + "_vs_" + b] = dict(**effect, first_intervention=breakdown)
    return result


def combined(panels):
    """Secondary precision check with the same model on the two earlier panels."""
    earlier = json.loads(panel.q.ARCHIVE.read_bytes())
    require(
        earlier["model"] == panel.base.MODEL_SHA
        and earlier["runtime"] == json.loads((panel.LAB / "protocol.json").read_bytes())["runtime"],
        "Previous panels used a different player",
    )
    counts = []
    seeds = set(panel.indices())
    totals = Counter()
    for spec in earlier["design"]:
        start = spec["first"]
        old = earlier["panels"][str(start)]
        previous = set(range(start, start + old["seeds"]))
        require(
            old["complete"] and seeds.isdisjoint(previous), "Incomplete or repeated earlier panel"
        )
        seeds.update(previous)
        d = old["vs_policy"]["default"]
        counts.append((old["seeds"], d["gained"], d["lost"]))
        totals["standard"] += old["arms"]["default"]["wins"]
        totals["policy"] += old["arms"]["policy"]["wins"]
    for block in panels:
        counts.append(count_pairs(block, "standard", "policy", "win"))
        for k in totals:
            totals[k] += sum(row["arms"][k]["receipt"]["win"] for row in block)
    result = paired(counts)
    require(
        result["gained"] - result["lost"] == totals["standard"] - totals["policy"],
        "Combined wins disagree",
    )
    return dict(wins=totals, standard_vs_policy=result)


def decision(pooled, separate):
    effect = pooled["contrasts"]["boss_vs_standard"]
    if any(a["caps"] for a in pooled["arms"].values()):
        return "hold_caps"
    if (
        effect["win"]["pp"][1] > 0
        and effect["a2"]["pp"][2] >= 0
        and all(s["contrasts"]["boss_vs_standard"]["win"]["pp"][0] >= 0 for s in separate)
    ):
        return "consider_independent_replication"
    return "retain_standard"


def summary():
    rows, pins = load()
    separate = {str(s): describe([v]) for s, v in rows.items()}
    blocks = list(rows.values())
    pooled = describe(blocks)
    return dict(
        id="PIMC-03",
        pins=pins,
        method="Candidate minus control in percentage points. "
        "Paired 95% bootstrap over game seeds within panel, 8192 draws. "
        "Exact conditional two-sided sign test and conservative simultaneous bounds as sensitivity checks.",
        panels=separate,
        pooled=pooled,
        screen=decision(pooled, separate.values()),
        descriptive_with_pimc01=combined(blocks),
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(summary(), indent=2, allow_nan=False))
