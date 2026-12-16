"""Audit contingent public plans without selecting on evaluation outcomes."""

import argparse
from collections import Counter
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
from statistics import fmean
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import pimc_quality_report as report
import pimc_sequence_panel as panel

require = panel.require


def check(row, job, cfg):
    from expert_search import challenger_from
    from pimc_quality_eval import margin

    a, outcomes = row["audit"], row["rows"]
    alt, _ = challenger_from(job["rounds"][0], job["baseline"])
    require(
        row["case"] == job["case"]
        and a["openings"] == [job["baseline"], alt]
        and a["standard"] == job["standard"],
        "Wrong source decision",
    )
    candidates = a["candidates"]
    pairs = set()
    for c in candidates:
        pair = c["first"], c["second"]
        require(
            pair not in pairs
            and c["first"] in a["openings"]
            and c["second"] >= 0
            and job["actions"][c["first"]][0] == "play_card"
            and len(c["key"]) == 64
            and len(c["pilot"]) == 2
            and all(map(isfinite, c["pilot"])),
            "Invalid candidate plan",
        )
        pairs.add(pair)
    require(
        len(pairs) <= 4
        and len({p[0] for p in pairs}) + sum(a["failures"].values()) == 2
        and all(sum(p[0] == f for p in pairs) <= 2 for f in a["openings"]),
        "Wrong candidate set",
    )
    forecasts = 0
    reason = "unavailable"
    if candidates:
        forecasts = 2 * (len(candidates) + 1)
        j = max(range(len(candidates)), key=lambda i: fmean(candidates[i]["pilot"]))
        require(j == a["selected"], "Pilot winner changed")
        reason = "screen"
        if fmean(candidates[j]["pilot"]) >= cfg["screen"]:
            reason = "confirmation_menu"
            if "matched" in a:
                require(len(a["matched"]) == 4, "Missing verification worlds")
                forecasts += 8
                reason = "confirmed" if margin(a["matched"]) >= cfg["screen"] else "weak"
    require(
        a["reason"] == reason
        and a["work"].get("forecasts", 0) == forecasts
        and len(outcomes) == (cfg["worlds"] if reason == "confirmed" else 0),
        "Gate or budget changed",
    )
    if not outcomes:
        return
    plan = candidates[a["selected"]]
    same = plan["first"] == a["standard"]
    boss = row["case"]["stage"] in report.ACT3
    steps = 0
    replayed = None
    for i, group in enumerate(outcomes):
        second = group["second"]
        require(
            (
                not second
                and not group["applied"]
                or set(second) == {"sample", "choice"}
                and all(type(v) is int and v >= 0 for v in second.values())
                and second["choice"] == (plan["second"] if group["applied"] else second["sample"])
            ),
            "The second action did not match the recorded decision",
        )
        require(
            type(group["applied"]) is bool
            and (
                second.get("choice") != second.get("sample") or group["opening"] == group["result"]
            )
            and (not same or group["opening"] == group["standard"]),
            "Broken fallback or shared arm",
        )
        if group["applied"] and replayed is None:
            replayed = i
        for arm in ("standard", "opening", "result"):
            v = group[arm]
            require(type(v["capped"]) is bool and 0 < v["steps"] <= 1024, "Invalid continuation")
            if not v["capped"]:
                require(
                    type(v["alive"]) is bool
                    and (type(v["won"]) is bool if boss else v["won"] is None)
                    and (not v["won"] or v["alive"])
                    and 0 <= v["hp"]
                    and (v["alive"] or v["hp"] == 0)
                    and v["used"] >= 0,
                    "Invalid terminal label",
                )
            if arm != "opening" or not same:
                steps += v["steps"]
    require(
        a["work"]["continuations"] == (2 if same else 3) * cfg["worlds"]
        and a["work"]["continuation_steps"] == steps,
        "Inconsistent simulation count",
    )
    expected = (
        0
        if replayed is None
        else (1 + outcomes[replayed]["result"]["steps"] + outcomes[replayed]["opening"]["steps"])
    )
    require(
        a["replayed"] == replayed and a["work"].get("verification_steps", 0) == expected,
        "Missing match and fallback verification",
    )


def sessions(paths, pin, size):
    """Verify that resource deferrals resume in order without losing or replacing a row."""
    cursor = 0
    result = []
    for path in sorted(paths):
        data = json.loads(path.read_bytes())
        stats = data["usage"]
        require(
            data["pin"] == pin
            and data["start"] == cursor <= data["count"] <= size
            and data["outcome"] != "error"
            and (not result or result[-1]["outcome"] != "complete"),
            "Overlapping or failed session",
        )
        require(
            stats["samples"] >= 0
            and all(isfinite(x) and x >= 0 for x in stats["min_free_gib"])
            and (
                data["count"] == cursor
                or (
                    stats["samples"] > 0
                    and stats["peak_private_mib"] > 0
                    and stats["peak_working_set_sum_mib"] > 0
                    and len(stats["min_free_gib"]) == 3
                )
            ),
            "Missing memory observations",
        )
        result.append(dict(data, receipt_sha=panel.base.t.digest(path)))
        cursor = data["count"]
    require(
        result and cursor == size and result[-1]["outcome"] == "complete", "No completed session"
    )
    return result


def load():
    cfg = json.loads((panel.LAB / "protocol.json").read_bytes())
    require(
        cfg
        == panel.manifest(
            cfg["reservation"],
            cfg["cutoff"],
            cfg["workers"],
            trace=cfg.get("trace", {}).get("folder"),
        ),
        "Pilot protocol changed",
    )
    n = cfg["size"]
    pin = panel.base.checksum(cfg)
    receipts = []
    if "trace" in cfg:
        require(
            json.loads((panel.LAB / "complete.json").read_bytes()) == dict(pin=pin, size=n),
            "Missing final binding check",
        )
        receipts = sessions(panel.LAB.glob("session-*.json"), pin, n)
    require(
        {p.name for p in panel.LAB.glob("case-*.z")} == {panel.out(i).name for i in range(n)}
        and not (panel.LAB / "active.lock").exists()
        and not (panel.LAB / "STOP").exists()
        and not any(panel.LAB.glob("*.partial")),
        "Unfinished pilot",
    )
    digest = hashlib.sha256()
    rows = []
    for i in range(n):
        path = panel.out(i)
        r = panel.q.read(path, pin)
        require(r["index"] == i, "Wrong position")
        check(r, panel.input_row(i, cfg), cfg)
        digest.update(bytes.fromhex(panel.base.t.digest(path)))
        rows.append(r)
    require(
        len({r["case"]["index"] for r in rows}) == n
        and Counter((r["case"]["panel"], r["case"]["stage"]) for r in rows)
        == Counter({(label, k): n // 8 for label in ("first", "second") for k in panel.q.STAGES}),
        "Unbalanced study",
    )
    return rows, dict(
        protocol=pin,
        count=n,
        ordered_results=digest.hexdigest(),
        model=cfg["model"],
        capture=cfg["capture"],
        binding=cfg["binding"],
        diagnostic=cfg.get("trace"),
        sessions=receipts,
        runtime=cfg["runtime"],
        report_sha=panel.base.t.digest(Path(__file__)),
    )


def effect(rows, ref, metric):
    from pimc_boss_report import exact_p

    pos = neg = 0
    diffs = []
    for r in rows:
        worlds = r["rows"]
        if not worlds:
            diffs.append(0.0)
            continue
        if any(s[k][metric] is None for s in worlds for k in (ref, "result")):
            return dict(estimate=None)
        delta = [float(s["result"][metric]) - float(s[ref][metric]) for s in worlds]
        diffs.append(fmean(delta))
        pos += sum(d > 0 for d in delta)
        neg += sum(d < 0 for d in delta)
    scale = 100.0 if metric in ("won", "alive") else 1.0
    estimate = report.interval([d * scale for d in diffs], report.stratified(rows))
    higher = sum(d > 0 for d in diffs)
    lower = sum(d < 0 for d in diffs)
    return dict(
        estimate=estimate,
        higher=pos,
        lower=neg,
        higher_positions=higher,
        lower_positions=lower,
        position_sign_p=exact_p(higher, lower),
    )


def successes(worlds, metric):
    """Keep unknown endpoints out of win and survival counts."""
    return {
        key: (
            sum(z[key][metric] is True for z in worlds)
            if all(not z[key]["capped"] for z in worlds)
            else None
        )
        for key in ("standard", "opening", "result")
    }


def rejection_counts(rows, screen):
    """Explain a failed gate without using or re-selecting on terminal outcomes."""
    counts = Counter()
    for row in rows:
        audit = row["audit"]
        counts["candidate_pairs"] += len(audit["candidates"])
        if "matched" not in audit:
            continue
        counts["confirmed_or_weak"] += 1
        if audit["reason"] == "weak":
            avg = fmean(audit["matched"])
            if avg <= 0:
                counts["no_positive_mean"] += 1
            elif avg < screen:
                counts["small_positive_mean"] += 1
            else:
                counts["failed_after_error_deduction"] += 1
    return counts


def describe(rows):
    boss = all(r["case"]["stage"] in report.ACT3 for r in rows)
    fields = ("alive", "hp", "used", "won") if boss else ("alive", "hp", "used")
    available = sum(bool(r["audit"]["candidates"]) for r in rows)
    selected = [r for r in rows if r["rows"]]
    outcomes = [z for r in selected for z in r["rows"]]
    primary = "won" if boss else "alive"
    changes = sum(
        r["audit"]["candidates"][r["audit"]["selected"]]["first"] != r["audit"]["standard"]
        for r in selected
    )
    return dict(
        positions=len(rows),
        available=available,
        selected=len(selected),
        different_openings=changes,
        worlds=len(outcomes),
        primary=primary,
        successes_on_confirmed=successes(outcomes, primary),
        applied=sum(z["applied"] for z in outcomes),
        changed_second=sum(
            z["second"].get("sample") != z["second"].get("choice") for z in outcomes
        ),
        rechecked_plans=sum(r["audit"]["replayed"] is not None for r in selected),
        fallbacks=sum(not z["applied"] for z in outcomes),
        censored_pairs=sum(
            any(z[k]["capped"] for k in ("result", "opening", "standard")) for z in outcomes
        ),
        gate=Counter(r["audit"]["reason"] for r in rows),
        vs_standard={k: effect(rows, "standard", k) for k in fields},
        vs_opening_only={k: effect(rows, "opening", k) for k in fields},
    )


def decision(groups):
    a, b = groups["act2"], groups["act3"]

    def rate(key):
        return a[key] + b[key]

    if rate("censored_pairs"):
        return "hold_censored"
    if rate("available") < 0.25 * rate("positions") or rate("selected") < 0.05 * rate("positions"):
        return "retain_insufficient_coverage"
    if rate("applied") < 0.90 * rate("worlds"):
        return "retain_mismatch"
    if any(v["vs_standard"][k]["estimate"][2] < 0 for v, k in ((a, "alive"), (b, "won"))):
        return "retain_adverse_interval"
    return "feasible_for_independent_validation"


def summary():
    rows, pins = load()
    from pimc_quality_eval import margin
    from pimc_public_sequence import GAIN

    groups = {
        name: describe([r for r in rows if r["case"]["stage"] in stages])
        for name, stages in (("act2", report.ACT2), ("act3", report.ACT3))
    }
    for stage in panel.q.STAGES:
        groups[stage] = describe([r for r in rows if r["case"]["stage"] == stage])
    work, failures = Counter(), Counter()
    for r in rows:
        work.update(r["audit"]["work"])
        failures.update(r["audit"]["failures"])
    plans = []
    for r in rows:
        if not r["rows"]:
            continue
        a = r["audit"]
        p = a["candidates"][a["selected"]]
        main = "won" if r["case"]["stage"] in report.ACT3 else "alive"
        uncensored = all(not z[k]["capped"] for z in r["rows"] for k in ("result", "standard"))
        change = (
            sum(int(z["result"][main]) - int(z["standard"][main]) for z in r["rows"])
            if uncensored
            else None
        )
        plans.append(
            dict(
                index=r["index"],
                panel=r["case"]["panel"],
                stage=r["case"]["stage"],
                cards=p["cards"],
                changed_opening=p["first"] != a["standard"],
                pilot=fmean(p["pilot"]),
                confirmation=fmean(a["matched"]),
                confirmation_margin=margin(a["matched"]),
                successes=successes(r["rows"], main),
                applied=sum(z["applied"] for z in r["rows"]),
                changed_second=sum(
                    z["second"].get("sample") != z["second"].get("choice") for z in r["rows"]
                ),
                net_outcomes=change,
                net_vs_opening=(
                    sum(int(z["result"][main]) - int(z["opening"][main]) for z in r["rows"])
                    if uncensored and not any(z["opening"]["capped"] for z in r["rows"])
                    else None
                ),
            )
        )
    return dict(
        id="PIMC-04",
        pins=pins,
        screen=decision(groups),
        groups=groups,
        proposal_audit=rejection_counts(rows, GAIN),
        work=work,
        opening_failures=failures,
        plans=plans,
        method="Conditional line minus reference per sampled position. Percentage points for survival "
        "and wins. Paired 95% resampling within panel and stage. Unchanged positions contribute "
        "exactly zero. Worlds are new. Positions overlap PIMC-02. Sparse intervals are descriptive.",
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(summary(), indent=2, allow_nan=False))
