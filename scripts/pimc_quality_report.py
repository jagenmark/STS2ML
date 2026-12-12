"""Audit PIMC-02 data and summarize differences by independent game positions."""
import argparse
from collections import Counter
import hashlib
import json
from math import isclose, isfinite
import os
from pathlib import Path
from statistics import fmean
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pimc_quality as q

ARMS = ("sampled", "favorite", "standard", "locked", "deep", "adaptive", "win_head", "line",
        "terminal", "proposal")
ACT2 = ("act2_boss", "act2_elite")
ACT3 = ("act3_boss1", "act3_boss2")
DRAWS = 8192
require = q.require


def checked_worlds(row, n=32):
    moves = row["moves"]
    outcomes = row["outcomes"]
    require(set(moves) == set(ARMS) and set(outcomes) == set(moves.values()), "Missing or extraneous arm")
    boss = row["case"]["stage"] in ACT3
    for name, group in outcomes.items():
        require(len(group) == n, "Incomplete world pairs")
        for r in group:
            require(type(r["steps"]) is int and len(name.split(",")) <= r["steps"] <= 1024
                    and type(r["capped"]) is bool, "Invalid continuation")
            if r["alive"] is None:
                require(r["capped"] and r["hp"] is r["used"] is r["left"] is None, "Missing fight result")
            else:
                require(type(r["alive"]) is bool and type(r["hp"]) is int
                        and 0 <= r["hp"] and (r["alive"] or r["hp"] == 0)
                        and 0 < r["fight_steps"] <= r["steps"]
                        and all(type(r[k]) is int and r[k] >= 0 for k in ("used", "left")), "Invalid end of fight")
            if boss and not r["capped"]:
                require(type(r["won"]) is bool and (not r["won"] or r["alive"]), "Missing boss outcome")
            else:
                require(r["won"] is None, "Run label unavailable")
    return sum(r["capped"] for group in outcomes.values() for r in group)


def audit(job, row):
    from expert_search import confirm
    from pimc_quality_eval import margin

    a, d = row["moves"], row["audit"]
    require(job["case"] == row["case"] and job["seed"] == f'TIME1129_EVAL_{job["case"]["index"]:07d}',
            "Case or seed changed")
    checked_worlds(row)
    p = confirm(job["rounds"][:2], job["baseline"], .005)
    require(p == d["verify"], "Unreproducible confirmation")
    original, winner = str(job["baseline"]), str(p["winner"])
    require(a["sampled"] == original and a["proposal"] == winner and a["standard"] == str(job["standard"])
            and a["favorite"] == str(int(np.argmax(job["probabilities"]))), "Wrong reference")
    require(original != winner and 0 <= d["aux_max_error"] <= .0005, "Auxiliary input mismatch")
    require(d["kinds"] == [job["actions"][int(x)][0] for x in (original, winner)]
            and row["top_p"] == max(job["probabilities"])
            and row["sampled_p"] == job["probabilities"][job["baseline"]], "Action metadata changed")
    estimates = d["estimates"]
    for k in (original, winner):
        require(len(estimates[k]) == 4 and all(0. <= x <= 1. for x in estimates[k]), "Invalid win estimates")
    require(all(isclose(b-x, diff, abs_tol=1e-8) for b, x, diff in zip(
        estimates[winner], estimates[original], d["win"], strict=True)), "Unpaired win output")
    strength = p["screen"] >= .005
    locked = winner if p["reason"] == "confirmed" else original
    deep = winner if strength and margin(d["deep"]) >= .005 else original
    head = winner if strength and margin(d["win"]) >= .00125 else original
    require(len(d["deep"]) == 4 and all(map(isfinite, d["deep"]))
            and a["locked"] == locked and a["deep"] == deep and a["win_head"] == head,
            "Frozen gates changed")
    risky = row["case"]["stage"] in ACT3 or "use_potion" in [job["actions"][int(x)][0] for x in (original,winner)]
    require(d["risky"] == risky and a["adaptive"] == (deep if risky else locked), "Wrong adaptive routing")
    line = d.get("line")
    pair = locked
    if line:
        require(len(line["plan"]) == 2 and line["plan"][0] != job["baseline"]
                and len(line["matched"]) == 4 and isfinite(line["screen"])
                and all(map(isfinite, line["matched"])), "Invalid line proof")
    if line and line["screen"] >= .005 and margin(line["matched"]) > max(
            .005, p["margin"] if locked == winner else 0.):
        pair = ",".join(map(str, line["plan"]))
    require(a["line"] == pair, "Wrong sequence")
    terminal = locked
    if row["case"]["stage"] in ACT3 and strength:
        scores = d["terminal"]
        require(len(scores) + row["work"].get("terminal_capped_pairs", 0) == 8
                and all(x in (-1, 0, 1) for x in scores), "Missing independent terminal comparison")
        terminal = winner if len(scores) == 8 and margin(scores) > 0 else original
    require(a["terminal"] == terminal, "Wrong terminal gate")
    # Standard halving can retain two challengers plus the baseline.
    # In that case the winner on later worlds may differ from the pilot.
    gate = job["gate"]
    contender = gate["challenger"]
    require(contender != job["baseline"] and contender in job["rounds"][1]["candidates"]
            and contender in job["rounds"][-1]["candidates"], "Missing finalist")
    diffs = []
    for rd in job["rounds"]:
        if rd["extra_turns"]:
            diffs.clear()
        diffs.extend(rd["paired_deltas"][str(contender)])
    require(isclose(fmean(diffs), gate["paired_mean_gain"], abs_tol=1e-10)
            and job["standard"] == (contender if gate["paired_mean_gain"] >= .005 else job["baseline"]),
            "Standard search decision mismatch")


def load():
    q.base.initialize()
    import pimc_quality_eval as study
    capture = json.loads((q.LAB / "capture.json").read_bytes())
    score = json.loads((q.LAB / "score.json").read_bytes())
    capture_pin = q.base.checksum(capture)
    score_pin = q.base.checksum(score)
    require(len(score["files"]) == 256 and capture["salt"] == q.SALT
            and score["source"] == capture_pin and capture["collector"] == q.base.t.digest(Path(q.__file__))
            and capture["archive"] == q.base.t.digest(q.ARCHIVE)
            and capture["model"] == q.base.MODEL_SHA and capture["host"] == q.base.t.PINS
            and score["comparison"] == q.base.t.digest(Path(study.__file__)) and score["settings"] == study.settings(),
            "Experiment identity changed")
    require(capture["cases"] == q.select(), "Selected cases differ from registered source")
    for kind in ("capture", "score"):
        require({x.name for x in (q.LAB/kind).glob("*.z")} ==
                {q.outfile(kind, i).name for i in range(256)}, "Require both complete panels")
    rows = []
    ordered = hashlib.sha256()
    for i, case in enumerate(capture["cases"]):
        path = q.outfile("score", i)
        row = q.read(path, score_pin)
        source = q.outfile("capture", i)
        require(row["case"] == case and row["input_sha"] == score["files"][i] == q.base.t.digest(source),
                "Paired result attached to wrong root")
        job = q.read(source, capture_pin)
        audit(job, row)
        row["standard_kind"] = job["actions"][job["standard"]][0]
        row["reselected"] = job["gate"]["challenger"] != row["audit"]["verify"]["winner"]
        ordered.update(bytes.fromhex(q.base.t.digest(path)))
        rows.append(row)
    return rows, dict(capture=capture_pin, score=score_pin, results=ordered.hexdigest(),
                      model=capture["model"], runtime=capture["host"])


def values(row, arm, metric):
    return [r[metric] for r in row["outcomes"][row["moves"][arm]]]


def stratified(rows, draws=DRAWS):
    """Resample positions, retaining all paired worlds, stratified by source panel and encounter stage."""
    rng = np.random.default_rng(22016)
    labels = [(r["case"]["panel"], r["case"]["stage"]) for r in rows]
    weights = np.zeros((draws, len(rows)), np.float64)
    for key in sorted(set(labels)):
        ids = [i for i, k in enumerate(labels) if k == key]
        weights[:, ids] = rng.multinomial(len(ids), [1./len(ids)]*len(ids), size=draws)
    return weights / len(rows)


def interval(delta, weights):
    v = np.asarray(delta, np.float64)
    if not np.isfinite(v).all():
        return None
    return [float(v.mean()), *np.quantile(weights @ v, [.025, .975]).tolist()]


def contrast(rows, arm, ref, metric, weights):
    """Equal weight per root. Unresolved binary outcomes also have worst-case bounds."""
    delta = []
    plus = minus = missing = 0
    low = high = 0.
    binary = metric in ("alive", "won")
    scale = 100 if binary else 1
    for row in rows:
        a, b = values(row, arm, metric), values(row, ref, metric)
        observed = []
        same = row["moves"][arm] == row["moves"][ref]
        for x, y in zip(a, b, strict=True):
            if x is None or y is None:
                missing += 1
                if not same and binary:
                    low += (int(x or 0) - (1 if y is None else int(y))) / len(a)
                    high += ((1 if x is None else int(x)) - int(y or 0)) / len(a)
                if same:
                    observed.append(0.)
                continue
            d = float(x) - float(y)
            plus += d > 0
            minus += d < 0
            low += d / len(a)
            high += d / len(a)
            observed.append(d)
        delta.append(scale*fmean(observed) if observed else np.nan)
    r = dict(estimate=interval(delta, weights))
    if binary:
        r.update(gained=plus, lost=minus, better_roots=sum(x > 0 for x in delta),
                 worse_roots=sum(x < 0 for x in delta))
    if missing:
        r["censored_pairs"] = missing
        if binary:
            r["bounds_pp"] = [100*x/len(rows) for x in (low, high)]
    return r


def group(rows, *, detail=False, draws=DRAWS):
    weights = stratified(rows, draws)
    bosses = all(r["case"]["stage"] in ACT3 for r in rows)
    primary = "won" if bosses else "alive"
    fields = ["alive", "hp", "used"] + (["won"] if bosses else [])
    result = {}
    for arm in ARMS:
        item = dict(changes=sum(r["moves"][arm] != r["moves"]["standard"] for r in rows),
                    overrides=sum(r["moves"][arm] != r["moves"]["sampled"] for r in rows))
        item["vs_standard"] = {m: contrast(rows, arm, "standard", m, weights)
                               for m in (fields if detail else [primary])}
        item["vs_sampled"] = contrast(rows, arm, "sampled", primary, weights)
        for key in fields:
            root_values = [[x for x in values(r, arm, key) if x is not None] for r in rows]
            item[key] = fmean(fmean(v) for v in root_values) if all(root_values) else None
        result[arm] = item
    return dict(positions=len(rows), metric=primary, arms=result)


def policy_disagreements(rows, metric):
    groups = {}
    for r in rows:
        m = r["moves"]
        key = ("unchanged" if m["sampled"] == m["standard"] else
               "to_favorite" if m["standard"] == m["favorite"] else
               "away_from_favorite" if m["sampled"] == m["favorite"] else "neither_favorite")
        groups.setdefault(key, []).append(r)
    return {k: dict(n=len(items), effect=contrast(items, "standard", "sampled", metric, stratified(items)))
            for k,items in groups.items()}


def diagnose(rows, metric):
    """Descriptive slices only. No gate or fitted threshold uses these outcomes."""
    def switched(r, arm):
        return r["moves"][arm] != r["moves"]["sampled"]

    def subgroup(members, arm):
        if not members:
            return dict(n=0)
        early = [r["audit"]["verify"] for r in members]
        fields = ["alive", "hp", "used", "left"] + (["won"] if metric == "won" else [])
        identical = sum(all(values(r, arm, k) == values(r, "sampled", k) for k in fields)
                        for r in members)
        weights = stratified(members)
        result = dict(n=len(members), arm=arm, identical=identical,
                      effect=contrast(members, arm, "sampled", metric, weights),
                      other_deltas={m: contrast(members, arm, "sampled", m, weights)["estimate"]
                                    for m in fields if m != metric})
        if arm == "proposal":
            result.update(pilot=fmean(x["screen"] for x in early), independent=fmean(x["gain"] for x in early))
        return result

    subsets = dict(all_proposals=rows, passed_screen=[r for r in rows if r["audit"]["verify"]["screen"] >= .005])
    for r in rows:
        a = switched(r, "standard")
        b = switched(r, "locked")
        if r["reselected"]:
            subsets.setdefault("different_finalist", []).append(r)
        if a and b:
            subsets.setdefault("both_same" if r["moves"]["standard"] == r["moves"]["locked"]
                               else "both_different", []).append(r)
        elif a or b:
            subsets.setdefault("standard_only" if a else "locked_only", []).append(r)
        if a:
            original, new = r["audit"]["kinds"][0], r["standard_kind"]
            kind = ("replace_potion" if original == new == "use_potion" else
                    "play_potion" if new == "use_potion" else
                    "delay_potion" if original == "use_potion" else "no_potion")
            subsets.setdefault(kind, []).append(r)
            subsets.setdefault("standard_all", []).append(r)
    return {k: subgroup(items, "proposal" if k in ("all_proposals", "passed_screen") else
                        "locked" if k == "locked_only" else "standard") for k, items in subsets.items()}


def head_diagnostic(rows):
    """Four greedy leaf forecasts versus 32 sampled terminal outcomes for each opening move."""
    bins = {str(i): [] for i in range(5)}
    sign = {k: Counter() for k in ("two", "four", "win")}
    for row in rows:
        a, b = [row["moves"][k] for k in ("sampled", "proposal")]
        d = row["audit"]
        actual = []
        for plan in (a,b):
            wins = [o["won"] for o in row["outcomes"][plan]]
            if None in wins:
                break
            pred = fmean(d["estimates"][plan])
            actual.append(fmean(wins))
            bins[str(min(int(pred * 5), 4))].append((pred, actual[-1]))
        if len(actual) == 2:
            delta = actual[1]-actual[0]
            for k, gain in (("two", d["verify"]["gain"]), ("four", fmean(d["deep"])), ("win", fmean(d["win"]))):
                sign[k]["tied_outcome" if delta == 0 else "tied_estimate" if gain == 0 else
                        "correct" if gain*delta > 0 else "incorrect"] += 1
    return dict(fifths={k: dict(plans=len(z), forecast=fmean(x for x,_ in z), observed=fmean(y for _,y in z))
                        for k,z in bins.items() if z}, direction=sign)


def summary(rows, pins):
    require(len(rows) == len({r["case"]["index"] for r in rows}) == 256, "Require 256 distinct games")
    require(Counter((r["case"]["panel"],r["case"]["stage"]) for r in rows) ==
            Counter({(name,stage):32 for name in ("first","second") for stage in q.STAGES}), "Unbalanced study")
    capped = sum(checked_worlds(r) for r in rows)
    results, diagnoses, replications, attribution = {}, {}, {}, {}
    for label, stages in (("act2", ACT2), ("act3", ACT3)):
        subset = [r for r in rows if r["case"]["stage"] in stages]
        results[label] = group(subset, detail=True)
        diagnoses[label] = policy_disagreements(subset, results[label]["metric"])
        attribution[label] = diagnose(subset, results[label]["metric"])
        for name in ("first", "second"):
            part = [r for r in subset if r["case"]["panel"] == name]
            replications[name+"_"+label] = {k: contrast(part, k, "standard", results[label]["metric"],
                                                     stratified(part)) for k in ("locked","sampled","favorite")}
    for stage in q.STAGES:
        results[stage] = group([r for r in rows if r["case"]["stage"] == stage])
    work = Counter()
    for row in rows:
        work.update(row["work"])
    screening = dict(Counter(r["audit"]["verify"]["reason"] for r in rows))
    act3 = [r for r in rows if r["case"]["stage"] in ACT3]
    primary = results["act3"]["arms"]["locked"]["vs_standard"]["won"]["estimate"]
    survival = results["act2"]["arms"]["locked"]["vs_standard"]["alive"]["estimate"]
    positive = not capped and primary and survival and primary[1] > 0 and survival[2] >= 0
    return dict(id="PIMC-02", pins=pins, positions=len(rows), holdout_worlds_per_position=32,
                continuations=sum(len(group) for r in rows for group in r["outcomes"].values()),
                continuation_steps=sum(g["steps"] for r in rows for group in r["outcomes"].values() for g in group),
                capped=capped, work=dict(work), gate=screening, line_available=sum("line" in r["audit"] for r in rows),
                line_selected=sum("," in r["moves"]["line"] for r in rows),
                max_aux_check=max(r["audit"]["aux_max_error"] for r in rows),
                screen="consider_new_game_trial" if positive else "retain_control",
                method="Binary deltas are percentage points. Other deltas are natural units. Estimate, 2.5th and "
                       "97.5th percentiles over 8192 paired position resamples by panel and stage. "
                       "The balanced sample is conditional on reaching a searched position.",
                groups=results, by_panel=replications, standard_overrides=diagnoses,
                proposal_diagnostics=attribution, act3_win_output=head_diagnostic(act3))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(summary(*load()), indent=2, allow_nan=False))
