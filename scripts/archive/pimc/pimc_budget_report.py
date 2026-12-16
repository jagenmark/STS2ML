"""Audit and summarize complete paired PIMC cohorts. No games, weights or GPU jobs."""

import argparse
import hashlib
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/silent_online/public_ppo"))
from pimc_paired_budget import choose_order, compare


VARIANTS = ("default", "early", "act2")
ARMS = ("policy", *VARIANTS)
STAGES = ("act2_elite", "act2_boss", "act3_elite", "act3_boss1", "act3_boss2")
DEFAULT = [[4, 2], [2, 4]]
ACT2 = [[8, 1], [4, 1], [2, 2]]
OPTIONS = {"commit_smith": True}
DRAWS = 8192


def require(condition, message):
    if not condition:
        raise ValueError(message)


def duration(value, *, zero=False):
    return type(value) in (float, int) and math.isfinite(value) and (value >= 0 if zero else value > 0)


def count(value):
    return type(value) is int and value >= 0


def check_root(root, arm):
    audit = root["audit"]
    act, floor, room = root["fight"]
    stage = root["stage"]
    require(count(act) and act in (2, 3) and count(floor) and room in ("Elite", "Boss"), "Invalid fight")
    valid = ("act3_boss1", "act3_boss2") if (act, room) == (3, "Boss") else ("other",)
    require(stage in valid and (audit["act"], audit["room"], audit["stage"], audit["variant"])
            == (act, room, stage, arm), "Wrong search stage or arm")
    require(re.fullmatch(r"[a-f0-9]{64}", root["digest"]) and count(root["step"])
            and count(root["choice"]) and count(root["baseline"]), "Invalid root identity")
    require(all(audit[key] == root[key] for key in ("digest", "baseline", "choice", "reason")),
            "Search audit does not match the recorded decision")
    changed = root["choice"] != root["baseline"]
    require(root["switch"] is changed and (root["reason"] == "switch") == changed
            and root["reason"] in ("switch", "early_baseline", "insufficient_gain", "baseline_best"),
            "Inconsistent search switch")
    cheap = arm == "act2" and act == 2
    early = arm == "early" and stage != "act3_boss2"
    stopped = root["reason"] == "early_baseline"
    require(audit["schedule"] == (ACT2 if cheap else DEFAULT)
            and audit["close_gap"] == (0. if cheap else .02)
            and audit["stop_gain"] == (.001 if early else None)
            and audit["stopped"] is stopped and (not stopped or early), "Wrong budget routing")
    valid_worlds = (4,) if cheap else (2, 6) if stopped else (6, 10)
    worlds, trees, steps = (audit[k] for k in ("worlds", "trees", "steps"))
    require(all(count(x) for x in (worlds, trees, steps)) and worlds in valid_worlds
            and steps >= trees >= 2 * worlds, "Invalid search work counts")
    require(duration(root["ms"]) and duration(audit["cpu_seconds"], zero=True), "Invalid root timing")


def check_row(row, expected_order=None):
    index = row["index"]
    require(count(index) and set(row["arms"]) == set(ARMS), "Wrong index or arms")
    require(sorted(row["order"]) == sorted(VARIANTS)
            and (expected_order is None or tuple(row["order"]) == expected_order), "Wrong order")
    require(isinstance(row["retries"], list), "Missing retry audit")
    first = []
    for name in ARMS:
        arm = row["arms"][name]
        receipt, roots = arm["receipt"], arm["roots"]
        require(receipt["seed"] == f"TIME1129_EVAL_{index:07d}", "Receipt seed mismatch")
        require(receipt["status"] in ("terminal", "step_limit")
                and (receipt["status"] != "step_limit" or not receipt["win"])
                and all(type(receipt[k]) is bool for k in ("win", "a2", "reached_a3_boss", "act3_boss1_clear"))
                and count(receipt["floor"]) and count(receipt["steps"]), "Invalid episode receipt")
        require(isinstance(arm["skipped"], dict) and all(count(v) for v in arm["skipped"].values()),
                "Invalid skip counts")
        require(isinstance(roots, list) and len(roots) <= (0 if name == "policy" else 3), "Unexpected roots")
        previous = -1
        for root in roots:
            check_root(root, name)
            require(previous < root["step"] < receipt["steps"], "Nonchronological roots")
            previous = root["step"]
        if name != "policy":
            first.append(tuple(roots[0][k] for k in ("digest", "step", "baseline", "stage", "fight"))
                         if roots else None)
        require(duration(arm["seconds"]) and duration(arm["cpu_seconds"], zero=True)
                and duration(arm["search_ms"], zero=True) and duration(arm["search_cpu_seconds"], zero=True),
                "Invalid arm timing")
        require(math.isclose(sum(r["ms"] for r in roots), arm["search_ms"], abs_tol=1e-6)
                and arm["search_ms"] <= arm["seconds"] * 1000 + 1e-6, "Inconsistent wall time")
        require(math.isclose(sum(r["audit"]["cpu_seconds"] for r in roots), arm["search_cpu_seconds"],
                             abs_tol=1e-6) and arm["search_cpu_seconds"] <= arm["cpu_seconds"] + 1e-6,
                "Inconsistent CPU time")
    require(first[0] == first[1] == first[2], "Unpaired first root")


def load_panel(folder):
    """Validate exact coverage and order in one cohort before any resampling."""
    folder = Path(folder)
    protocol = json.loads((folder / "protocol.json").read_bytes())
    first, n = protocol["first"], protocol["seeds"]
    require(count(first) and count(n) and n > 0 and protocol["policy_options"] == OPTIONS
            and protocol["policy_options"]["commit_smith"] is True, "Wrong cohort design")
    files = sorted(folder.glob("game-*.json"))
    require(len(files) == n, "Incomplete cohort or extra game files")
    by_index = {}
    def digest(obj):
        body = json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
        return hashlib.sha256(body).hexdigest()
    pin = digest(protocol)
    for path in files:
        row = json.loads(path.read_bytes())
        if "source" in protocol or "checksum" in row or "protocol_sha" in row:
            require(row.get("protocol_sha") == pin and row.get("checksum") ==
                    digest({k: v for k, v in row.items() if k != "checksum"}), "Changed protocol or game")
        index = row["index"]
        require(count(index) and first <= index < first + n and index not in by_index
                and path.name in (f"game-{index}.json", f"game-{index:07d}.json"), "Unexpected game identity")
        check_row(row, choose_order(VARIANTS, index - first))
        by_index[index] = row
    return protocol, [by_index[i] for i in range(first, first + n)]


def per(total, number):
    return total / number if number else None


def root_totals(roots):
    n = len(roots)
    wall = sum(r["ms"] for r in roots)
    cpu = sum(r["audit"]["cpu_seconds"] for r in roots)
    steps = sum(r["audit"]["steps"] for r in roots)
    return dict(searches=n, switches=sum(r["switch"] for r in roots),
                stops=sum(r["audit"]["stopped"] for r in roots),
                trees=sum(r["audit"]["trees"] for r in roots), steps=steps, steps_per_search=per(steps, n),
                search_ms=wall, ms_per_search=per(wall, n), search_cpu_seconds=cpu,
                cpu_ms_per_search=per(cpu * 1000, n))


def stage_key(root):
    act, _, room = root["fight"]
    return root["stage"] if root["stage"] != "other" else f"act{act}_{room.lower()}"


def arm_totals(arms):
    roots = [r for arm in arms for r in arm["roots"]]
    skipped = Counter()
    for arm in arms:
        for reason, number in arm["skipped"].items():
            # Native error strings can carry private paths or observations.
            if reason not in ("no_map_checkpoint", "remembered_draw_order", "save_unavailable"):
                reason = "clone_error" if reason.startswith("clone:") else "other"
            skipped[reason] += number
    return dict(wins=sum(arm["receipt"]["win"] for arm in arms),
                caps=sum(arm["receipt"]["status"] == "step_limit" for arm in arms),
                skipped=dict(skipped), seconds_per_seed=sum(a["seconds"] for a in arms) / len(arms),
                cpu_seconds_per_seed=sum(a["cpu_seconds"] for a in arms) / len(arms),
                **root_totals(roots), act2=root_totals([r for r in roots if r["fight"][0] == 2]),
                stages={k: root_totals([r for r in roots if stage_key(r) == k]) for k in STAGES})


def cpu_intervals(rows, name, draws):
    """Use exactly the same paired seed draws as pimc_paired_budget.compare."""
    import numpy as np

    def values(arm):
        return arm["cpu_seconds"], arm["search_cpu_seconds"], len(arm["roots"])

    sample = np.array([[*values(row["arms"]["default"]), *values(row["arms"][name])] for row in rows])
    rng = np.random.default_rng(1285)
    blocks = [sample.sum(axis=0, keepdims=True)]
    for i in range(0, draws, 128):
        ids = rng.integers(len(rows), size=(min(128, draws-i), len(rows)))
        blocks.append(sample[ids].sum(axis=1))
    a, sa, na, b, sb, nb = np.concatenate(blocks).T

    def rates(num, den, scale):
        if not (den > 0).all():
            return None
        x = scale * (num / den - 1)
        return [float(x[0]), *np.quantile(x[1:], [.025, .975]).tolist()]

    return rates(b, a, 100), rates(sb * na, sa * nb, -100)


def screen(result, threshold):
    cost = result["search_saving_pct"]
    wall = result["episode_change_pct"]
    win = result["win_pp"]
    # An exact 8% reduction can round to 7.999999999999996 in the ratio.
    checks = dict(cost=cost is not None and cost[0] >= threshold - 1e-12 and cost[1] > 0,
                  win=win[1] > -.5, episode=wall[1] <= 0, safety=not result["review"])
    if all(checks.values()):
        verdict = "passes_screen"
    elif win[2] <= -.5 or wall[1] > 0 or (cost is not None and cost[2] < threshold - 1e-12):
        verdict = "reject"
    else:
        verdict = "inconclusive"
    return dict(min_saving_pct=threshold, checks=checks, verdict=verdict)


def paired(rows, name, arms, draws):
    control, candidate = arms["default"], arms[name]
    paired_result = compare(rows, "default", name, draws=draws)
    cpu, search_cpu = cpu_intervals(rows, name, draws)

    def points(field):
        return [x * 100 for x in paired_result[field]]

    saving = None
    if "relative_search_ms" in paired_result:
        estimate, low, high = points("relative_search_ms")
        saving = [-estimate, -high, -low]
    review = []
    if any(r["retries"] for r in rows):
        review.append("retried_games")
    if any(s["skipped"].get(key) for s in (control, candidate)
           for key in ("clone_error", "other", "save_unavailable", "no_map_checkpoint")):
        review.append("search_failures")
    if candidate["caps"] > control["caps"]:
        review.append("excess_step_limits")
    progress = {k + "_pp": points(k) for k in ("clear_act2", "act3_boss", "clear_first")}
    review.extend(k for k, bounds in progress.items() if bounds[2] < 0)
    first = [(r["arms"]["default"]["roots"][0], r["arms"][name]["roots"][0])
             for r in rows if r["arms"]["default"]["roots"]]
    result = dict(won_instead=paired_result["won_instead"], lost_instead=paired_result["lost_instead"],
                  win_pp=points("win"), conservative_win_pp=points("conservative_win_95"),
                  conservative_support=points("conservative_win_95")[0] > -.5,
                  **progress, episode_change_pct=points("relative_episode_seconds"),
                  cpu_change_pct=cpu, search_saving_pct=saving, search_cpu_saving_pct=search_cpu,
                  paired_first_roots=len(first),
                  first_choice_changes=sum(a["choice"] != b["choice"] for a, b in first),
                  act2_first_changes=sum(a["choice"] != b["choice"] and a["fight"][0] == 2 for a, b in first),
                  review=review)
    result["screen"] = screen(result, 15 if name == "early" else 8)
    if name == "act2":
        result["screen_15"] = screen(result, 15)
    return result


def summarize(rows, *, draws=DRAWS):
    """Pool disjoint cohorts after enforcing the local order with load_panel on each."""
    require(count(draws) and draws > 0 and len(rows) > 0, "Empty comparison")
    for row in rows:
        check_row(row)
    require(len({r["index"] for r in rows}) == len(rows), "Repeated seed across panels")
    arms = {name: arm_totals([r["arms"][name] for r in rows]) for name in ARMS}
    return dict(complete=True, seeds=len(rows), draws=draws, policy_options=OPTIONS,
                slot_counts={name: [sum(r["order"][i] == name for r in rows) for i in range(len(VARIANTS))]
                             for name in VARIANTS},
                retries=sum(len(r["retries"]) for r in rows),
                method="Paired games. Triples are estimate and 95% bootstrap limits. Positive savings lower cost. "
                       "Search costs use actual search counts. Episode costs include prefix reuse. "
                       "Positive episode or CPU change means higher cost. "
                       "The conservative win bounds are a separate check. Passing a screen does not authorize adoption.",
                arms=arms, vs_default={name: paired(rows, name, arms, draws) for name in ("early", "act2")})


def build_report(folder, *, draws=DRAWS):
    _, rows = load_panel(folder)
    return summarize(rows, draws=draws)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve(strict=True)
    report = build_report(folder)
    output = json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n"
    path = folder / "report.json"
    with tempfile.NamedTemporaryFile("w", dir=folder, encoding="utf-8", delete=False) as temp:
        temp.write(output)
    try:
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    print(json.dumps({k: report[k] for k in ("seeds", "retries", "vs_default")}, allow_nan=False))


if __name__ == "__main__":
    main()
