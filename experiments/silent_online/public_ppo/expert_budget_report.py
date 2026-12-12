"""Paired teacher comparisons, with the original game as the resampling unit."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from expert_budget import SCHEDULES, VARIANTS, DEPTHS, CONFIRM, TEACHER_CONFIRM, DEEP_TURNS, HOLDOUT
from expert_search import DEFAULT_PROPOSAL, WIDER_PROPOSAL
from expert_stream import canonical, decode_target, read_slot
from policy_pilot import MAIN, digest, read, write


def contrast(row, old, new, n):
    if old == new:
        return dict(saved=0, lost=0, hp=0, potions=0)
    controls, trials = [row["outcomes"][str(k)] for k in (old, new)]
    if not len(controls) == len(trials) == n:
        raise ValueError("Both actions must have every holdout result")
    delta = Counter()
    for a, b in zip(controls, trials, strict=True):
        delta["saved"] += int(a["dead"] and not b["dead"])
        delta["lost"] += int(b["dead"] and not a["dead"])
        delta["hp"] += b["hp"] - a["hp"]
        delta["potions"] += b["used"] - a["used"]
    return dict(delta)


def clustered(rows, worlds, *, samples=20000):
    """Estimate per eligible position, including unchanged moves. Resample whole runs."""
    owners = sorted({r["owner"] for r in rows})
    groups = {name: i for i, name in enumerate(owners)}
    group = np.zeros((len(groups), 4))
    total = Counter()
    for r in rows:
        group[groups[r["owner"]]] += (worlds, r["saved"] - r["lost"], r["hp"], r["potions"])
        total.update({k: r[k] for k in ("saved", "lost", "hp", "potions")})
    if not owners:
        raise ValueError("No complete eligible roots")
    rng = np.random.default_rng(18583)
    boot = np.empty((samples, 3))
    for i in range(0, samples, 500):
        n = min(samples - i, 500)
        batch = group[rng.integers(len(group), size=(n, len(group)))].sum(1)
        boot[i:i+n] = batch[:, 1:] / batch[:, :1]
    result = dict(owners=len(owners), roots=len(rows), totals=dict(total))
    for i, key in enumerate(("survival", "hp", "potions")):
        result[key] = dict(mean=float(group[:, i+1].sum() / group[:, 0].sum()),
                           bootstrap95=np.quantile(boot[:, i], [.025, .975]).tolist())
    return result


def compare(rows, name, reference, n):
    diffs = []
    for r in rows:
        left = r["top"] if not reference else r["choices"][reference]["action"]
        right = r["choices"][name]["action"]
        diffs.append(dict(owner=r["owner"], changed=left != right, **contrast(r, left, right, n)))
    return dict(changed=sum(r["changed"] for r in diffs), **clustered(diffs, n))


def verify(row, worlds, schedules=SCHEDULES):
    choices, top = row["choices"], row["top"]
    if set(choices) != set(schedules):
        raise ValueError("Incomplete budget comparison")
    if schedules in (VARIANTS, DEPTHS):
        p = row["probabilities"]
        if (len(p) != row["moves"] or not np.isclose(sum(p), 1.) or min(p) < 0
                or int(np.argmax(p)) != top):
            raise ValueError("Invalid public policy")
        rank = sorted(range(len(p)), key=lambda a: -p[a])
        for key, plan in choices.items():
            width = 4 if row["stage"] == "act3_boss2" else schedules[key][0][0]
            picks = plan["proposed"]
            ref = choices["variants8"]["proposed"] if key.startswith("variants") else rank
            if (not picks or picks[0] != top or picks != ref[:width] or plan["candidate"] not in picks
                    or len(picks) != len(set(picks)) or len(picks) != min(len(rank), width)
                    or not set(picks).issubset(rank)):
                raise ValueError("Changed public shortlist")
    if schedules == DEPTHS:
        short, deep, both = (choices[k] for k in ("six", "deep", "both"))
        for field in ("candidate", "screen", "proposed"):
            if short.get(field) != deep.get(field) or short.get(field) != both.get(field):
                raise ValueError("A horizon changed the frozen proposal")
        if row["stage"] != "act3_boss2":
            expected = short.copy()
            if short["reason"] == "confirmed":
                expected.update(deep)
                expected["jobs"] += 8
                width = len(short["proposed"])
                if (short["jobs"] != width + 8 or deep["jobs"] != width + 8
                        or both["steps"] < max(short["steps"], deep["steps"]) + 8
                        or both["steps"] > short["steps"] + deep["steps"] - width):
                    raise ValueError("Inconsistent two-horizon cost")
                expected["steps"] = both["steps"]
            if both != expected:
                raise ValueError("Inconsistent two-horizon decision")
    arms = {top}
    for opt in choices.values():
        a = opt["action"]
        if (not 0 <= a < row["moves"] or (a != top) != (opt["reason"] == "confirmed")
                or (a != top and (opt["margin"] < .005 or opt["screen"] < .005 or opt["candidate"] != a))
                or opt["steps"] < opt["jobs"] or opt["jobs"] < 2):
            raise ValueError("Inconsistent action or search cost")
        if row["stage"] == "act3_boss2" and opt != choices["standard"]:
            raise ValueError("Final boss budget changed")
        arms.add(a)
    for k in arms:
        if len(arms) == 1:
            break
        scores = row["outcomes"][str(k)]
        if (len(scores) != worlds or any(type(r["dead"]) is not bool or type(r["censored"]) is not bool
                                        or min(r["hp"], r["used"]) < 0
                                        or (r["dead"] and r["hp"] != 0) for r in scores)):
            raise ValueError("Invalid holdout outcomes")


def check_common(study, reference, *, first_pass=False):
    """Compare only shared schedules. Different proposals add different holdout actions."""
    earlier, later = [read(d / "manifest.json") for d in (reference, study)]
    fixed = ("budget", "sha", "worlds", "holdout", "files", "sources")
    if first_pass:
        if (canonical(earlier["schedules"]) != canonical(VARIANTS)
                or canonical(later["schedules"]) != canonical(DEPTHS)
                or earlier["confirm"] != list(CONFIRM) or later["confirm"] != list(TEACHER_CONFIRM)):
            raise ValueError("Compare the candidate study to the depth study, in that order")
        fixed += ("actor", "runtime")
    else:
        fixed += ("confirm",)
    if any(earlier[key] != later[key] for key in fixed):
        raise ValueError("Reference must use the same positions, policy and worlds")
    shared = sorted(set(earlier["schedules"]) & set(later["schedules"]))
    if not shared or any(earlier["schedules"][k] != later["schedules"][k] for k in shared):
        raise ValueError("No matching search schedules")
    checks = positions = outcomes = 0
    changes = {key: [] for key in shared}
    for i in range(len(earlier["files"])):
        a, b = [read(d / f"result-{i:04d}.json") for d in (reference, study)]
        if ("error" in a or "error" in b or any(a[k] != b[k] for k in
                ("file", "owner", "digest", "room", "stage", "moves", "top", "steps", "eligible"))):
            raise ValueError(f"Different or missing root at index {i}")
        if not a["eligible"]:
            continue
        positions += 1
        actions = {a["top"]}
        for key in shared:
            left, right = a["choices"][key], b["choices"][key]
            if first_pass:
                if (a["probabilities"] != b["probabilities"] or left["candidate"] != right["candidate"]
                        or left["proposed"] != right["proposed"] or left.get("screen") != right.get("screen")):
                    raise ValueError(f"Different proposal at index {i}, {key}")
                if left["action"] != right["action"]:
                    changes[key].append(i)
            elif {k: v for k, v in left.items() if k != "proposed"} != {
                    k: v for k, v in right.items() if k != "proposed"}:
                raise ValueError(f"Changed search decision at {i}, {key}")
            checks += 1
            actions.add(left["action"])
        if first_pass:
            common = a["outcomes"].keys() & b["outcomes"].keys()
        else:
            common = set(map(str, actions)) if len(actions) > 1 else set()
        for action in common:
            x, y = a["outcomes"][action], b["outcomes"][action]
            if x != y or len(x) != earlier["worlds"]:
                raise ValueError(f"Changed held-out continuation at {i}, action {action}")
            outcomes += len(x)
    return dict(reference=digest(reference / "manifest.json"), runtime=earlier["runtime"], actor=earlier["actor"],
                **({"changed_after_confirmation": changes} if first_pass else {}),
                schedules=shared, roots=len(earlier["files"]), eligible=positions, decisions=checks,
                fight_outcomes=outcomes)


def check_cadence(study, clock, *, cadence_runtime=None):
    """Verify each consumed proposal, plus the margin when using the teacher's confirmation worlds."""
    ref = read(study / "manifest.json")
    meta = read(clock / "manifest.json")
    run = read(clock / "cadence.json")
    arm = {DEFAULT_PROPOSAL: "standard", WIDER_PROPOSAL: "six"}.get(meta["proposal"])
    same_confirmation = canonical(ref["schedules"]) == canonical(DEPTHS)
    if cadence_runtime is None:
        matched_runtime = (meta["runtime"]["manifest"] == ref["runtime"]
                           and meta["runtime"]["actor"] == ref["actor"])
    else:
        # A cross-build comparison requires the exact teacher binaries and
        # the same confirmation worlds. The default still requires parity.
        from settings import runtime_host

        pins = dict(manifest=digest(cadence_runtime / "runtime.json"),
                    actor=digest(cadence_runtime / "schema13_actor.dll"),
                    host=digest(runtime_host(cadence_runtime)))
        matched_runtime = (meta["runtime"] == pins and same_confirmation and ref.get("worlds", 0) > 0
                           and ref.get("deep_turns") == DEEP_TURNS
                           and read(cadence_runtime / "runtime.json").get("pimc_v2") == 1
                           and meta.get("policy_options", {}) in ({}, {"commit_smith": True}))
    if (not arm or not meta["frozen"] or meta["checkpoint"] != ref["sha"]
            or meta["schedule"] != ref["budget"] or meta["inputs"] != ref["sources"]
            or not matched_runtime
            or not meta["questions"].items() <= ref["files"].items()
            or (not same_confirmation and canonical(ref["schedules"]) != canonical(VARIANTS))
            or run["manifest"] != digest(clock / "manifest.json")
            or any(run.get(k) != val for k, val in meta.items() if k != "questions")):
        raise ValueError("Mismatched frozen study, clock or proposal protocol")
    if not run["fixtures"] or run["fixtures"].keys() != {r for p in run["trace"] for r in p["rows"]}:
        raise ValueError("Need every used pair from --save-fixtures")
    roots = {}
    for i in range(len(ref["files"])):
        r = read(study / f"result-{i:04d}.json")
        if r["file"] not in meta["questions"]:
            continue
        if r["digest"] in roots or not r["file"].endswith(r["digest"] + ".z"):
            raise ValueError("Ambiguous study question")
        roots[r["digest"]] = i, r
    checks = []
    uses = Counter(key for poll in run["trace"] for key in poll["rows"])
    if cadence_runtime is not None and (sum(uses.values()) != run.get("uses") or len(uses) != run.get("accepted")):
        raise ValueError("Inconsistent cadence use counts")
    for key, sha in run["fixtures"].items():
        path = clock / f"fixture-{key}.z"
        data = read_slot(path)
        if (digest(path) != sha or data["teacher_sha"] != ref["sha"] or data["row_digest"] != key
                or data["digest"] not in roots):
            raise ValueError("Changed or unknown public pair")
        _, _, (winner, baseline), _ = decode_target(data)
        i, r = roots[data["digest"]]
        plan = r["choices"][arm]
        if (baseline != r["top"] or winner != plan["candidate"] or plan.get("screen") != data["evidence"]["screen"]
                or data["probabilities"] != r["probabilities"]):
            raise ValueError(f"Different first pass at index {i}")
        if same_confirmation and (ref["confirm"] != list(TEACHER_CONFIRM) or plan["action"] != winner
                                  or plan.get("margin") != data["evidence"]["margin"]):
            raise ValueError(f"Different paired confirmation at index {i}")
        checks.append(dict(index=i, baseline=baseline, winner=winner, screen=plan["screen"],
                           confirmed_in_study=plan["action"] == winner))
        if cadence_runtime is not None:
            verify(r, ref["worlds"], DEPTHS)
            if ref["holdout"] != HOLDOUT or any(g["censored"] for branch in r["outcomes"].values() for g in branch):
                raise ValueError(f"Need complete paired holdouts at index {i}")
            checks[-1].update(uses=uses[key], **contrast(r, baseline, winner, ref["worlds"]))
    return dict(cadence=digest(clock / "cadence.json"), proposal=meta["proposal"],
                **(dict(study_runtime=ref["runtime"], delivery_runtime=pins, worlds=ref["worlds"])
                   if cadence_runtime is not None else {}),
                **({"matching_confirmation": True} if same_confirmation else {}),
                checked=len(checks), confirmed_in_study=sum(c["confirmed_in_study"] for c in checks),
                pairs=sorted(checks, key=lambda x: x["index"]))


def report(folder):
    cfg = read(folder / "manifest.json")
    schedules = next((s for s in (SCHEDULES, VARIANTS, DEPTHS)
                      if canonical(cfg["schedules"]) == canonical(s)), None)
    indices = TEACHER_CONFIRM if schedules == DEPTHS else CONFIRM
    if (schedules is None or cfg["confirm"] != list(indices)
            or (schedules == DEPTHS and cfg.get("deep_turns") != DEEP_TURNS)
            or cfg["holdout"] != HOLDOUT or cfg["worlds"] < 1):
        raise ValueError("Different confirmation or holdout procedure")
    worlds = cfg["worlds"]
    seen, rows, audit, owners = set(), [], [], {}
    censored = []
    skipped, failures, retries = 0, [], 0
    for i in range(len(cfg["files"])):
        path = folder / f"result-{i:04d}.json"
        r = read(path)
        if r["file"] not in cfg["files"] or r["file"] in seen or not r["file"].endswith(r["digest"] + ".z"):
            raise ValueError("Unknown or duplicate root")
        seen.add(r["file"])
        retries += r["retries"]
        if "error" in r:
            failures.append(dict(index=i, error=r["error"]))
        elif not r["eligible"]:
            skipped += 1
        else:
            verify(r, worlds, schedules)
            rows.append(r)
            affected = {a: sum(g["censored"] for g in games) for a, games in r["outcomes"].items()}
            if any(affected.values()):
                censored.append(dict(index=i, steps=r["steps"], counts=affected))
            r["censored"] = any(affected.values())
            choices = r["choices"]
            audit.append(dict(index=i, owner=owners.setdefault(r["owner"], len(owners)), room=r["room"],
                              stage=r["stage"], top=r["top"], censored=r["censored"], plans={k: [
                                  v["action"], v["jobs"], v["steps"],
                                  *contrast(r, r["top"], v["action"], worlds).values()]
                                  for k, v in choices.items()}))
            if schedules == VARIANTS:
                audit[-1]["proposals"] = {k: choices[k]["proposed"] for k in ("wide", "variants8")}
                audit[-1]["probabilities"] = r["probabilities"]
            if schedules == DEPTHS and "screen" in choices["six"]:
                audit[-1]["verification"] = dict(candidate=choices["six"]["candidate"], screen=choices["six"]["screen"],
                                                 short=choices["six"]["margin"], deep=choices["deep"]["margin"])
    studies = {}
    base = sum(r["choices"]["standard"]["steps"] for r in rows)
    for key in schedules:
        choices = [r["choices"][key] for r in rows]
        steps = sum(x["steps"] for x in choices)
        studies[key] = dict(jobs=sum(x["jobs"] for x in choices), steps=steps, relative_steps=steps / base,
                            decisions=dict(Counter(x["reason"] for x in choices)),
                            same_confirmed=sum(r["choices"][key]["action"] == r["choices"]["standard"]["action"]
                                               != r["top"] for r in rows),
                            vs_policy=compare(rows, key, None, worlds),
                            vs_standard=compare(rows, key, "standard", worlds))
        if schedules == DEPTHS:
            studies[key]["vs_six"] = compare(rows, key, "six", worlds)
        if key.startswith("variants"):
            plain = {"variants4": "short", "variants6": "six", "variants8": "wide"}[key]
            studies[key].update(equal_width=plain, vs_equal_width=compare(rows, key, plain, worlds),
                                changed_sets=sum(set(r["choices"][key]["proposed"]) !=
                                                 set(r["choices"][plain]["proposed"]) for r in rows))
        if censored:
            within = [r for r in rows if not r["censored"]]
            studies[key]["excluding_censored_roots"] = dict(
                vs_policy=compare(within, key, None, worlds), vs_standard=compare(within, key, "standard", worlds))
    return dict(manifest=digest(folder / "manifest.json"), checkpoint=cfg["sha"], runtime=cfg["runtime"],
                actor=cfg["actor"], schedules=schedules, confirm=indices, holdout=HOLDOUT,
                **({"deep_turns": DEEP_TURNS} if schedules == DEPTHS else {}),
                search_code=cfg["source"], attempted=len(seen), ineligible=skipped, retries=retries,
                failures=failures, censored=censored, eligible=len(rows), games=len(owners), worlds=worlds,
                rooms=dict(Counter(r["room"] for r in rows)),
                final_boss=sum(r["stage"] == "act3_boss2" for r in rows), studies=studies,
                plan_columns=["action", "jobs", "steps", "saved", "lost", "hp", "potions"], roots=audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--check-common", type=Path, help="Verify shared schedules against an earlier study")
    cli.add_argument("--check-first-pass", type=Path, help="Verify depth proposals against a candidate study")
    cli.add_argument("--check-cadence", type=Path, nargs="+", help="Compare consumed pairs with a frozen study")
    cli.add_argument("--cadence-runtime", type=Path,
                     help="Pin a separate teacher runtime for an exact comparison with a depth study")
    args = cli.parse_args()
    if args.cadence_runtime and not args.check_cadence:
        cli.error("--cadence-runtime requires --check-cadence")
    if args.out.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a private report path")
    data = report(args.folder)
    if args.check_common:
        data["parity"] = check_common(args.folder, args.check_common)
    if args.check_first_pass:
        data["first_pass"] = check_common(args.folder, args.check_first_pass, first_pass=True)
    if args.check_cadence:
        data["cadence"] = [check_cadence(args.folder, clock, cadence_runtime=args.cadence_runtime)
                           for clock in args.check_cadence]
    write(args.out, data)
    print(json.dumps({k: v for k, v in data.items() if k in (
        "eligible", "games", "worlds", "rooms", "final_boss", "failures", "retries")}))
    for k, r in data["studies"].items():
        print(k, r["steps"], r["decisions"].get("confirmed", 0), r["same_confirmed"],
              r["vs_policy"]["totals"], r["vs_standard"]["totals"])
