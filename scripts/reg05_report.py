"""REG-05. Audit saved EMA receipts or recheck the published paired result without local games."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

from reg05_collect import (BASE, BLOCK, EXPECTED, FIRST, GROUP, HERE, LAB, MODEL, N, OUT, REPO, ROOT,
                           read, require, sha)

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    if sys.platform == "win32":
        import ctypes
        if not ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40):
            raise ctypes.WinError()

sys.path.insert(0, str(REPO / "experiments/silent_online/public_ppo"))
from clip_strength_report import SOURCE_ID, compare, double_check, evaluation
from frozen_win_audit import verify_weights
from policy_pilot import paired_win_summary

EVIDENCE = REPO / "docs/evidence"
ORIGINAL = EVIDENCE / "ppo-start-v21618.json"
STRENGTH = EVIDENCE / "ppo-strength-v21618.json"
RECOVERY = EVIDENCE / "ppo-recovery-v21618.json"
TAGS = ("start", "mid", "A")
PAIRS = (("start", "mid"), ("mid", "A"), ("start", "A"))
PIN = dict(version=22016, current=EXPECTED)


def tracked_sha(path, *, crlf):
    """Reconstruct the collection checkout's line endings for Git text files only."""
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data.replace(b"\n", b"\r\n") if crlf else data).hexdigest()


def check_design(design, reference):
    collector = tracked_sha(HERE, crlf=False)
    require(design == dict(reference, order=["mid"]*4, runner=collector, wrapper=collector,
                           endpoints={"mid": PIN}), "Unrecognized panel design or collector")
    require((design["first"], design["n"], design["group"], design["block"], design["workers"],
             design["lanes"], design["weights"]) == (FIRST, N, GROUP, BLOCK, 8, 2, "ema"),
            "Unexpected panel dimensions")


def milestones(digits):
    require(len(digits) == N and not set(digits)-set("012345"), "Invalid milestone sequence")
    return [sum(c >= str(i) for c in digits) for i in range(6)]


def verify(data):
    """Use only the two tracked summaries. Each character has a fixed seed position."""
    ref = read(ORIGINAL)
    require(data["reference_sha256"] == tracked_sha(ORIGINAL, crlf=True), "Different REG-04 evidence")
    check_design(data["design"], ref["design"])
    mid = data["mid"]
    require(mid["endpoint"] == PIN, "Wrong intermediate policy")
    require(data["draws"] == 20000 and data["seed"] == 17664, "Different resampling")
    panels = {k: mid if k == "mid" else ref["panels"][k] for k in TAGS}
    flags = {}
    for tag, panel in panels.items():
        counts = milestones(panel["stages"])
        require(counts == panel["counts"], "Count mismatch")
        flags[tag] = [dict(seed=i, act1_name="", win=c == "5", floor=0)
                      for i, c in enumerate(panel["stages"], FIRST)]
        caps = {int(s.removeprefix("TIME1129_EVAL_")) for s in panel["cap_seeds"]}
        require(len(caps) == len(panel["cap_seeds"]) == panel["caps"] and
                all(FIRST <= s < FIRST+N and not flags[tag][s-FIRST]["win"] for s in caps), "Bad cap")
    for left, right in PAIRS:
        result = data["pairs"][right+"_minus_"+left]
        a, b = flags[left], flags[right]
        double_check(a, b, result)
        require(result["first"] == FIRST and result["seeds"] == N and
                result["wins"] == [panels[tag]["counts"][-1] for tag in (left, right)],
                "Wrong paired denominator")
        for key, value in paired_win_summary(a, b).items():
            if key != "floor_delta":
                require(result[key] == value, f"Paired result differs for {key}")
    require(data["pairs"]["A_minus_start"] == ref["pairs"]["A_minus_start"], "Original result changed")
    joint = Counter("".join(str(int(flags[k][i]["win"])) for k in TAGS) for i in range(N))
    require(data["wins_start_mid_A"] == dict(sorted(joint.items())), "Joint outcomes changed")
    decision = data["pairs"]["mid_minus_start"]["bootstrap95"][0] > 0
    require(data["prioritize_independent_replication"] is decision, "Decision rule mismatch")
    return data


def verify_groups():
    expected = {f"mid-{first}" for first in range(FIRST, FIRST+N, GROUP)}
    require({q.name for q in ROOT.glob("mid-*")} == expected, "Incomplete or additional assignments")
    for first in range(FIRST, FIRST+N, GROUP):
        path = ROOT / f"mid-{first}"
        cfg = read(BASE / f"start-eval/start-{first}/manifest.json")
        require(path.resolve() == path and
                read(path / "manifest.json") == dict(cfg, checkpoint=str(MODEL), checkpoint_sha256=EXPECTED),
                f"Different manifest at {first}")
        required = {f"sample-{n}.json" for n in range(first, first+GROUP, BLOCK)}
        require({f.name for f in path.glob("sample-*")} == required, f"Missing or extra block at {first}")


def audit():
    ref, strength = read(ORIGINAL), read(STRENGTH)
    require(tracked_sha(STRENGTH, crlf=True) == ref["original_sha256"] and sha(LAB / "manifest.json") == SOURCE_ID,
            "Different source tree or endpoint evidence")
    source = read(LAB / "manifest.json")
    design = read(ROOT / "design.json")
    check_design(design, ref["design"])
    require(sha(BASE / "plan.json") == design["plan"] and
            sha(LAB / "start_eval.py") == ref["design"]["runner"] and
            sha(LAB / "start_sample.py") == ref["design"]["wrapper"] and
            sha(LAB / "A/decision_panel.py") == design["evaluator"] and
            sha(LAB / "trial8.dll") == design["dll"], "Different frozen sources")
    marker = BASE / "A/train/boundary-22016.json"
    metrics, = marker.parent.glob("metrics-*.jsonl")
    require(sha(metrics) == strength["A"]["metrics_sha"] and
            verify_weights(marker.parent, [22016], train=marker.parent) == {22016: EXPECTED},
            "Published weights or subsequent behavior pin changed")
    require(sha(marker) == strength["A"]["boundaries"]["22016"]["marker"] and
            read(marker)["weights"]["current"] == dict(version=22016, sha256=EXPECTED) and
            read(RECOVERY)["menus"]["models"]["A-22016"]["sha256"] == EXPECTED and
            sha(marker.parent / MODEL.name) == EXPECTED, "Different A checkpoint")
    verify_groups()
    panels, games = {}, {}
    for tag, folder, cfg, directory in (("start", BASE, ref["design"], "start-eval"),
                                        ("mid", OUT, design, "eval"), ("A", BASE, strength["evaluation"], "eval")):
        pin = cfg["endpoints"][tag]
        model = folder / ("selected-"+tag) / f"v{pin['version']}.npz"
        require(sha(model) == pin["current"], "Changed player")
        panels[tag] = dict(endpoint=pin)
        games[tag] = evaluation(folder, tag, panels[tag], cfg, source, directory=directory)
        panels[tag]["cap_seeds"] = [r["seed"] for r in games[tag] if r["status"] == "step_limit"]
        if tag != "mid":
            require(panels[tag] == ref["panels"][tag], "Original receipts changed")
    pairs = {}
    for left, right in PAIRS:
        result = compare(games[left], games[right])
        double_check(games[left], games[right], result)
        result.pop("decision")
        pairs[right+"_minus_"+left] = result
    joint = Counter()
    for i, trio in enumerate(zip(*(games[k] for k in TAGS), strict=True), FIRST):
        require(all(e["seed"] == f"TIME1129_EVAL_{i:07d}" and e["act1_name"] == trio[0]["act1_name"]
                    for e in trio), "Unequal assignments or order")
        joint["".join(str(int(e["win"])) for e in trio)] += 1
    return verify(dict(reference_sha256=tracked_sha(ORIGINAL, crlf=True), design=design, mid=panels["mid"],
                       pairs=pairs, draws=20000, seed=17664, wins_start_mid_A=dict(sorted(joint.items())),
                       prioritize_independent_replication=pairs["mid_minus_start"]["bootstrap95"][0] > 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="New evidence path for a complete private audit")
    mode.add_argument("--check", type=Path, help="Recompute stage counts, paired wins and intervals from summaries")
    mode.add_argument("--check-local", type=Path, help="Compare all fields to the original private receipts")
    args = parser.parse_args()
    data = verify(read(args.check)) if args.check else audit()
    if args.check_local:
        require(data == read(args.check_local), "Published summary differs from private audit")
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as dest:
            print(json.dumps(data, indent=2, allow_nan=False), file=dest)
    pairs = data["pairs"]
    if args.check:
        # Stage strings encode outcomes but omit exact floors.
        pairs = {tag: {k: v for k, v in pair.items() if k != "floor_delta"} for tag, pair in pairs.items()}
    print(json.dumps(pairs, indent=2))
