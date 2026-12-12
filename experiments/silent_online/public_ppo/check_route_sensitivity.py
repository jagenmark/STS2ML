"""Move one visible fight per branching map, preserving room counts and all legal moves."""

import argparse
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import subprocess
import sys

from policy_pilot import ART, DLL, digest, environment, read, write


def variants(state):
    """Keep the original graph, move only future rooms, require a relative cost change."""
    from audit_schema13 import first_elite
    before = first_elite(state)
    if sum(n is not None for n in before) < 2:
        return
    last = max(c["row"] for c in state["choices"])
    rows = deepcopy(state["map_rows"])
    candidates = [node for row in rows for node in row if node["row"] > last
                  and node["type"] in ("Unknown", "Monster")]
    for a, b in combinations(candidates, 2):
        if a["type"] == b["type"]:
            continue
        a["type"], b["type"] = b["type"], a["type"]
        other = dict(state, map_rows=rows)
        after = first_elite(other)
        changes = {y - x for x, y in zip(before, after, strict=True) if x is not None}
        if len(changes) > 1:
            yield dict(other, map_rows=deepcopy(rows)), before, after
        a["type"], b["type"] = b["type"], a["type"]


def probe(path, arm):
    from audit_schema13 import encode
    from check_policy_options import layout
    from map_context import augment
    from pimc_eval import lower_priority
    from policy_shift import decisions
    from ppo_actor import distribution, evaluation_weights
    from schema13_model import infer

    lower_priority()
    cfg = read(path / "manifest.json")
    filename = path / arm / f"v{cfg['generations']:03d}.npz"
    if digest(path / "initial.npz") != cfg["files"]["initial.npz"] or digest(DLL) != cfg["dll"]:
        raise ValueError("Unexpected baseline or DLL")
    if digest(filename) != read(path / arm / "training.json")[-1]["sha256"]:
        raise ValueError("Unexpected endpoint")
    weights = [evaluation_weights(f, "raw") for f in (path / "initial.npz", filename)]
    results = {}
    for key, state, actions in decisions():
        if state["decision"] != "map_select" or len(state["choices"]) < 2:
            continue
        base = encode(state, actions)
        for other, old, new in variants(state):
            alt = encode(other, actions)
            if not identical(base, alt):
                continue
            pair = [base, alt]
            if arm == "routes":
                pair = [augment(r, s, actions, layout(s)) for r, s in zip(pair, (state, other), strict=True)]
            data = dict(before=old, after=new, identical=identical(*pair))
            for label, w in zip(("pre", "post"), weights, strict=True):
                p, q = (distribution(logits[:len(actions)]) for logits in infer(w, pair))
                data[label] = dict(tv=float(abs(p-q).sum()/2), flipped=bool(p.argmax() != q.argmax()))
            results[key] = data
            break
    write(path / arm / "route-probe.json", results)


def identical(a, b):
    return a[:2] == b[:2] and a[2].tobytes() == b[2].tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--arm", choices=("control", "routes"))
    args = parser.parse_args()
    path = args.folder.resolve()
    if not path.is_relative_to(ART / "schema13-pilots"):
        parser.error("Choose an isolated pilot folder")
    if args.arm:
        return probe(path, args.arm)
    cfg = read(path / "manifest.json")
    arms = {}
    for arm in ("control", "routes"):
        subprocess.run([sys.executable, "-B", __file__, str(path), "--arm", arm],
                       env=environment(arm, cfg), check=True)
        arms[arm] = read(path / arm / "route-probe.json")
    a, b = arms.values()
    if not a or a.keys() != b.keys() or any(
            not x["identical"] or any(x[k] != b[key][k] for k in ("before", "after"))
            for key, x in a.items()):
        raise ValueError("Different or empty map panels")
    summary = {}
    for name, rows in arms.items():
        summary[name] = dict(n=len(rows), distinct=sum(not x["identical"] for x in rows.values()))
        for label in ("pre", "post"):
            tv = [x[label]["tv"] for x in rows.values()]
            summary[name][label] = dict(mean_tv=sum(tv) / len(tv), max_tv=max(tv),
                                         flips=sum(x[label]["flipped"] for x in rows.values()))
    print(summary)
    write(path / "route-sensitivity.json", summary)


if __name__ == "__main__":
    main()
