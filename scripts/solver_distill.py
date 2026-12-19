"""Offline Schema 14 root policy targets from verified CombatSolver v1.0.4 draws.

The audit reads the historical PIMC search split and emits aggregate counts only.
Export accepts separate S14 training captures with 4–8 planning draws per root.
No simulator, trainer or network access. No continuation targets from private paths.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

PPO = Path(__file__).resolve().parents[1] / "experiments/silent_online/public_ppo"
sys.path.insert(0, str(PPO))
try:
    from schema14_actions import encode_actions
    from schema14_env import _IDENTITY, _public, legal_actions
    from schema14_gap import training
    from schema14_public import encode_public
finally:
    sys.path.pop(0)

PLANNING = "PIMC-15/planning"
EVAL = "PIMC-12/eval"
PANEL = "83a6858e8ef7bd400514537511ff164f916577349fbddace93add42ce43a2880"
GREEDY = "7eb3316dc954235f0917487fc57cd4ec890c414b82ba995cc729eeea56515b54"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read(path):
    doc = json.loads(path.read_bytes())
    require(digest(doc["row"]) == doc["sha"], "Changed receipt")
    return doc["row"]


def draw_id(domain, opening, index):
    # Same ASCII seed domain as pimc_v2.world_seed and fights.digest.
    key = hashlib.blake2b(canonical([domain, opening, index]), digest_size=8).digest()
    return digest(int.from_bytes(key, "little"))


def project(capture):
    """Match the lab's public Decision.key including the exact ordered legal menu."""
    raw = capture["raw"]
    support = raw["act1_search_support"]
    require(raw["runtime_identity"] == _IDENTITY and raw["observation_version"] == 2
            and raw["decision"] == "combat_play" and raw["in_combat"] is True
            and raw["round"] == 1 and raw.get("pile_order") == "unordered"
            and support["supported"] is True and support["draw_knowledge_risks"] == [],
            "Unsupported or draw-sensitive opening")
    state = _public(raw)
    state["observed_history"] = capture["history"]
    actions = legal_actions(state)
    key = digest([state, [(a.kind, a.args) for a in actions]])
    public = encode_public(state)
    require(not public["macro"] and len(actions) >= 2, "Expected a combat choice")
    menu = encode_actions(state, actions, public)
    # Only public records and action-to-record addresses go to the collator.
    # Host commands, original host indices, raw saves and planning IDs stay out.
    return key, dict(public=dict(records=public["records"], macro=False, mode=1, refs={}),
                     menu=dict(records=menu["records"], refs=menu["refs"],
                               bindings=[None] * len(actions)))


def opening(root, item):
    world = item["id"]
    require(re.fullmatch(r"[A-Za-z0-9_]+", world), "Invalid world")
    cap = read(root / f"{world}.json")
    require(cap["id"] == world and digest(cap) == item["capture"], "Wrong capture")
    key, features = project(cap)
    require(key == item["opening"], "Public state or menu changed")
    return features


def verify_draws(draws, item, size, n, domain):
    """Validate a fixed set of indices. Never fill gaps from another stream."""
    seen, moves, survival = set(), [], []
    for i in range(n):
        row = read(draws / f"verified-{item['id']}-{i:02}.json")
        trace = row["trace"]
        key = item["opening"]
        expected = draw_id(domain, key, i)
        require(row["world"] == item["id"] and row["opening"] == key
                and row["solver"] == "CombatSolver v1.0.4"
                and row["verified"] is True and row["private_rng"] is True
                and row.get("planning", False) is (domain == PLANNING)
                and type(row["index"]) is int and row["index"] == i
                and row["entry_digest"] == expected and expected not in seen
                and 0 < len(trace) == len(row["labels"]) <= 512 and trace[0][0] == key,
                "Unverified, reused or misaligned draw")
        move = trace[0][3]
        require(type(move) is int and 0 <= move < size, "Invalid root action")
        require(type(row["alive"]) is bool and type(row["hp"]) is int
                and row["hp"] >= 0 and row["alive"] == (row["hp"] > 0), "Invalid terminal")
        seen.add(expected)
        moves.append(move)
        survival.append(row["alive"])
    return moves, survival


def export(root, out, n, exclude):
    """Create one public soft policy example per declared training opening."""
    require(type(n) is int and 4 <= n <= 8, "Require 4–8 fixed planning draws")
    panel = read(root / "panel.json")
    require(panel and exclude, "Require train and held-out manifests")
    protected = [item for path in exclude for item in read(path)]
    require(protected, "Empty exclusion list")
    blocked = {item["source"] for item in protected}
    seen = {item["opening"] for item in protected}
    # Avoid a partial batch on a bad receipt. Link only after validation, without overwrite.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "rows"
        with staged.open("xb") as stream:
            for item in panel:
                source = item["source"]
                require(item["split"] == "train" and training(source) and source not in blocked
                        and re.fullmatch(re.escape(source) + r"_\d+", item["id"])
                        and item["opening"] not in seen, "Held-out or repeated opening")
                seen.add(item["opening"])
                features = opening(root, item)
                size = len(features["menu"]["records"])
                moves, _ = verify_draws(root / "draws", item, size, n, PLANNING)
                # Retain losses and ties. Neither terminal HP nor future actions enter the target.
                counts = Counter(moves)
                policy = [counts[i] / n for i in range(size)]
                stream.write(canonical(dict(**features, policy=policy)) + b"\n")
        out.hardlink_to(staged)
    return dict(rows=len(panel), draws_per_root=n)


def audit(root):
    """Measure disagreement on the archived PIMC-12 search split. No export path."""
    folder = root / "value12-wide-v1"
    panel = read(folder / "panel.json")
    require(digest(panel) == PANEL, "Unexpected search panel")
    worlds = [w for w in panel if w["split"] == "search"]
    require(len(worlds) == len({w["source"] for w in worlds}) == 100, "Unexpected search cohort")
    counts = Counter()
    plans = root / "solver-vote-v1/draws"
    for item in worlds:
        features = opening(root, item)
        size = len(features["menu"]["records"])
        moves, alive = verify_draws(root / "solver-v104-wide", item, size, 2, EVAL)
        counts["paired_roots"] += 1
        counts["move_disagreement"] += moves[0] != moves[1]
        counts["survival_disagreement"] += alive[0] != alive[1]
        counts["both_alive"] += all(alive)
        counts["both_dead"] += not any(alive)
        rescued = 0
        for i in range(2):
            r = read(folder / "search-400-8" / f"{item['id']}-{i}-greedy.json")
            require((r["world"], r["pin"], r["index"], r["arm"], r["trace"][0][0])
                    == (item["id"], GREEDY, i, "greedy", item["opening"])
                    and type(r["alive"]) is bool, "Wrong greedy reference")
            counts["greedy_wins"] += r["alive"]
            counts["solver_wins"] += alive[i]
            rescued += alive[i] and not r["alive"]
            counts["reversals"] += r["alive"] and not alive[i]
        counts["rescues"] += rescued
        counts["rescued_roots"] += rescued > 0
        if moves[0] != moves[1]:
            counts["rescues_on_disagreement"] += rescued
            counts["rescued_roots_on_disagreement"] += rescued > 0
        if (plans / f"verified-{item['id']}-00.json").exists():
            moves, _ = verify_draws(plans, item, size, 3, PLANNING)
            counts["three_draw_roots"] += 1
            counts["three_different_moves"] += len(set(moves)) == 3
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    check = subs.add_parser("audit")
    check.add_argument("campaign", type=Path)
    prepare = subs.add_parser("export")
    prepare.add_argument("root", type=Path)
    prepare.add_argument("out", type=Path)
    prepare.add_argument("--draws", type=int, required=True)
    prepare.add_argument("--exclude", type=Path, action="append", required=True)
    args = parser.parse_args()
    result = (audit(args.campaign) if args.command == "audit" else
              export(args.root, args.out, args.draws, args.exclude))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
