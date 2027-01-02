"""Read-only Notes adapter. Pass the original panels15 module, never start its server."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from panel16 import KEYS, SEEDS, SEED_PIN, check_game, dashboard_panel, digest, encode, jobs, need, read


def history(root, version, *, expected_receipt, expected_report, panels15):
    """Pinned historical display after supervisor acceptance. Does not require latest == v."""
    root = Path(root).absolute()
    train = root / "train"
    ck = train / f"trained-v{version}.s16.pt"
    meta = ck.with_suffix(".json")
    path = root / f"eval-v{version}.json"
    need(type(version) is int and version > 0 and digest(meta) == expected_receipt
         and digest(path) == expected_report, "Unpinned historical evidence")
    info, report = read(meta), read(path)
    contract = info["contract"]
    identity = report["s16"]
    need(contract["schema"] == 16 and contract["format"] == "schema16.trained-scratch.v1"
         and version == contract["clock"]["version"] == report["version"] == identity["version"]
         and report["checkpoint"] == info["sha256"] == identity["checkpoint"]
         and identity["receipt"] == expected_receipt and identity["seeds"] == SEED_PIN
         and identity["runtime"] == contract["runtime"] and identity["execution"] == contract["execution"]
         and sha256(encode({k:v for k,v in identity.items() if k != "panel"})).hexdigest() == identity["panel"]
         and report["seeds"] == list(SEEDS) and set(report["summary"]) == set(KEYS),
         "Wrong trained panel")
    hashes = []
    compact = {k:v for k,v in report.items() if k != "seconds"}
    compact["ckpt"] = str(ck)
    for k in KEYS:
        compact[k] = []
        compact["summary_"+k] = report["summary"][k]
    for job, game in jobs(root/f"paired-v{version}").items():
        row = read(game)
        check_game(job, row, identity)
        hashes.append(row["game_sha256"])
        compact[job[2]].append(dict(seed=row["seed"], won=row["won"]))
    need(sha256(encode(hashes)).hexdigest() == report["games_sha256"]
         and encode(read(root/f"eval_v{version}_192.json")) == encode(compact), "Changed history")
    result = dashboard_panel(root, report, panels15)
    need(digest(path) == expected_report and digest(meta) == expected_receipt, "Evidence moved")
    return result


def milestone(state, root, report, *, evaluated_at):
    """Pure supervisor proposal, called only after verified evaluation. Never updates files."""
    v = report["version"]
    need(report["seeds"] == list(SEEDS) and set(report["summary"]) == set(KEYS)
         and report["checkpoint"] == report["s16"]["checkpoint"], "Invalid panel")
    path = Path(root).absolute()/f"eval-v{v}.json"
    need(encode(read(path)) == encode(report), "Unverified report")
    updated = deepcopy(state)
    entry = dict(evaluated_at=evaluated_at, eval_file=str(path), checkpoint=report["checkpoint"],
                 receipt=report["s16"]["receipt"], report_sha256=digest(path))
    for k in KEYS:
        summary = report["summary"][k]
        wins = summary["wins"]
        need(summary["n"] == 192 and type(wins) is int and 0 <= wins <= 192, "Wrong arm")
        best = updated["best_"+k]
        if best is None or wins > best["wins"]:
            updated["best_"+k] = dict(version=v, wins=wins, n=192)
        entry[k+"_wins"] = wins
    previous = updated["milestones"].setdefault(f"v{v}", entry)
    need(previous == dict(entry, evaluated_at=previous["evaluated_at"]), "Conflicting milestone")
    return updated
