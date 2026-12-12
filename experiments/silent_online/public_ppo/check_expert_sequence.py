"""Identify first moves that reach the same visible position on a frozen horizon audit."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import replace
import hashlib
from itertools import combinations
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from decision_panel import ready
from expert_horizon import REPEAT_SALT, SALT, world_ids
from expert_search import bind, budget, setup
from expert_stream import canonical, read_slot, row_digest
import pimc_v2 as v
from policy_pilot import MAIN, digest, read, write


def signature(row):
    """Split the actual network inputs into command history and everything else."""
    from schema13_features import decode

    domain, groups, history, board = decode(row[0])
    fixed = (canonical([int(domain), groups.tolist()]), [board.tobytes(), *row[1]], row[2])
    return dict(other=row_digest(fixed), history=hashlib.sha256(history.tobytes()).hexdigest())


def moves(before, commands, trace):
    """Name played cards from the observation immediately before each host command."""
    sequence = []
    for command, (_, after) in zip(commands, trace, strict=True):
        kind, params = command["action"], command.get("args") or {}
        if kind in ("play_card", "use_potion"):
            card = kind == "play_card"
            items = before["hand"] if card else before["player"]["potions"]
            index = params["card_index" if card else "potion_index"]
            (name,) = [item["id"] for item in items if item["index"] == index]
            if "target_index" in params:
                name += f"@{params['target_index']}"
        else:
            name = kind + (" " + canonical(params).decode() if params else "")
        sequence.append(name)
        before = after
    return sequence


def trace_arm(lane, action, seed, root, one):
    # Pass unmodified rows through to the same worker. A terminal step has no
    # value-network call. Never attribute a previous decision's row to it.
    trace = []
    path = lane.rollout(root, action, seed, one, trace=trace)
    previous, response = None, None
    while True:
        try:
            row = path.send(response)
        except StopIteration as done:
            score = done.value
            break
        previous = len(trace), row
        response = yield row
    if not trace or trace[0][0] != action:
        raise ValueError("Missing or unexpected opening move")
    leaf = signature(previous[1]) if previous and previous[0] == len(trace) else None
    return dict(moves=moves(root.observation, lane.game._game.history, trace),
                board=hashlib.sha256(canonical(trace[-1][1])).hexdigest(), leaf=leaf, score=score)


def summarize(rows, actions):
    keys = list(map(str, actions))
    if (len(set(keys)) != len(keys) or len(keys) < 2 or not rows
            or any(row.keys() != set(keys) for row in rows)):
        raise ValueError("Require one result for every action in every world")
    lines, pairs = {}, {}
    for key in keys:
        freq = Counter(tuple(row[key]["moves"]) for row in rows)
        lines[key] = dict(unique=len(freq), most_common=freq.most_common(3))
    for a, b in combinations(keys, 2):
        group = [(r[a], r[b]) for r in rows]
        same = [(x, y) for x, y in group if x["board"] == y["board"]]
        shared = [(x, y) for x, y in same if x["leaf"] and y["leaf"]
                  and x["leaf"]["other"] == y["leaf"]["other"]]
        delta = [x["score"] - y["score"] for x, y in shared if x["leaf"]["history"] != y["leaf"]["history"]]
        pairs[f"{a}-{b}"] = dict(same_board=len(same), same_nonhistory_inputs=len(shared),
                                only_history_differs=len(delta),
                                score_gap_if_history_differs=fmean(delta) if delta else None)
    return dict(worlds=len(rows), lines=lines, pairs=pairs)


def run(args):
    folder = args.folder.resolve()
    if folder.is_relative_to(MAIN.parent) or folder in {p.resolve() for p in (args.audit, args.inputs, args.study)}:
        raise ValueError("Use a private report folder")
    cfg = read(args.audit / "manifest.json")
    report = read(args.audit / "report.json")
    actions = args.actions
    if (cfg != report["settings"] or len(set(actions)) != len(actions) or len(actions) < 2
            or any(str(a) not in report["totals"] for a in actions)):
        raise ValueError("Choose distinct moves from a complete horizon audit")
    src = args.study / f"result-{cfg['index']:04d}.json"
    manifest = read(args.study / "manifest.json")
    slot = args.inputs / read(src)["file"]
    if (digest(src) != cfg["original"] or digest(args.study / "manifest.json") != cfg["source_study"]
            or digest(slot) != manifest["files"][slot.name] or digest(args.checkpoint) != cfg["continuation"]
            or cfg["salt"] != SALT or cfg.get("repeat_salt", REPEAT_SALT) != REPEAT_SALT):
        raise ValueError("Use the original inputs, continuation weights and world generation")
    settings = setup(args.checkpoint, args.runtime)
    if (settings.get("policy_options", {}) != cfg.get("policy_options", {})
            or any(canonical(settings[k]) != canonical(cfg[k]) for k in ("budget", "runtime", "actor"))):
        raise ValueError("Use the same menu, runtime, search budget and actor")
    settings.update(audit=digest(args.audit / "report.json"), actions=actions, code=digest(Path(__file__)))
    for name in (*cfg["source"], "expert_horizon.py"):
        settings["source"][name] = digest(Path(__file__).with_name(name))
    folder.mkdir(parents=True, exist_ok=True)
    spec = folder / "manifest.json"
    if spec.exists():
        if canonical(read(spec)) != canonical(settings):
            raise ValueError("Resume requires identical settings")
    elif any(folder.iterdir()):
        raise ValueError("Use a new report directory")
    else:
        write(spec, settings)
    if not ready(folder, args.min_gib):
        return
    rows = []
    with TemporaryDirectory() as work, closing(v.Worker(args.checkpoint, budget(), Path(work), "below_normal")) as worker:
        root = bind(worker, read_slot(slot))
        if root.digest != cfg["root"]:
            raise ValueError("Changed public root")
        seeds = world_ids(manifest, cfg, root)
        one = replace(worker.budget, rollout_turns=1)
        for offset in range(0, len(seeds), 8):
            part = folder / f"batch-{offset:04d}.json"
            chunk = seeds[offset:offset+8]
            if not part.is_file():
                if not ready(folder, args.min_gib):
                    return
                jobs = [(a, seed) for seed in chunk for a in actions]
                output = v.drive(worker.search_lanes(), jobs, worker.inference, worker.executor,
                                 lambda lane, a, seed: trace_arm(lane, a, seed, root, one))
                worker.profile.samples.clear()
                n = len(actions)
                write(part, [dict(zip(map(str, actions), output[j:j+n], strict=True))
                             for j in range(0, len(output), n)])
            batch = read(part)
            if len(batch) != len(chunk):
                raise ValueError("Partial sequence batch")
            rows.extend(batch)
    result = summarize(rows, actions)
    write(folder / "report.json", dict(settings=settings, **result))
    print(result["pairs"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "audit", "study", "inputs", "checkpoint"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--actions", type=int, nargs="+", required=True)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--min-gib", type=float, default=6.)
    run(cli.parse_args())
