"""Private S16 scratch Block 1 receipts. No torch, host, supervisor or server imports."""
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import tempfile

KEYS = ("raw", "ema5m", "ema")
SEEDS = tuple(f"S15_BLOCK1_{i:07}" for i in range(192))
SEED_PIN = "a0acd475765d57f466573b3b66fcafd4c618e579d90cf81495a2425f75e0069e"


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def next_milestone(version):
    need(type(version) is int and version >= 0, "Invalid version")
    for v in (512, 768, 1024):
        if version < v:
            return v
    return (version // 512 + 1) * 512


def due(version, state):
    next_milestone(version)
    return bool(version and next_milestone(version - 1) == version
                and f"v{version}" not in state["milestones"])


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def unique(pairs):
    data = dict(pairs)
    need(len(data) == len(pairs), "Duplicate JSON key")
    return data


def safe(path):
    need(path.resolve(strict=True) == path.absolute()
         and not (getattr(path.stat(), "st_file_attributes", 0) & 0x400), "Linked path")
    return path


def read(path):
    safe(path)
    need(path.is_file() and path.stat().st_size <= 1048576, "Invalid dashboard receipt size")
    value = json.loads(path.read_bytes(), object_pairs_hook=unique)
    encode(value)
    return value


def publish(path, data):
    # Under the owner's single-writer lock. Publish complete files only, never replace.
    safe(path.parent)
    raw = encode(data)
    need(len(raw) <= 1048576, "Dashboard read limit")
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        try:
            os.link(tmp, path)
        finally:
            tmp.unlink()
    need(encode(read(path)) == raw, f"Conflicting receipt {path.name}")


def jobs(folder):
    return {(seed, i, arm): folder / f"block1-{arm}-{i:03}.json"
            for i, seed in enumerate(SEEDS) for arm in KEYS}


def check_game(job, row, identity):
    seed, i, arm = job
    need(row["seed"] == seed == SEEDS[i] and row["actor"] == arm
         and type(row["index"]) is int and row["index"] == i
         and row["checkpoint"] == identity["checkpoint"]
         and row["panel"] == identity["panel"]
         and row["policy"] == identity["actors"][arm], "Wrong game provenance")
    n, routed = row["steps"], row["routed"]
    need(type(row["won"]) is type(row["capped"]) is bool
         and type(n) is int and 0 < n <= 3000
         and (not row["capped"] or (not row["won"] and n == 3000))
         and set(routed) <= {"macro", "combat"}
         and all(type(x) is int and x >= 0 for x in routed.values())
         and sum(routed.values()) == n
         and type(row["retries"]) is int and 0 <= row["retries"] < 3
         and isinstance(row["fights"], list) and isinstance(row["choices"], list),
         "Incomplete game")
    payload = {k:v for k,v in row.items() if k != "game_sha256"}
    need(hashlib.sha256(encode(payload)).hexdigest() == row["game_sha256"], "Game changed")


def seal(job, result, identity):
    seed, i, arm = job
    need(result["seed"] == seed, "Worker seed mismatch")
    row = dict(result, index=i, actor=arm, checkpoint=identity["checkpoint"],
               panel=identity["panel"], policy=identity["actors"][arm])
    row["game_sha256"] = hashlib.sha256(encode(row)).hexdigest()
    check_game(job, row, identity)
    return row


def reports(root, version, ck, identity, stats):
    rows = {k: [] for k in KEYS}
    hashes = []
    for job, path in jobs(root / f"paired-v{version}").items():
        row = read(path)
        check_game(job, row, identity)
        rows[job[2]].append(row)
        hashes.append(row["game_sha256"])
    wins = {k: [r["won"] for r in games] for k, games in rows.items()}
    for games in rows.values():
        for phase in ("macro", "combat"):
            need(any(r["routed"].get(phase) for r in games), f"No {phase} traffic")
    report = dict(version=version, checkpoint=identity["checkpoint"], seeds=list(SEEDS),
                  summary={k: dict(stats.summarize(games), caps=sum(g["capped"] for g in games))
                           for k, games in rows.items()},
                  paired={f"{a}_vs_{b}": stats.paired_stats(wins[a], wins[b])
                          for a, b in combinations(KEYS, 2)},
                  s16=identity, games_sha256=hashlib.sha256(encode(hashes)).hexdigest())
    compact = dict(report, ckpt=str(ck.resolve(strict=True)))
    for k in KEYS:
        compact[k] = [dict(seed=s, won=w) for s,w in zip(SEEDS, wins[k], strict=True)]
        compact["summary_"+k] = report["summary"][k]
    return report, compact


def finish(root, v, report, compact, *, seconds=None):
    main, dashboard = root / f"eval-v{v}.json", root / f"eval_v{v}_192.json"
    if main.exists():
        saved = read(main)
        seconds = saved.pop("seconds")
        need(encode(saved) == encode(report), "Changed split report")
    if dashboard.exists():
        need(encode(read(dashboard)) == encode(compact), "Changed compact report")
    need(type(seconds) in (float,int) and math.isfinite(seconds) and seconds >= 0, "Invalid time")
    publish(dashboard, compact)
    publish(main, dict(report, seconds=seconds))
    return read(main)


def verify_reports(root, v, report, compact):
    saved = read(root / f"eval-v{v}.json")
    seconds = saved.get("seconds")
    need(type(seconds) in (float,int) and math.isfinite(seconds) and seconds >= 0
         and encode(saved) == encode(dict(report, seconds=seconds))
         and encode(read(root / f"eval_v{v}_192.json")) == encode(compact),
         "Panel readback mismatch")
    return saved


def dashboard_panel(root, report, panels15):
    """Call after readback. Use the actual split reader, bypassing only S15 discovery."""
    v = report["version"]
    path = Path(root) / f"eval-v{v}.json"
    need(encode(read(path)) == encode(report), "Unverified report")
    # Avoid a stale result from the live reader's lru_cache.
    load = panels15.load_panel.__wrapped__
    panel = load(path, v, report["checkpoint"], report["games_sha256"])
    need(panel["n"] == 192 and set(panel["stats"]) == set(KEYS)
         and all(panel[k] == report["summary"][k]["wins"] for k in KEYS),
         "Dashboard reader mismatch")
    return panel
