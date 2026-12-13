"""Resource checks for single-process CPU diagnostics. Never modify a training run."""

from dataclasses import dataclass
from pathlib import Path
import time
import json

import pimc_boss_panel as panel

q, base, require = panel.q, panel.base, panel.require
HANDOFF = base.t.ROOT / "perf04-runs/main01.lock"


@dataclass(frozen=True)
class Live:
    pid: int
    created: float
    hosts: tuple


def _supervisor(proc):
    cmd = proc.cmdline()
    for pos, part in enumerate(cmd[:-1]):
        if Path(part).name != "ppo_long.py":
            continue
        if cmd[pos + 1] == "_segment" or "--half-speed" in cmd:
            return False
        return (Path(proc.cwd()) / part).resolve() == (base.t.CODE / "ppo_long.py") and (
            Path(proc.cwd()) / cmd[pos + 1]
        ).resolve() == base.PAUSE.parent
    return False


def acquire(pid):
    import psutil

    require(
        not base.PAUSE.exists() and not HANDOFF.exists(),
        "No live allocation during a pause or handoff",
    )
    parent = psutil.Process(pid)
    require(_supervisor(parent), "Expected the live full-speed supervisor")
    all_hosts = set()
    for p in psutil.process_iter(["name"]):
        name = (p.info["name"] or "").lower()
        require(name != "league of legends.exe", "Machine in use")
        if name == "dotnet.exe":
            all_hosts.add(p.pid)
    mine = {p.pid for p in parent.children(recursive=True) if p.name().lower() == "dotnet.exe"}
    require(len(mine) == 24 and mine == all_hosts, "Busy, restarting or unexpected engine count")
    return Live(pid, parent.create_time(), tuple(sorted(mine)))


def admit(rows, age):
    """Use only the six immediately preceding samples of this supervisor segment."""
    require(0 <= age < 6 and len(rows) == 6, "Missing or stale supervisor readings")
    require(
        len({r["segment"] for r in rows}) == 1
        and all(r["groups"]["dotnet"]["count"] == 24 for r in rows)
        and all(0 < right["seconds"] - left["seconds"] < 6 for left, right in zip(rows, rows[1:])),
        "Not six consecutive full-speed readings",
    )
    return all(min(r["available"], r["commit_free"]) >= 8.25 * base.GIB for r in rows)


def enough_history():
    """One bounded read, no polling of the live log."""
    path = base.PAUSE.with_name("ram.jsonl")
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 32768))
        rows = [json.loads(line) for line in stream.read().splitlines()[-6:]]
    okay = admit(rows, time.time() - path.stat().st_mtime)
    print(
        "Recent samples (RAM, commit) GiB",
        [[round(r[k] / base.GIB, 3) for k in ("available", "commit_free")] for r in rows],
        "admit" if okay else "defer",
        flush=True,
    )
    return okay


def check(live, temporary=None):
    """No main writes. Release the two private hosts if a resource or owner changes."""
    import psutil

    if (
        base.PAUSE.exists()
        or HANDOFF.exists()
        or not psutil.pid_exists(live.pid)
        or psutil.Process(live.pid).create_time() != live.created
        or not set(live.hosts).issubset(psutil.pids())
    ):
        raise q.Paused("Main run changed")
    if temporary is not None:
        logs = sum(p.stat().st_size for p in temporary.glob("*/engine.log"))
        if logs >= 64 * 2**20:
            raise q.Paused("Private engine log budget reached")
    disk, ram, commit = base.resources()
    if disk < 17.8 or min(ram, commit) < 7.45:
        raise q.Paused(f"Live headroom {disk}, {ram}, {commit}")
