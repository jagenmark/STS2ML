"""Resource checks for single-process CPU diagnostics. Never modify a training run."""

from dataclasses import dataclass, field
from pathlib import Path
import time
import json

import pimc_boss_panel as panel

q, base, require = panel.q, panel.base, panel.require
HANDOFF = base.t.ROOT / "perf04-runs/main01.lock"
START_RAM = 5.5
STOP_RAM = 4.5
START_COMMIT = 8.25
STOP_COMMIT = 7.45
STOP_DISK = 17.8
LOG_LIMIT = 64 * 2**20


@dataclass
class Usage:
    """Sample the Python worker and its two dedicated hosts, excluding the learner."""

    samples: int = 0
    peak_private: int = 0
    peak_working_set: int = 0
    peak_log_bytes: int = 0
    min_free: list = field(default_factory=list)
    last_scan: float = -1.0
    processes: dict = field(default_factory=dict)

    def observe(self, live, free, logs, *, force=False):
        import psutil

        self.peak_log_bytes = max(self.peak_log_bytes, logs)
        self.min_free = list(map(min, self.min_free or free, free))
        now = time.monotonic()
        if force or now - self.last_scan >= 1:
            worker = psutil.Process()
            hosts = {p.pid: p for p in worker.children() if p.name().lower() == "dotnet.exe"}
            external = set()
            for proc in psutil.process_iter(["name"]):
                name = (proc.info["name"] or "").lower()
                if name == "league of legends.exe":
                    raise q.Paused("Machine in use")
                if name == "dotnet.exe" and proc.pid not in hosts:
                    external.add(proc.pid)
            if external != set(live.hosts) or len(hosts) > 2:
                raise q.Paused("Host allocation changed")
            self.processes = {worker.pid: worker, **hosts}
            self.last_scan = now
        if len(self.processes) != 3:
            return
        info = [p.memory_info() for p in self.processes.values()]
        self.samples += 1
        self.peak_private = max(self.peak_private, sum(m.private for m in info))
        self.peak_working_set = max(self.peak_working_set, sum(m.rss for m in info))

    def summary(self):
        return dict(
            samples=self.samples,
            peak_private_mib=round(self.peak_private / 2**20, 2),
            peak_working_set_sum_mib=round(self.peak_working_set / 2**20, 2),
            peak_log_mib=round(self.peak_log_bytes / 2**20, 2),
            min_free_gib=self.min_free,
        )


@dataclass(frozen=True)
class Live:
    pid: int
    created: float
    hosts: tuple
    usage: Usage = field(default_factory=Usage, compare=False)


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
    return all(
        r["available"] >= START_RAM * base.GIB and r["commit_free"] >= START_COMMIT * base.GIB
        for r in rows
    )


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


def check(live, temporary=None, *, starting=False, force=False):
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
    logs = 0
    if temporary is not None:
        logs = sum(p.stat().st_size for p in temporary.glob("*/engine.log"))
        if logs >= LOG_LIMIT:
            raise q.Paused("Private engine log budget reached")
    disk, ram, commit = base.resources()
    if (
        disk < STOP_DISK
        or ram < (START_RAM if starting else STOP_RAM)
        or commit < (START_COMMIT if starting else STOP_COMMIT)
    ):
        raise q.Paused(f"Live headroom {disk}, {ram}, {commit}")
    live.usage.observe(live, [disk, ram, commit], logs, force=force or starting)
