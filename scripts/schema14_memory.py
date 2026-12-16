"""Read-only Schema 14 memory sampling on 64-bit Windows. No Torch or simulators."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import struct
import time


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/public-ppo-schema14-v114-main"
GIB = 2 ** 30
APPLICATIONS = {"firefox.exe": "firefox", "discord.exe": "discord", "spotify.exe": "spotify",
                "league of legends.exe": "game", "leagueclient.exe": "client",
                "leagueclientux.exe": "client", "leagueclientuxrender.exe": "client"}


def _control_bytes(path, published=None):
    """Reopen atomically published files only when their identity changes."""
    for delay in (.01, .02, .04, None):
        try:
            if published is None:
                return path.read_bytes()
            # On Windows even a delete-sharing read handle can block a
            # replacement. Avoid reopening the destination every half-second.
            info = path.stat()
            key = info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size
            previous = published.get(path)
            if previous and info.st_ino and previous[0] == key:
                return previous[1]
            data = path.read_bytes()
            published[path] = key, data
            return data
        except PermissionError:
            # A replacement can also briefly deny an open. Never substitute
            # a previous pointer, tag or PID when the new read fails.
            if delay is None:
                raise
            time.sleep(delay)


def _processes(buf, used, *, created=None):
    """Read one SystemProcessInformation snapshot. Keep no user command lines."""
    offset = 0
    result = {}
    while True:
        if offset + 208 > used:
            raise ValueError("Short process entry")
        stride, _, resident = struct.unpack_from("<IIQ", buf, offset)
        name_len, _, name_ptr = struct.unpack_from("<HH4xQ", buf, offset + 56)
        pid, parent = struct.unpack_from("<QQ", buf, offset + 80)
        if created is not None:
            created[pid], = struct.unpack_from("<Q", buf, offset + 32)
        commit, = struct.unpack_from("<Q", buf, offset + 200)
        name = ""
        if name_len:
            start = name_ptr - ctypes.addressof(buf)
            if name_len % 2 or not (0 <= start <= used - name_len):
                raise ValueError("Invalid process name span")
            name = buf[start:start + name_len].decode("utf-16-le", "replace").lower()
        result[pid] = name, parent, resident, commit
        if not stride:
            return result
        if stride < 208:
            raise ValueError("Invalid process entry")
        offset += stride


def _owner(tag, pid, locked, table, created, previous):
    """Keep a known exiting learner until it leaves the process table."""
    if not pid or table.get(pid, ("",))[0] != "python.exe" or not created.get(pid):
        return None
    identity = tag, pid, created[pid]
    # Never pick up an unrelated reused PID after the exclusive lock closes.
    return identity if locked or identity == previous else None


def totals(table, supervisor):
    """Private working sets and private commit. Never sum RSS or shared mappings."""
    learner = {supervisor} if table.get(supervisor, ("",))[0] == "python.exe" else set()
    actors = {pid for pid, (name, parent, *_) in table.items()
              if parent in learner and name == "python.exe"}
    engines = {pid for pid, (name, parent, *_) in table.items()
               if parent in actors and name in ("dotnet.exe", "sts2headless.exe")}
    apps = {pid for pid, (name, *_) in table.items() if name in APPLICATIONS}
    present = sorted({APPLICATIONS[table[pid][0]] for pid in apps})

    def group(ids):
        return [len(ids), sum(table[i][2] for i in ids), sum(table[i][3] for i in ids)]

    return dict(learner=group(learner), workers=group(actors), hosts=group(engines),
                train=group(learner | actors | engines), apps=group(apps),
                game="game" in present, apps_present=present,
                all_private=group(table))


class GpuMemory:
    """Optional Windows performance counters. Never initialize a device or read VRAM."""

    class Item(ctypes.Structure):
        _fields_ = [("name", ctypes.c_wchar_p), ("status", ctypes.c_uint32), ("value", ctypes.c_int64)]

    FIELDS = ("Dedicated Usage", "Shared Usage", "Total Committed")

    def __init__(self):
        self.api = ctypes.windll.pdh
        self.query = ctypes.c_void_p()
        self.buffer = ctypes.create_string_buffer(1 << 20)
        self.counters = {}
        self._check(self.api.PdhOpenQueryW(None, None, ctypes.byref(self.query)))
        try:
            for kind in ("Adapter", "Process"):
                for name in self.FIELDS:
                    counter = ctypes.c_void_p()
                    path = fr"\GPU {kind} Memory(*)\{name}"
                    self._check(self.api.PdhAddEnglishCounterW(
                        self.query, path, None, ctypes.byref(counter)))
                    self.counters[kind, name] = counter
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _check(status):
        if status:
            raise OSError(f"PDH status {status & 0xffffffff:#x}")

    def close(self):
        if self.query:
            self.api.PdhCloseQuery(self.query)
            self.query = None

    def _values(self, handle, prefix):
        length, count = ctypes.c_uint32(len(self.buffer)), ctypes.c_uint32()
        # PDH_FMT_LARGE | PDH_FMT_NOSCALE. Raw byte counts, never rates.
        self._check(self.api.PdhGetFormattedCounterArrayW(
            handle, 0x1400, ctypes.byref(length), ctypes.byref(count), self.buffer))
        if not count.value * ctypes.sizeof(self.Item) <= length.value <= len(self.buffer):
            raise OSError("Invalid PDH array")
        items = ctypes.cast(self.buffer, ctypes.POINTER(self.Item))
        values = {}
        for i in range(count.value):
            entry = items[i]
            if entry.status not in (0, 1) or entry.value < 0:
                continue
            name = entry.name
            if name and name.startswith(prefix):
                adapter = name[len(prefix):]
                if adapter.startswith("luid_"):
                    values[adapter] = entry.value
        return values

    @staticmethod
    def pair(adapter, process):
        # The same memory may appear in both views. Keep each complete
        # adapter and its learner counters separate, even on a hybrid system.
        return {key:dict(adapter=[v[key] for v in adapter], learner=[v[key] for v in process])
                for key in sorted(set.intersection(*(set(v) for v in (*adapter, *process))))}

    def sample(self, pid):
        if not pid:
            return {}
        self._check(self.api.PdhCollectQueryData(self.query))
        return self.pair(*[[self._values(self.counters[kind, name], prefix) for name in self.FIELDS]
                           for kind, prefix in (("Adapter", ""), ("Process", f"pid_{pid}_"))])


class Windows:
    def __init__(self):
        if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
            raise RuntimeError("Requires 64-bit Windows")
        self.memory = (ctypes.c_ulonglong * 8)()
        self.memory[0] = 64
        self.buf = ctypes.create_string_buffer(1 << 20)
        self.kernel = ctypes.windll.kernel32
        self.query = ctypes.windll.ntdll.NtQuerySystemInformation
        self.owner = None
        self.published = {}
        # Check the x64 offsets against a second API in this process only.
        # Materialize the parser's Python arenas before taking that pair of
        # readings. The first process table can itself commit a new arena.
        self.processes()
        me = self.processes()[os.getpid()]
        times = [ctypes.c_ulonglong() for _ in range(4)]
        if not self.kernel.GetProcessTimes(ctypes.c_void_p(-1), *(ctypes.byref(t) for t in times)):
            raise ctypes.WinError()
        if self.created[os.getpid()] != times[0].value or not times[0].value:
            raise RuntimeError("Cannot verify process creation time")
        counters = ctypes.create_string_buffer(96)
        if not self.kernel.K32GetProcessMemoryInfo(ctypes.c_void_p(-1), counters, len(counters)):
            raise ctypes.WinError()
        private, working = struct.unpack_from("<QQ", counters, 72)
        if (struct.unpack_from("<I", counters)[0] != 96 or not min(working, private)
                or abs(me[2] - working) > 2**20 or abs(me[3] - private) > 2**20):
            raise RuntimeError("Cannot verify process memory counters")

    def processes(self):
        used = ctypes.c_ulong()
        while True:
            status = self.query(5, self.buf, len(self.buf), ctypes.byref(used))
            if status == 0:
                self.created = {}
                return _processes(self.buf, used.value, created=self.created)
            if status != -1073741820 or len(self.buf) >= 16 << 20:  # STATUS_INFO_LENGTH_MISMATCH
                raise OSError(f"Process sample failed with NTSTATUS {status}")
            self.buf = ctypes.create_string_buffer(2 * len(self.buf))

    def sample(self, run=RUN):
        watch = json.loads(_control_bytes(run / "watch-state.json", self.published))
        latest = json.loads(_control_bytes(run / "train/latest.json", self.published))["version"]
        try:
            owner = int(_control_bytes(run / "supervisor.pid"))
        except (ValueError, FileNotFoundError):
            owner = 0
        locked = (run.parent / "s14-cpu.lock").exists()
        table = self.processes()
        self.owner = _owner(watch["tag"], owner, locked, table, self.created, self.owner)
        owner = self.owner[1] if self.owner else 0
        if not self.kernel.GlobalMemoryStatusEx(ctypes.byref(self.memory)):
            raise ctypes.WinError()
        return dict(timestamp=time.time(), seconds=time.perf_counter(),
                    status=watch["status"], tag=watch["tag"], mode=watch["mode"],
                    latest=latest, pid=owner, cpu_lock=locked, available=self.memory[2], commit_free=self.memory[4],
                    **totals(table, owner))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-counters", action="store_true",
                        help="Also read the existing WDDM counters for the verified learner")
    parser.add_argument("--out", type=Path, help="New local JSONL file for a bounded sample window")
    parser.add_argument("--duration", type=int, default=3600)
    parser.add_argument("--interval", type=float, default=.5)
    args = parser.parse_args()
    sampler = Windows()
    gpu = GpuMemory() if args.gpu_counters else None
    if gpu is not None:
        import atexit
        atexit.register(gpu.close)

    def measure():
        row = sampler.sample()
        if gpu is not None:
            try:
                row["wddm"] = gpu.sample(row["pid"])
            except OSError:
                # Missing optional counters must not interrupt physical sampling.
                row["wddm"] = None
            row["wddm_delay_s"] = round(time.time()-row["timestamp"], 6)
        return row

    if not args.out:
        print(json.dumps(measure(), indent=2))
        return
    if not (1 <= args.duration <= 86400 and .2 <= args.interval <= 60):
        parser.error("Use a bounded window and 0.2 to 60 seconds between samples")
    import shutil
    if args.out.resolve().parent != (ROOT / "artifacts").resolve() or args.out.suffix != ".jsonl":
        parser.error("Use a new artifacts/*.jsonl path outside the training directory")
    end = time.monotonic() + args.duration
    with args.out.open("x", encoding="utf-8", buffering=1) as log:
        while time.monotonic() < end and not args.out.with_suffix(".stop").exists():
            if shutil.disk_usage(ROOT).free < 16 * GIB:
                break
            row = measure()
            print(json.dumps(row, separators=(",", ":")), file=log)
            if (row["available"] < 4 * GIB or row["commit_free"] < 7.5 * GIB
                    or row["status"] in ("pause", "fault", "safety", "watch-failure")):
                break
            idle = not row["pid"] and row["status"] == "memory-wait"
            time.sleep(max(args.interval, 5) if idle else args.interval)


if __name__ == "__main__":
    main()
