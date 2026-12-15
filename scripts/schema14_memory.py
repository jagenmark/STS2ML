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


def _processes(buf, used):
    """Read one SystemProcessInformation snapshot. Keep no user command lines."""
    offset = 0
    result = {}
    while True:
        if offset + 208 > used:
            raise ValueError("Short process entry")
        stride, _, resident = struct.unpack_from("<IIQ", buf, offset)
        name_len, _, name_ptr = struct.unpack_from("<HH4xQ", buf, offset + 56)
        pid, parent = struct.unpack_from("<QQ", buf, offset + 80)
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


class Windows:
    def __init__(self):
        if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
            raise RuntimeError("Requires 64-bit Windows")
        self.memory = (ctypes.c_ulonglong * 8)()
        self.memory[0] = 64
        self.buf = ctypes.create_string_buffer(1 << 20)
        self.kernel = ctypes.windll.kernel32
        self.query = ctypes.windll.ntdll.NtQuerySystemInformation
        # Check the x64 offsets against a second API in this process only.
        me = self.processes()[os.getpid()]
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
                return _processes(self.buf, used.value)
            if status != -1073741820 or len(self.buf) >= 16 << 20:  # STATUS_INFO_LENGTH_MISMATCH
                raise OSError(f"Process sample failed with NTSTATUS {status}")
            self.buf = ctypes.create_string_buffer(2 * len(self.buf))

    def sample(self, run=RUN):
        watch = json.loads((run / "watch-state.json").read_bytes())
        latest = json.loads((run / "train/latest.json").read_bytes())["version"]
        try:
            owner = int((run / "supervisor.pid").read_bytes())
        except (ValueError, FileNotFoundError):
            owner = 0
        if not (run.parent / "s14-cpu.lock").exists():
            owner = 0
        table = self.processes()
        if not self.kernel.GlobalMemoryStatusEx(ctypes.byref(self.memory)):
            raise ctypes.WinError()
        return dict(timestamp=time.time(), seconds=time.perf_counter(),
                    status=watch["status"], tag=watch["tag"], mode=watch["mode"],
                    latest=latest, pid=owner, available=self.memory[2], commit_free=self.memory[4],
                    **totals(table, owner))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New local JSONL file for a bounded sample window")
    parser.add_argument("--duration", type=int, default=3600)
    parser.add_argument("--interval", type=float, default=.5)
    args = parser.parse_args()
    sampler = Windows()
    if not args.out:
        print(json.dumps(sampler.sample(), indent=2))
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
            row = sampler.sample()
            print(json.dumps(row, separators=(",", ":")), file=log)
            if (row["available"] < 4 * GIB or row["commit_free"] < 7.5 * GIB
                    or row["status"] in ("pause", "fault", "safety", "watch-failure")):
                break
            idle = not row["pid"] and row["status"] == "memory-wait"
            time.sleep(max(args.interval, 5) if idle else args.interval)


if __name__ == "__main__":
    main()
