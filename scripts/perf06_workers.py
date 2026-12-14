"""PERF-06. Read OS counters for the eight Schema 14 workers, then audit offline.

Use the supervisor PID and child creation order only. No stack reads, memory
reads, injected code, host commands, or writes to the training directory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics as stats
import time

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "artifacts/public-ppo-schema14-v114-main"
GROUPS = 8


def resources():
    import ctypes
    import psutil
    import shutil
    with (MAIN / "ram.jsonl").open("rb") as f:
        f.seek(max(0, f.seek(0, 2)-8192))
        sample = json.loads(f.read().splitlines()[-1])
    # A journal is intentionally sparse. Check instantaneous Windows limits too.
    mem = (ctypes.c_ulonglong * 8)()
    mem[0] = ctypes.sizeof(mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
        raise OSError("Memory guard unavailable")
    memory = min(mem[2], sample["available"]) / 2**30
    commit = min(mem[4], sample["commit_free"]) / 2**30
    disk = shutil.disk_usage(ROOT).free / 2**30
    if (memory < 5.5 or commit < 8.5 or disk < 17 or (MAIN/"STOP").exists() or
            time.time()-(MAIN/"ram.jsonl").stat().st_mtime > 38 or
            psutil.Process().nice() != psutil.BELOW_NORMAL_PRIORITY_CLASS):
        raise RuntimeError(f"Yield to main. Free RAM {memory:.2f}, commit {commit:.2f}, disk {disk:.2f} GiB")
    return sample["segment"], memory, commit, disk


def capture(path):
    import psutil

    def children(proc, n):
        items = sorted(proc.children(), key=lambda p: p.create_time())
        if len(items) != n or len({p.create_time() for p in items}) != n:
            raise RuntimeError("Cannot infer group order")
        return items

    def read(proc):
        io = proc.io_counters()
        cpu = proc.cpu_times()
        return [round(cpu.user + cpu.system, 6), io.read_count, io.write_count, io.read_bytes, io.write_bytes]

    segment = resources()[0]
    parent = psutil.Process(int((MAIN/"supervisor.pid").read_text()))
    workers = children(parent, GROUPS)
    hosts = [children(w, 3) for w in workers]
    if not all(p.name() == "dotnet.exe" for group in hosts for p in group):
        raise RuntimeError("Unexpected topology")
    start = time.perf_counter()
    with path.open("x", encoding="utf-8") as out:
        print(json.dumps(dict(segment=segment, workers=[w.pid for w in workers],
                             hosts=[[p.pid for p in hs] for hs in hosts])), file=out)
        for i in range(661):
            time.sleep(max(0, start+i*.20-time.perf_counter()))
            if i % 5 == 0 and resources()[0] != segment:
                raise RuntimeError("Training segment changed")
            t = time.perf_counter()
            readings = [[read(w), *[read(p) for p in group]] for w, group in zip(workers, hosts, strict=True)]
            print(json.dumps([t, readings, time.perf_counter()-t], separators=(",", ":")), file=out)
    print("Elapsed seconds and observer CPU seconds", time.perf_counter()-start, time.process_time())


def summarize(raw, trace):
    """Use complete start-to-start intervals inside the counter window."""
    header, *samples = [json.loads(line) for line in raw.splitlines()]
    if (len(samples) != 661 or len(header["workers"]) != GROUPS or len(header["hosts"]) != GROUPS or
            any(len(group) != 3 for group in header["hosts"]) or
            any(len(g) != GROUPS or any(len(w) != 4 for w in g) for _, g, _ in samples)):
        raise ValueError("Incomplete sample")
    t0, tn = samples[0][0], samples[-1][0]
    spacing = [b[0]-a[0] for a, b in zip(samples, samples[1:])]
    if min(spacing) <= 0 or max(spacing) > .5:
        raise ValueError("Interrupted sampling")
    rows = [r for r in trace if t0 <= r["learner_start"] < tn]
    if (len(rows) < 3 or len({r["manifest"] for r in rows}) != 1 or
            len({r["practice_rule"] for r in rows}) != 1 or
            len({r.get("practice_selector") for r in rows}) != 1 or
            len({r["horizon"] for r in rows}) != 1 or
            any(r["version"] != rows[0]["version"]+i or r["unique"] != r["rows"] or
                r["rows"] != 24*r["horizon"] or r["practice_rejected"] or
                not 0 < r["practice_rows"] <= 3*r["horizon"] or not r["learner_bf16"] or
                r["policy_lag"] != 1 or (r["horizon"], r["optimizer_steps"]) not in
                ((1024, 12), (2048, 24)) for i, r in enumerate(rows))):
        raise ValueError("Review journal and practice coverage")
    # At a save, prefetch is intentionally absent. Do not mix the drain
    # with a paired collection, even though its time belongs in the total.
    pairs = [(r, s) for r, s in zip(rows, rows[1:])
             if (r["version"] + 1) % 64 and s["version"] != 4516]
    if not pairs:
        raise ValueError("No overlapped intervals")
    intervals = []
    for r, s in pairs:
        start, end = r["learner_start"], s["learner_start"]
        obs = [x for x in samples if start <= x[0] < end]
        if len(obs) < 3:
            raise ValueError("Insufficient sampling coverage")
        groups = []
        for j in range(GROUPS):
            def values(k, pos):
                return [x[1][j][k][pos] for x in obs]

            def delta(k, pos):
                v = values(k, pos)
                if any(b < a for a, b in zip(v, v[1:])):
                    raise ValueError("Counter reset")
                return v[-1] - v[0]

            def last_read(k):
                counts = values(k, 1)
                return max(x[0]-start for x, u, v in zip(obs[1:], counts, counts[1:]) if v > u)

            groups.append(dict(cpu_s=[delta(k, 0) for k in range(4)],
                               last_read_s=[last_read(k) for k in range(4)],
                               host_read_bytes=[delta(k, 3) for k in (1, 2, 3)]))
        intervals.append(dict(learner_version=r["version"], collected_version=s["version"],
                              seconds=end-start, groups=groups))
    means = []
    for j in range(GROUPS):
        group = [i["groups"][j] for i in intervals]
        def avg(name):
            return [stats.fmean(values) for values in zip(*(g[name] for g in group), strict=True)]
        ends = [g["last_read_s"] for g in group]
        means.append(dict(worker=j, cpu_s=avg("cpu_s"), last_read_s=avg("last_read_s"),
                          host_read_bytes=avg("host_read_bytes"),
                          tail_s=stats.fmean(t[1]-max(t[2:]) for t in ends)))
    seconds = rows[-1]["learner_start"]-rows[0]["learner_start"]
    total = sum(r["unique"] for r in rows[:-1])
    tails = [[max(g["last_read_s"][1:]) for g in i["groups"]] for i in intervals]
    gaps = [max(t[:3])-max(t[3:]) for t in tails]
    return dict(segment=header["segment"], raw_sha256=hashlib.sha256(raw).hexdigest(),
                journal_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                first_start=rows[0]["version"], last_start=rows[-1]["version"], decisions=total,
                horizon=rows[0]["horizon"], optimizer_steps=rows[0]["optimizer_steps"],
                elapsed=seconds, dps=total/seconds, mean_update=stats.fmean(r["update_seconds"] for r in rows[:-1]),
                span=tn-t0, max_spacing=max(spacing), max_scan=max(x[2] for x in samples),
                practice_rule=rows[0]["practice_rule"], practice_episodes=sum(s["practice_episodes"] for r, s in pairs),
                selector=rows[0].get("practice_selector"), paired_intervals=len(pairs),
                practice_rows=sum(r["practice_rows"] for r in rows[:-1]),
                last_host_in_practice_group=sum(g > 0 for g in gaps), ties=gaps.count(0),
                finish_margin_s=gaps,
                means=means, observations=intervals)


def window(segment, start, end):
    """Completed learner-start intervals and an independent fresh-episode reconciliation.

    Read only the requested segment. Include endings after the last interval
    to cover games that straddle the cut. For a live segment those receipts
    can still be outstanding, so report unresolved rows explicitly.
    """
    import re
    if not re.fullmatch("[0-9a-f]{32}", segment) or not 0 <= start < end:
        raise ValueError("Invalid segment or range")

    def read(kind, through):
        source, = (MAIN/"train").glob(f"{kind}-*-{segment}.jsonl")
        with source.open("rb") as file:
            for line in file:
                if not line.endswith(b"\n"):
                    break
                record = json.loads(line)
                if start <= record["version"] <= through:
                    yield record
                elif record["version"] > through:
                    break

    records = list(read("metrics", end))
    if (len(records) != end-start+1 or
            len({(r["manifest"], r["horizon"], r.get("practice_selector"),
                  r.get("practice_rule"), r.get("practice_openings")) for r in records}) != 1):
        raise ValueError("Incomplete or mixed training window")
    rows = records[:-1]
    horizon = rows[0]["horizon"]
    for i, r in enumerate(records):
        if (r["version"] != start+i or r["unique"] != r["rows"] or r["rows"] != 24*horizon
                or not r["learner_bf16"] or r["policy_lag"] != 1
                or (horizon, r["optimizer_steps"]) not in ((1024, 12), (2048, 24))
                or not 0 <= r["practice_rows"] <= 3*horizon):
            raise ValueError("Invalid training receipt")
    spans = [b["learner_start"]-a["learner_start"] for a,b in zip(rows, records[1:], strict=True)]
    if min(spans) <= 0:
        raise ValueError("Unexpected clock order")
    total = sum(r["unique"] for r in rows)
    seconds = records[-1]["learner_start"]-records[0]["learner_start"]
    reserved = 3*horizon*len(rows)
    practice = [r["practice_rows"] for r in rows]
    deficits = [3*horizon-n for n in practice]
    games = []
    # The trainer writes only fresh episodes here. Its cap is 3000 steps.
    for game in read("episodes", end + 2):
        if game["lane"] >= 3:
            continue
        if game.get("practice") or not 0 <= game["offset"] < horizon or not 0 < game["steps"] <= 3000:
            raise ValueError("Bad fresh episode")
        stop = (game["version"]-start)*horizon + game["offset"] + 1
        begin = stop-game["steps"]
        if begin < len(rows)*horizon:
            games.append((game["lane"], begin, stop))
    for lane in range(3):
        pairs = sorted((a,b) for k,a,b in games if k == lane)
        if any(c < b for (_,b),(c,_) in zip(pairs, pairs[1:])):
            raise ValueError("Overlapping games")
    found = [sum(max(0, min(b, (j+1)*horizon)-max(a, j*horizon)) for _,a,b in games)
             for j in range(len(rows))]
    if any(n > d for n,d in zip(found, deficits, strict=True)):
        raise ValueError("Fresh episodes exceed observed deficit")
    return dict(segment=segment, start=start, end_exclusive=end, horizon=horizon, updates=len(rows),
                journal_sha256=hashlib.sha256(json.dumps(records, sort_keys=True,
                                                        separators=(",", ":")).encode()).hexdigest(),
                decisions=total, seconds=seconds, dps=total/seconds, mean_s=stats.fmean(spans),
                median_s=stats.median(spans), learner_s=stats.fmean(r["update_seconds"] for r in rows),
                max_interval_s=max(spans), max_interval_from_version=start+spans.index(max(spans)),
                practice_rows=sum(practice), reserved=reserved, practice_fraction=sum(practice)/total,
                practice_episodes=sum(x["practice_episodes"] for x in rows),
                rejected=sum(x["practice_rejected"] for x in rows),
                underfilled=sum(d > 0 for d in deficits), fresh_rows=sum(found),
                unmatched=sum(deficits)-sum(found), fresh_by_lane=[sum(k == j for k,_,_ in games) for j in range(3)],
                fresh_last_quarter_starts=sum(a % horizon >= 3*horizon/4 for _,a,_ in games),
                start_before=sum(a < 0 for _,a,_ in games),
                end_after=sum(b > len(rows)*horizon for _,_,b in games))


if __name__ == "__main__":
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summarize", action="store_true")
    mode.add_argument("--window", nargs=3, metavar=("SEGMENT", "FIRST", "END_EXCLUSIVE"))
    args = parser.parse_args()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    psutil.Process().cpu_affinity([max(psutil.Process().cpu_affinity())])
    if args.window:
        if args.path:
            parser.error("--window reads journals only")
        segment, first, end = args.window
        print(json.dumps(window(segment, int(first), int(end)), indent=2))
        raise SystemExit(0)
    if not args.path:
        parser.error("Provide a private file path")
    path = args.path.resolve()
    if path.parent.parent != ROOT/"artifacts" or not path.parent.name.startswith("perf06-"):
        parser.error("Use a new private file under artifacts/perf06-*")
    if args.summarize:
        data = path.read_bytes()
        segment = json.loads(data.splitlines()[0])["segment"]
        log, = (MAIN/"train").glob(f"metrics-*-{segment}.jsonl")
        journal = [json.loads(line) for line in log.read_bytes().splitlines()]
        print(json.dumps(summarize(data, journal), indent=2))
    else:
        capture(path)
