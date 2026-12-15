"""HUM-02. Frozen map, deterministic planned-slot coverage and CPU dispatch cost."""
from collections import Counter
import json
import random
import sys
from time import perf_counter
import psutil

from human_pool_check import ROOT, MAIN, check_other_jobs
from schema14_curriculum import Report, slot
from schema14_human_pool import HumanPool, live_pool, replacement_report


def measure():
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    proc.cpu_affinity([proc.cpu_affinity()[-1]])
    check_other_jobs()
    maps = {tuple(g): v for g, v in json.loads((ROOT/"shells-v11712.json").read_bytes())}
    base = proc.memory_info().private
    pool = live_pool(ROOT, reset="reset" in sys.argv) if "roster" in sys.argv else HumanPool.load(ROOT, bounded=True)
    allocated = proc.memory_info().private - base
    reports = (Report(), replacement_report(pool))
    costs = [0., 0.]
    counts = Counter()
    sources = {}
    seen = set()
    for generation in range(32):
        if (psutil.virtual_memory().available < 5.5*2**30 or (MAIN/"STOP").exists() or
                json.loads((MAIN/"watch-state.json").read_bytes())["status"] != "healthy"):
            raise RuntimeError("Yield to main")
        rng = random.Random(f"hum02-measure/{generation}")
        for lane in range(6):
            plan = []
            for j in range(57):
                group, mix = slot(rng)
                if mix:
                    kind = group[0] if group[1] == "Boss" else 0
                    plan.append((f"mix/{11712+generation}/{lane}/{j}", kind, maps[group],
                                 "mix", None, 0, 0, 0))
            for idx in ((0,1) if (lane+generation)%2 else (1,0)):
                report = reports[idx]
                report.reset_batch(plan)
                start = perf_counter()
                entries = [report.take(None) for _ in plan]
                costs[idx] += perf_counter()-start
                if idx:
                    for e in entries:
                        group = tuple(e["group"][:2])
                        counts["planned"] += 1
                        counts[group] += 1
                        if "human_source" in e:
                            counts["matched"] += 1
                            counts[group + ("matched",)] += 1
                            seen.add(e["human_source"])
            for source in pool.used:
                sources.setdefault(source,set()).add(generation)
    print("attempts",counts["planned"],"matched",counts["matched"],"snapshots",len(seen),
          "runs",len(sources),"peak uses",max(map(len,sources.values())))
    for act,room,n in maps:
        print(act,room,counts[act,room,"matched"],counts[act,room])
    print("per slot ms", [round(x*1000/counts["planned"],4) for x in costs],
          "index MiB",round(allocated/2**20,2))


if __name__ == "__main__":
    measure()
