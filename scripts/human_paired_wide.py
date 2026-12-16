"""Expanded matched HUM-02 evaluation. One eligible late inventory per source game."""
from collections import Counter
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import sys
import tempfile
import time
from types import SimpleNamespace

import psutil

import human_paired as hp
from schema14_human_pool import HumanPool, source_slot
from schema14_macro import vocabulary

PATH = hp.ROOT / "wide-11840-15120-v1.jsonl"
MIDDLE = hp.ROOT / "wide-13056-14080-v1.jsonl"


def pin(row):
    return sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def plan():
    ids = {json.loads(k)[2] for k in vocabulary()[0] if k.startswith('["str", "enchantment_state.id", ')}
    pool = HumanPool.load(hp.ROOT, static_ids=ids, reset=True)
    pilot = {r["pin"] for r in map(json.loads, (hp.ROOT/"paired-v11840-v15120.jsonl").read_bytes().splitlines())}
    chosen = {}
    seen = set()
    eligible = 0
    for g, payload in json.loads((hp.ROOT/"shells-v11712.json").read_bytes()):
        act, room, _ = g
        if act < 2:
            continue
        entry = hp.generate(payload, "mix/0/0/0")
        floor = sum(map(len, json.loads(entry["synthetic_save"]["load"]["json"])["map_point_history"]))
        chain = g == [3, "Boss", 1]
        for run, rows in pool.groups[act, room.lower()].items():
            for row in rows:
                if abs(row["floor"] - floor) > (0 if chain else 2):
                    continue
                eligible += 1
                key = pin(row)
                if key in pilot:
                    seen.add(run)
                tags = sorted({c["id"][5:] for c in row["deck"]} | {r[6:] for r in row["relics"]})
                rank = (not chain, "RUNIC_PYRAMID" not in tags, "WELL_LAID_PLANS" not in tags,
                        "TOOLS_OF_THE_TRADE" not in tags, -act, room == "Monster", key)
                if run not in chosen or rank < chosen[run][0]:
                    chosen[run] = rank, g, payload, floor, row, tags
    assert len(seen) == len(pilot) == 120
    panel = []
    for run, (rank, g, payload, floor, row, tags) in chosen.items():
        meta = dict(pin=rank[-1], group=g, tags=tags, heldout=source_slot(run) is None,
                    pilot_source=run in seen)
        panel.append((meta, payload, floor, row))
    print("eligible snapshots", eligible, "runs", len(panel))
    return sorted(panel, key=lambda x: (not x[0]["heldout"], "RUNIC_PYRAMID" not in x[0]["tags"],
                                         x[0]["group"] != [3,"Boss",1], x[0]["pin"]))


def recipe(item):
    meta, payload, floor, row = item
    ticket = hp.generate(payload, "mix/0/0/0")
    chain = meta["group"] == [3,"Boss",1]
    if chain:
        ticket["chain"] = True
    pool = HumanPool([], [], reset=True)
    pool.groups[row["act"], row["room"]][row["run_id"]] = [row]
    request, key = pool.scenario(ticket, floor, first_boss=chain)
    assert key == meta["pin"]
    return dict(ticket, synthetic_save=request, human_source=key)



class Yield(Exception):
    pass


def window():
    try:
        w = json.loads((hp.RUN/"watch-state.json").read_bytes())
        free = hp.guard()
        if (w["status"] != "healthy" or (hp.RUN/"STOP").exists()
                or (hp.RUN/"paired-evals/cpu.lock").exists()
                or free["ram"] < 6 or free["commit"] < 10 or free["disk"] < 17):
            raise Yield()
        f = max((hp.RUN/"train").glob("metrics-*.jsonl"), key=lambda p:p.stat().st_mtime)
        if time.time()-f.stat().st_mtime > 45:
            raise Yield()
        with f.open("rb") as h:
            h.seek(max(0, f.stat().st_size-131072))
            x = json.loads(h.readlines()[-1])
        if (x["memory_mode"] != "full" or x["version"]-int(f.name.split("-")[1])<3
                or not 2 <= x["version"]%64 < 60):
            raise Yield()
        return w["tag"]
    except (OSError, json.JSONDecodeError):
        raise Yield() from None


def play(panel, done, models, path, versions):
    tag = window()
    def check():
        if window() != tag:
            raise Yield()
    hp.check_other_jobs()
    if not models:
        models.update(old=hp.actor(versions[0]), full=hp.actor(versions[1]))
    vocab = hp.build_private_vocab(hp._COMBAT_RUNTIME, combat_v2=True)
    report = hp.replacement_report(hp.live_pool(hp.ROOT, 0, reset=True))
    check()
    hp.check_other_jobs()
    with tempfile.TemporaryDirectory() as work, closing(hp.Lane.fast18b(
            work, combat_v2=True, save_bundle=Path("artifacts/perf06-map1").resolve(),
            audit=True, desktop=True)) as lane, path.open("a") as out:
        c = SimpleNamespace(env=lane, lane=0, _trajectory=0, private_vocab=vocab)
        practice = hp.bank_practice()(c, [], report, openings=True, cache=hp.SaveCache())
        for i, item in enumerate(panel):
            meta = item[0]
            key = meta["pin"]
            if key in done:
                continue
            entry = recipe(item)
            row = dict(meta)
            opening = None
            for name in list(models)[::1 if i%2 else -1]:
                check()
                actual, row[name] = hp.fight(practice, deepcopy(entry), models[name], 1, check)
                if opening is not None and actual != opening:
                    raise ValueError(f"Opening mismatch at {i}")
                opening = actual
            print(json.dumps(row), file=out, flush=True)
            done[key] = row
            if len(done)%25 == 0:
                print(len(done), time.strftime("%H:%M:%S"))


def summary(rows):
    from math import comb
    from statistics import mean
    def report(label, rs):
        if not rs:
            return
        a, b = ([r[k]["won"] for r in rs] for k in ("old","full"))
        gains = sum(y and not x for x,y in zip(a,b))
        losses = sum(x and not y for x,y in zip(a,b))
        n = gains+losses
        p = min(1., 2*sum(comb(n,i) for i in range(min(gains,losses)+1))/2**n)
        hp_diff = [r["full"]["hp"]-r["old"]["hp"] for r in rs if r["old"]["won"] and r["full"]["won"]
                   and None not in (r["old"]["hp"],r["full"]["hp"])]
        print(label,len(rs),sum(a),sum(b),gains,losses,round(p,5),len(hp_diff),
              round(mean(hp_diff),2) if hp_diff else None)
    report("all",rows)
    report("heldout",[r for r in rows if r["heldout"]])
    report("outside pilot",[r for r in rows if not r["pilot_source"]])
    for g in sorted({tuple(r["group"]) for r in rows}):
        report(g,[r for r in rows if tuple(r["group"])==g])
    for t in ["WELL_LAID_PLANS","RUNIC_PYRAMID","TOOLS_OF_THE_TRADE","BLADE_DANCE ACCURACY",
              "REFLEX TACTICIAN CALCULATED_GAMBLE"]:
        report(t,[r for r in rows if set(t.split()).intersection(r["tags"])])
    print("second",[sum(r[k]["second"] for r in rows) for k in ("old","full")])


def timeline(panel):
    def read(path):
        data = list(map(json.loads, path.read_bytes().splitlines()))
        result = {r["pin"]: r for r in data}
        if len(result) != len(data):
            raise ValueError("Duplicate inventory")
        return result

    ends, mid = read(PATH), read(MIDDLE)
    pilot = read(hp.ROOT / "timeline-11840-13056-14080-15120.jsonl")
    keys = {m["pin"] for m, *_ in panel}
    if keys != ends.keys() or keys != mid.keys():
        raise ValueError("Incomplete panel")
    rows = []
    labels = ("old", "v13056", "v14080", "full")
    for meta, *_ in panel:
        key = meta["pin"]
        if any(r[k] != v for r in (ends[key], mid[key]) for k,v in meta.items()):
            raise ValueError("Different source metadata")
        row = dict(ends[key], v13056=mid[key]["old"], v14080=mid[key]["full"])
        if key in pilot and any(row[k] != pilot[key][k] for k in (*labels, "group")):
            raise ValueError("Pilot replay mismatch")
        rows.append(row)
    print("pilot replays", len(keys.intersection(pilot)))
    print("versions 11840 13056 14080 15120")
    groups = {"all": rows, "heldout": [r for r in rows if r["heldout"]],
              "outside pilot": [r for r in rows if not r["pilot_source"]],
              "elite": [r for r in rows if r["group"][1]=="Elite"],
              "chain": [r for r in rows if r["group"]==[3,"Boss",1]]}
    for tag in ("WELL_LAID_PLANS", "RUNIC_PYRAMID", "TOOLS_OF_THE_TRADE",
                "BLADE_DANCE ACCURACY", "REFLEX TACTICIAN CALCULATED_GAMBLE"):
        groups[tag] = [r for r in rows if set(tag.split()).intersection(r["tags"])]
    for name, subset in groups.items():
        print(name,len(subset),[sum(r[k]["won"] for r in subset) for k in labels])
    print("reached second", [sum(r[k]["second"] for r in rows) for k in labels])
    summary(rows)


def main():
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    proc.cpu_affinity([proc.cpu_affinity()[-1]])
    panel = plan()
    print(Counter(tuple(m["group"]) for m,*_ in panel))
    print(Counter(t for m,*_ in panel for t in m["tags"] if t in ("RUNIC_PYRAMID","WELL_LAID_PLANS","TOOLS_OF_THE_TRADE")))
    if sys.argv[1:] == ["timeline"]:
        return timeline(panel)
    if sys.argv[1:] not in ([], ["run"], ["middle"], ["middle", "run"]):
        raise SystemExit("usage: human_paired_wide.py [middle] [run] | timeline")
    middle = "middle" in sys.argv
    path, versions = (MIDDLE, (13056, 14080)) if middle else (PATH, (11840, 15120))
    print("versions", versions)
    rows = list(map(json.loads,path.read_bytes().splitlines())) if path.exists() else []
    done = {r["pin"]:r for r in rows}
    expected = {m["pin"]:m for m,*_ in panel}
    assert len(done)==len(rows) and len(expected)==len(panel)
    for k,r in done.items():
        assert all(r[field]==v for field,v in expected[k].items())
    if "run" in sys.argv:
        models = {}
        deadline = time.monotonic()+1200
        while len(done)<len(panel) and time.monotonic()<deadline:
            try:
                play(panel,done,models,path,versions)
            except Yield:
                if (hp.RUN/"STOP").exists():
                    break
                time.sleep(6)
    print("completed",len(done),"/",len(panel))
    summary(list(done.values()))


if __name__ == "__main__":
    main()
