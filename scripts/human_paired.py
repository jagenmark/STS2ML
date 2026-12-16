"""Paired greedy HUM-02 check on frozen maps. CPU only, one simulator."""
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import psutil

from perf06_helper import check_other_jobs
from schema14_curriculum import bank_practice, generate
from schema14_env import Lane, _COMBAT_RUNTIME
from schema14_human_pool import live_pool, replacement_report, roster
from schema14_main import MODE_MANIFEST, MACRO_MANIFEST, actor_dll, guard
from schema14_private import build_private_vocab
from schema14_save import SaveCache

ROOT = Path("artifacts/human-decks")
RUN = Path("artifacts/public-ppo-schema14-v114-main")
RARE = set("PHANTOM_BLADES UP_MY_SLEEVE TACTICIAN MEMENTO_MORI REFLEX WELL_LAID_PLANS BLADE_OF_INK FAN_OF_KNIVES".split())


def cases(count):
    sources = {}
    for i in range(6):
        for line in roster(ROOT, i, reset=True).splitlines():
            row = json.loads(line)
            sources[sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()] = row["run_id"]
    pool = live_pool(ROOT, reset=True)
    maps = [(g, s) for g, s in json.loads((ROOT/"shells-v11712.json").read_bytes()) if g[0] >= 2]
    used = set()
    sizes = [0]*len(maps)
    for gen in range(64):
        for lane in range(6):
            for j, (g, payload) in enumerate(maps):
                if sizes[j] >= count:
                    continue
                entry = generate(payload, f"mix/{gen}/{lane}/{j}")
                chain = g == [3, "Boss", 1]
                if chain:
                    entry["chain"] = True
                data = json.loads(entry["synthetic_save"]["load"]["json"])
                candidate = pool.scenario(entry, sum(map(len, data["map_point_history"])), first_boss=chain)
                if candidate is None:
                    continue
                request, pin = candidate
                if sources[pin] in used:
                    continue
                used.add(sources[pin])
                sizes[j] += 1
                entry.update(synthetic_save=request, human_source=pin)
                yield g, entry
        if min(sizes) == count:
            return
    raise RuntimeError(sizes)


def actor(version):
    import torch
    from schema14_ema_archive import load_ema
    from schema14_heads import PublicPolicy
    from schema14_model import PublicTrunk
    from schema14_native import NativeActor
    from schema14_packed import Encoder
    torch.set_num_threads(1)
    assert not torch.version.cuda and not torch.version.hip
    saved = load_ema(RUN/f"ema-archive/v{version}.pt")
    t, c = saved["training"], saved["contract"]
    assert t["version"] == version and t["manifest"] == (MACRO_MANIFEST if version == 11840 else MODE_MANIFEST)
    with torch.device("meta"):
        trunk = PublicTrunk(len(c["vocab"]), **c["shape"])
        policy = PublicPolicy(trunk.width)
    weights = {k.removeprefix("actor."): v for k,v in t["ema"].items() if k.startswith("actor.")}
    return NativeActor(actor_dll(t["manifest"]), trunk, policy, behavior=weights), Encoder(c["vocab"])


def fight(practice, entry, model, mode, check):
    from schema14_actions import encode_actions
    from schema14_public import encode_public
    c = practice.c
    lane = c.env
    if not practice.start(entry):
        raise ValueError("Invalid opening")
    audit = lane._host.request(dict(cmd="perf06_audit"))
    assert audit["type"] == "private_audit"
    start = entry["digest"], audit
    net, encoder = model
    for step in range(512):
        if step % 12 == 0:
            check()
        frame = c._frame
        public = encode_public(frame.state)
        public["mode"] = mode
        menu = encode_actions(frame.state, frame.actions, public)
        _, logits = net.encode_and_score(encoder, public, menu)
        c._frame = practice.transition(frame, lane.step(frame.actions[int(logits.argmax())]))
        if not practice.active:
            end = c._frame
            assert not end.step_limit
            player = end.state.get("player") or {}
            return start, dict(won=end.won, second=practice.second is not None, steps=step+1,
                               hp=player.get("hp") if end.won else 0)
    raise RuntimeError("Limit")


def summarize(rows):
    from math import comb
    from statistics import mean
    for label, subset in [("all", rows), ("rare", [r for r in rows if r["rare"]]),
                          ("other", [r for r in rows if not r["rare"]])] + [
            (list(g), [r for r in rows if tuple(r["group"]) == g])
            for g in sorted({tuple(r["group"]) for r in rows})]:
        print(label, len(subset))
        for key in ("full", "practice"):
            pairs = [(r["old"], r[key]) for r in subset]
            gained = sum(b["won"] and not a["won"] for a,b in pairs)
            lost = sum(a["won"] and not b["won"] for a,b in pairs)
            n = gained + lost
            prob = min(1., 2*sum(comb(n,k) for k in range(min(gained,lost)+1))/2**n)
            diffs = [b["hp"]-a["hp"] for a,b in pairs if a["won"] and b["won"]
                     and None not in (a["hp"],b["hp"])]
            print(key, sum(a["won"] for a,b in pairs), sum(b["won"] for a,b in pairs),
                  "gains/losses", gained, lost, "p", round(prob,4),
                  "common HP", len(diffs), round(mean(diffs),2) if diffs else None,
                  "second", sum(a["second"] for a,b in pairs), sum(b["second"] for a,b in pairs))


def main():
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    proc.cpu_affinity([proc.cpu_affinity()[-1]])
    def watch():
        for attempt in range(4):
            try:
                return json.loads((RUN/"watch-state.json").read_bytes())
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(.025)

    tag = watch()["tag"]
    start = time.monotonic()

    def check():
        w = watch()
        free = guard()
        if (w["tag"] != tag or w["status"] != "healthy" or (RUN/"STOP").exists()
                or (RUN/"paired-evals/cpu.lock").exists() or time.monotonic()-start > 150
                or free["ram"] < 5.5 or free["commit"] < 9 or free["disk"] < 17):
            raise RuntimeError("Yield to main")

    panel = list(cases(20))
    if sys.argv[1] == "plan":
        from collections import Counter
        print(len(panel), Counter(x["id"] for _, e in panel for x in
              json.loads(e["synthetic_save"]["load"]["json"])["players"][0]["deck"]
              if x["id"][5:] in RARE))
        return
    timeline = sys.argv[1] == "timeline"
    version = 15120 if timeline else int(sys.argv[1])
    path = ROOT/f"paired-v11840-v{version}.jsonl"
    if timeline:
        reference = {r["pin"]: r for r in map(json.loads, path.read_bytes().splitlines())}
        assert len(reference) == len(panel)
        path = ROOT/"timeline-11840-13056-14080-15120.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []
    done = {row["pin"] for row in rows}
    assert len(done) == len(rows) and done <= {e["human_source"] for _,e in panel}
    if len(done) == len(panel):
        return summarize_timeline(rows) if timeline else summarize(rows)
    check()
    check_other_jobs()
    old, new = actor(11840), actor(version)
    arms = [("old",old,1), ("full",new,1), ("practice",new,0)]
    if timeline:
        arms = [("old",old,1), ("v13056",actor(13056),1), ("v14080",actor(14080),1), ("full",new,1)]
    vocab = build_private_vocab(_COMBAT_RUNTIME, combat_v2=True)
    report = replacement_report(live_pool(ROOT, 0, reset=True))
    check()
    with tempfile.TemporaryDirectory() as work, closing(Lane.fast18b(
            work, combat_v2=True, save_bundle=Path("artifacts/perf06-map1").resolve(),
            audit=True, desktop=True)) as lane, path.open("a") as out:
        c = SimpleNamespace(env=lane, lane=0, _trajectory=0, private_vocab=vocab)
        practice = bank_practice()(c, [], report, openings=True, cache=SaveCache())
        for i, (g, entry) in enumerate(panel):
            pin = entry["human_source"]
            if pin in done:
                continue
            deck = json.loads(entry["synthetic_save"]["load"]["json"])["players"][0]["deck"]
            row = dict(pin=pin, group=g, rare=sorted({x["id"][5:] for x in deck} & RARE))
            opening = None
            for name, net, mode in arms[::1 if i%2 else -1]:
                check()
                actual, row[name] = fight(practice, deepcopy(entry), net, mode, check)
                if opening is not None and actual != opening:
                    raise ValueError("Opening mismatch")
                opening = actual
            if timeline:
                for key in ("group", "old", "full"):
                    if reference[pin][key] != row[key]:
                        raise ValueError(f"Original panel mismatch at {i} in {key}")
            print(json.dumps(row), file=out, flush=True)
            rows.append(row)
            if i%12 == 0:
                print(i+1, time.monotonic()-start, flush=True)
    return summarize_timeline(rows) if timeline else summarize(rows)


def summarize_timeline(rows):
    from statistics import mean
    labels = ("old", "v13056", "v14080", "full")
    tags = {}
    for lane in range(6):
        for line in roster(ROOT, lane, reset=True).splitlines():
            source = json.loads(line)
            pin = sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
            tags[pin] = {x["id"].removeprefix("CARD.") for x in source["deck"]} | {
                x.removeprefix("RELIC.") for x in source["relics"]}
    cohorts = ["WELL_LAID_PLANS", "RUNIC_PYRAMID", "TOOLS_OF_THE_TRADE",
               "BLADE_DANCE", "ACCURACY", "CALCULATED_GAMBLE",
               "BLADE_DANCE ACCURACY", "REFLEX TACTICIAN CALCULATED_GAMBLE"]
    for label, subset in [("all", rows), ("rare", [r for r in rows if r["rare"]]),
                          ("other", [r for r in rows if not r["rare"]])] + [
            (list(g), [r for r in rows if tuple(r["group"]) == g])
            for g in sorted({tuple(r["group"]) for r in rows})] + [
            (name, [r for r in rows if tags[r["pin"]].intersection(name.split())])
            for name in cohorts]:
        shared = [r for r in subset if all(r[k]["won"] and r[k]["hp"] is not None for k in labels)]
        print(label, len(subset), "wins", [sum(r[k]["won"] for r in subset) for k in labels],
              "gains/losses", sum(r["full"]["won"] and not r["old"]["won"] for r in subset),
              sum(r["old"]["won"] and not r["full"]["won"] for r in subset),
              "shared", len(shared), "hp",
              [round(mean(r[k]["hp"] for r in shared), 2) for k in labels] if shared else [])


if __name__ == "__main__":
    main()
