"""Offline HUM-02 supply audit. Match the fixed map and slot fixture without engine calls."""
from collections import Counter
import json
import random

from human_roster import ROOT, accepted, source_slot
from schema14_bank import unpack
from schema14_curriculum import slot
from schema14_human_pool import HumanPool, live_pool, roster
from schema14_macro import vocabulary


def late_assignment(requests, pool, generation):
    # Reassign only sources in this generation's original phase. Reserve
    # their entire game across all acts. Scarce elite matches go first.
    pools = {}
    for nonce, room, floor in requests:
        matches = {}
        for lane in range(6):
            key = (6*(generation % 4)+lane, 3, room.lower(), floor)
            matches.update(pool.index.get(key, ()))
        pools[nonce] = matches
    used = {}
    picked = {}
    for nonce, room, floor in sorted(requests, key=lambda x: (x[1] != "Elite",len(pools[x[0]]),x[0])):
        rng = random.Random("hum02-late/" + nonce)
        games = sorted(pools[nonce].keys() - used.keys())
        if games:
            run = rng.choice(games)
            used[run] = nonce
            picked[nonce] = json.loads(rng.choice(pools[nonce][run]))
    return picked


def audit():
    maps = {tuple(g):sum(map(len,json.loads(unpack(p)[1].text)["map_point_history"]))
            for g,p in json.loads((ROOT/"shells-v11712.json").read_bytes())}
    ids = {json.loads(k)[2] for k in vocabulary()[0] if k.startswith('["str", "enchantment_state.id", ')}
    late = [r for r in accepted(enchanted=True) if r["act"] == 3 and r["room"] != "boss"]
    for room in ("monster","elite"):
        subset = [r for r in late if r["room"] == room]
        print(room, len(subset), len({r["run_id"] for r in subset}))
    early = [json.loads(line) for i in range(6) for line in roster(ROOT, i).splitlines()
             if json.loads(line)["act"] != 3]
    pool = HumanPool(early+late, [], bounded=True, static_ids=ids)
    baseline = live_pool(ROOT)
    totals = Counter()
    reuse = Counter()
    for g in range(32):
        rng = random.Random(f"hum02-measure/{g}")
        gen = 11712+g
        draws = []
        for lane in range(6):
            for j in range(57):
                group, mix = slot(rng)
                if mix:
                    draws.append((f"mix/{gen}/{lane}/{j}", *group[:2], maps[group]))
        requests = [(n,r,f) for n,a,r,f in draws if a == 3]
        shared = late_assignment(requests, pool, gen)
        assert len(shared) == len({row["run_id"] for row in shared.values()})
        for nonce, room, floor in requests:
            totals[room,"requests"] += 1
            if nonce in shared:
                r = shared[nonce]
                assert r["room"] == room.lower() and abs(floor-r["floor"]) <= 2
                assert source_slot(r["run_id"])//6 == gen % 4
                totals[room,"shared"] += 1
                reuse[r["run_id"]] += 1
        for name, index in (("current",baseline),("static",pool),("shared",pool)):
            used = {r["run_id"] for r in shared.values()} if name == "shared" else set()
            for nonce, act, room, floor in draws:
                if act == 3 and name == "shared":
                    continue
                bucket = (6*(gen % 4)+int(nonce.split("/")[2]),act,room.lower(),floor)
                games = [run for run,_ in index.index.get(bucket,()) if run not in used]
                if games:
                    used.add(random.Random("hum02-v1/"+nonce).choice(games))
                    totals[room if act == 3 else "early",name] += 1
    print(totals, "max reuse", max(reuse.values()), "distinct",len(reuse))


if __name__ == "__main__":
    audit()
