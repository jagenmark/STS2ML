"""Summarize CROSS-01 with paired seed resampling. Run with the CPU venv."""
from collections import Counter
import csv
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/public-ppo-schema15-v114-main"
DATA = ROOT / "artifacts/s15-cross-v512"
DEST = ROOT / "docs/evidence/cross01"
ARMS = ("00", "0R", "R0", "RR", "0E", "E0", "EE")


def read(path):
    return json.loads(path.read_bytes())


def write(name, rows):
    with (DEST / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def encounter(fight):
    act, floor, room, ident, ctx = fight
    if room == "Boss":
        second = act == 3 and floor == 16
        ident = ctx["second_boss_id"] if second else ctx["boss"]["id"]
        if act == 3:
            room += "2" if second else "1"
    return act, room, ident.replace("MONSTER.", "")


def telemetry(row):
    fights = row["fights"]
    act, floor, room, enemy, decision, ctx = row["last"]
    death = None
    if not row["won"] and not row.get("capped"):
        if enemy and fights and fights[-1][:3] == [act, floor, room]:
            death = encounter(fights[-1])
        else:
            death = (act, room, "unresolved_" + decision)
    rests = Counter()
    cards = Counter()
    for phase, kind, args, option in row["choices"]:
        if phase == "rest_site":
            rests[option["option_id"] if option else kind] += 1
        if phase == "card_reward":
            cards[kind] += 1
    return death, rests, cards


def pct(x, n):
    return round(100*x/n, 3)


def describe(arm, rows, encounters):
    n = len(rows)
    rests, cards = Counter(), Counter()
    for row in rows:
        death, r, c = telemetry(row)
        rests.update(r)
        cards.update(c)
        for fight in row["fights"]:
            encounters.setdefault(encounter(fight), Counter())[arm+"_seen"] += 1
        if death:
            encounters.setdefault(death, Counter())[arm+"_deaths"] += 1
    wins = sum(r["won"] for r in rows)
    a2, a3 = [sum(bool(r[f"act{i}_entry"]) for r in rows) for i in [2,3]]
    data = dict(arm=arm, wins=wins, win_pct=pct(wins,n), act2=a2, act3=a3,
                clear1=pct(a2,n), clear2=pct(a3,a2), clear3=pct(wins,a3))
    for act in (2,3):
        entries = [r[f"act{act}_entry"] for r in rows if r[f"act{act}_entry"]]
        for k in entries[0]:
            data[f"a{act}_{k}"] = round(mean(x[k] for x in entries)*(100 if k=="hp_pct" else 1),3)
    for act in (1,2,3):
        data[f"elite{act}"] = sum(f[0]==act and f[2]=="Elite" for r in rows for f in r["fights"])
    data["elites_per_run"] = round(sum(data[f"elite{i}"] for i in (1,2,3))/n,3)
    for room in ("Monster","Elite","Boss","Boss1","Boss2"):
        for metric in ("seen","deaths"):
            data[room+"_"+metric] = sum(v[arm+"_"+metric] for k,v in encounters.items() if k[1]==room)
    return dict(data, caps=sum(r["capped"] for r in rows), rest_total=rests.total(), smith=rests["SMITH"], heal=rests["HEAL"],
                smith_pct=pct(rests["SMITH"],rests.total()), heal_pct=pct(rests["HEAL"],rests.total()),
                smith_vs_heal_pct=pct(rests["SMITH"],rests["SMITH"]+rests["HEAL"]),
                reward_total=cards.total(),skip=cards["skip_card_reward"],
                skip_pct=pct(cards["skip_card_reward"],cards.total()),
                take=cards["select_card_reward"], alternative=cards["choose_card_reward_alternative"],
                retries=sum(r["retries"] for r in rows),
                macro=sum(r["routed"].get("macro",0) for r in rows),
                combat=sum(r["routed"].get("combat",0) for r in rows))


def _pack_wins(w):
    if len(ARMS) > 8 or type(w) is not dict:
        return None
    lanes = np.zeros((192, 8), dtype=np.uint8)
    for i, arm in enumerate(ARMS):
        x = w[arm]
        if type(x) is not np.ndarray or x.shape != (192,) or x.dtype != np.int8:
            return None
        if x.min() < 0 or x.max() > 1:
            return None
        lanes[:, i] = x
    return lanes.view(np.uint64).ravel()


def _bootstrap_totals(w, indices):
    # Each byte sums to at most 192, so no carry can reach another arm.
    # Use the same native byte order for packing and unpacking.
    packed = _pack_wins(w) if indices.shape[1] == 192 else None
    totals = {arm: np.empty(len(indices), dtype=np.int16) for arm in ARMS}
    for start in range(0, len(indices), 1000):
        chunk = slice(start, start + 1000)
        idx = indices[chunk]
        if packed is None:
            for arm in ARMS:
                totals[arm][chunk] = w[arm][idx].sum(axis=1, dtype=np.int16)
        else:
            sums = packed[idx].sum(axis=1).view(np.uint8).reshape(-1, 8)
            for i, arm in enumerate(ARMS):
                totals[arm][chunk] = sums[:, i]
    return totals


def contrasts(w):
    # All contrasts are linear. Resample each arm once on the same paired
    # indices and combine integer totals before dividing by the panel size.
    # Keep one RNG call. Splitting int16 draws can discard buffered bits.
    indices = np.random.default_rng(15192).integers(0, 192, (50000, 192), dtype=np.int16)
    totals = _bootstrap_totals(w, indices)
    del indices

    def estimate(x, draws):
        lo, hi = np.percentile(draws / 192 * 100, [2.5, 97.5])
        return dict(pp=round(float(x.mean()*100),4),low=round(float(lo),4),high=round(float(hi),4))
    pairs, effects = [], []
    for b,a in combinations(ARMS,2):
        x = w[a]-w[b]
        plus,minus = int(sum(x>0)),int(sum(x<0))
        m = plus+minus
        p = min(1,2*sum(math.comb(m,j) for j in range(min(plus,minus)+1))/2**m)
        pairs.append(dict(arm=a,ref=b,**estimate(x, totals[a] - totals[b]),gains=plus,losses=minus,exact_p=round(p,8)))

    def factorial(panel, k):
        base, macro, combat, both = [panel[a] for a in ("00", k+"0", "0"+k, k+k)]
        return {"macro": (macro-base+both-combat)/2,
                "combat": (combat-base+both-macro)/2,
                "interaction": both-macro-combat+base}

    for k in "RE":
        draws = factorial(totals, k)
        for label, x in factorial(w, k).items():
            effects.append(dict(actor=k, effect=label, **estimate(x, draws[label])))
    return pairs,effects



def tables(summary, encounters, pairs, effects):
    lines = ["# CROSS-01 results", "",
             "Read each arm as macro then combat. 0 is v0, R is v512 raw and E is v512 EMA. "
             "All arms played the same 192 seeds. See [methods and incident review](README.md).", ""]

    def table(title, header, rows):
        lines.extend(["## " + title, "", "| " + " | ".join(header) + " |",
                      "| " + " | ".join(["---"] + ["---:"]*(len(header)-1)) + " |"])
        for row in rows:
            lines.append("| " + " | ".join(str(x) for x in row) + " |")
        lines.append("")

    def interval(r):
        return f"{r['pp']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}]"

    table("Conditional act conversions", ["Arm","Act 2","Act 3","Wins","Win %","Clear 1 %","Clear 2 %","Clear 3 %"],
          ([r[k] for k in ("arm","act2","act3","wins","win_pct","clear1","clear2","clear3")] for r in summary))
    table("Factorial estimates in percentage points", ["Version","Effect","Estimate [95% CI]"],
          ([r["actor"],r["effect"],interval(r)] for r in effects))
    table("Paired win differences in percentage points", ["Arm","Reference","Difference [95% CI]","Gains","Losses","Exact p"],
          ([r["arm"],r["ref"],interval(r),r["gains"],r["losses"],f"{r['exact_p']:.5g}"] for r in pairs))
    for act in (2,3):
        table(f"Act {act} entry means", ["Arm","HP","Max HP","HP %","Gold","Deck","Upgraded","Relics","Potions"],
              ([r["arm"]]+[f"{r[f'a{act}_'+k]:.2f}" for k in
                           ("hp","max_hp","hp_pct","gold","deck_size","upgraded","relics","potions")] for r in summary))
    table("Elite encounters by act and rest choices", ["Arm","Act 1","Act 2","Act 3","Elites/run","Rest decisions","Smith %","Heal %"],
          ([r[k] for k in ("arm","elite1","elite2","elite3","elites_per_run","rest_total","smith_pct","heal_pct")] for r in summary))
    table("Card rewards", ["Arm","Decisions","Taken","Alternatives","Skipped","Skip %"],
          ([r[k] for k in ("arm","reward_total","take","alternative","skip","skip_pct")] for r in summary))
    table("Deaths by room", ["Arm","Caps","Normal","Elite","Act 1-2 bosses","Act 3 first","Act 3 second"],
          ([r["arm"],r["caps"]]+[r[k+"_deaths"] for k in ("Monster","Elite","Boss","Boss1","Boss2")] for r in summary))
    for act in (1,2,3):
        table(f"Act {act} deaths / encounters with at least one death", ["Room","ID or opening roster",*ARMS],
              ([room,ident.replace("+"," + ").replace("_"," ").title()]+
               [str(v[k+"_deaths"])+"/"+str(v[k+"_seen"]) for k in ARMS]
               for (a,room,ident),v in sorted(encounters.items())
               if a==act and any(v[k+"_deaths"] for k in ARMS)))
    (DEST/"results.md").write_text("\n".join(lines),encoding="utf8")


def main():
    ref = read(RUN/"eval_v512_192.json")
    assert len(set(ref["seeds"])) == len(ref["seeds"]) == 192
    for ckpt in (RUN/"train").glob("v*.pt"):
        with ckpt.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != read(ckpt.with_suffix(".json"))["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {ckpt}")
    DEST.mkdir(exist_ok=True)
    by_arm, encounters, summary = {}, {}, []
    outcomes = [dict(seed=s) for s in ref["seeds"]]
    for arm in ARMS:
        rows = [read(DATA/f"{arm}-{i:03}.json") for i in range(192)]
        for i,r in enumerate(rows):
            assert r["seed"] == ref["seeds"][i]
            if r["capped"]:
                assert not r["won"] and r["steps"] == 3000
            assert sum(r["routed"].values()) == r["steps"]
            if arm == "00":
                assert r["won"] == ref["v0_wins"][i]
            if arm in ("RR","EE"):
                baseline = ref["raw" if arm=="RR" else "ema"][i]
                assert all(r[k]==v for k,v in baseline.items())
            outcomes[i][arm] = int(r["won"])
        by_arm[arm] = np.array([int(r["won"]) for r in rows],dtype=np.int8)
        summary.append(describe(arm,rows,encounters))
        assert sum(v[arm+"_deaths"] for v in encounters.values()) == 192-int(by_arm[arm].sum())-summary[-1]["caps"]
    pairs,effects = contrasts(by_arm)
    tables(summary,encounters,pairs,effects)
    write("outcomes",outcomes)
    write("summary",summary)
    write("paired",pairs)
    write("effects",effects)
    write("encounters",[dict(act=a,room=b,encounter=c,**{
        k+s:v[k+s] for k in ARMS for s in ("_seen","_deaths")})
        for (a,b,c),v in sorted(encounters.items())])


if __name__ == "__main__":
    main()
