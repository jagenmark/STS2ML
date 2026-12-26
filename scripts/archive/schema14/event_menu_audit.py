"""Refresh EVENT-03 from the two v29440 route panels and direct fixtures."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

root = Path("artifacts/public-ppo-schema14-v114-main")
out = Path("docs/evidence")
read = lambda p: json.loads(p.read_bytes())
fixture = {x["event"]: x for x in map(json.loads, (out / "event-menu-probe.jsonl").read_text().splitlines())}
ancient = {x["id"][6:] for x in read(root / "ema-eval-v29440.json")["ancients"]}
events = set(fixture) | ancient | {"THE_ARCHITECT"}
assert len(events) == 71
counts = defaultdict(Counter)
positions = Counter()
choices = defaultdict(Counter)
for mode in ("v29440", "v29440-greedy"):
    files = sorted((root / "ema-eval" / mode / "routes").glob("S14_EVAL_*.json"))
    assert len(files) == 192
    for path in files:
        route = read(path)
        for act in route["acts"].values():
            for visit in act["visits"]:
                seen = set()
                for step in visit.get("steps", []):
                    m = route["menus"][step["menu"]]
                    if m["phase"] != "event_choice":
                        continue
                    e = m["event"].removeprefix("EVENT.")
                    assert e in events, e
                    c = counts[e]
                    opts = m["options"]
                    assert all(o["kind"] == "choose_option" for o in opts)
                    ids = [o["id"] for o in opts]
                    p = step["p"]
                    n = step.get("count", 1)
                    if len(opts) == 1:
                        c["forced"] += n
                        continue
                    c["menus"] += n
                    c["visits"] += int(e not in seen)
                    seen.add(e)
                    c["repeat_id"] += n * (len(set(ids)) < len(ids))
                    c["tie"] += n * (p.count(max(p)) > 1)
                    c["flat"] += n * (max(p) == min(p))
                    c["near_certain"] += n * (max(p) >= .99)
                    if e == "THE_FUTURE_OF_POTIONS":
                        positions[mode, len(opts), step["pick"]] += n
                    for i, ident in enumerate(ids):
                        k = choices[e, ident]
                        k["offered_slots"] += n
                        k["chosen"] += n * (i == step["pick"])
                        k["unique_top"] += n * (p[i] == max(p) and p.count(max(p)) == 1)


def save(name, cols, rows):
    with (out / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(cols.split())
        writer.writerows(rows)


def audit(e):
    data = fixture.get(e, {})
    rows = data.get("rows", [])
    raw = data.get("raw", [])
    projected = [{k: v for k, v in r.items() if k.startswith("vars.")} for r in rows]
    lost = {k for a, b in zip(raw, projected, strict=True) for k, v in (a or {}).items()
            if v is not None and "vars." + k.lower() not in b and k.lower() != "drinkrandompotion"}
    keys = sorted({k[5:] for r in projected for k in r})
    kind = "ancient" if e in ancient else "terminal" if e == "THE_ARCHITECT" else data["decision"]
    same = len(rows) >= 2 and all(r == projected[0] for r in projected)
    return [e, kind, *[counts[e][k] for k in fields], len(rows), int(same),
            " ".join(keys), " ".join(sorted(lost))]


fields = "visits menus forced repeat_id tie flat near_certain".split()
save("event-audit.csv", "event kind " + " ".join(fields) + " fixture_rows same_vars retained missing",
     [audit(e) for e in sorted(events)])
save("event-options.csv", "event option offered_slots chosen unique_top",
     [[e, opt, c["offered_slots"], c["chosen"], c["unique_top"]] for (e, opt), c in sorted(choices.items())])
print(positions)
assert sum(x["menus"] for x in counts.values()) == 3593
assert sum(x["repeat_id"] for x in counts.values()) == counts["THE_FUTURE_OF_POTIONS"]["flat"] == 46
assert sum(x["flat"] for x in counts.values()) == 46
assert sum(x["chosen"] for x in choices.values()) == 3593
assert len(choices) == 273
assert sum(audit(e)[-1] != "" for e in events) == 19
assert sum(audit(e)[-3] for e in events) == 56
x = fixture["THE_FUTURE_OF_POTIONS"]
assert x["logits"][0] == x["logits"][1] and x["rows"][0] == x["rows"][1]
assert positions["v29440-greedy", 2, 0] == 25
assert sum(len(audit(e)[-1].split()) for e in events) == 45
with (out / "event-catalog.md").open(encoding="utf8") as f:
    ids = [line.split("|")[1].strip() for line in f if line.startswith("| ")][2:]
assert sorted(ids) == sorted(events), set(events).symmetric_difference(ids)
