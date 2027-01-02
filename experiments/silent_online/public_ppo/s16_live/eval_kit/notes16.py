"""Pure readers. Select only owner-pinned detailed exports. No training or server imports."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import panel16 as p
import reader16
from panel16 import need

ID = re.compile(r"s16-v([1-9][0-9]*)-(ema5m|ema|raw)-block1")
LABELS = {"raw":"Raw", "ema":"EMA", "ema5m":"EMA 5M"}


def verified(path, digest):
    data = p.safe(path).read_bytes()
    need(sha256(data).hexdigest() == digest, "Notes pin mismatch")
    result = json.loads(data, object_pairs_hook=p.unique)
    json.dumps(result, allow_nan=False)
    return result


def published(root, receipt):
    """S16 overview only, independent of S15 published(). No tensor load."""
    train = Path(root).absolute()/"train"
    pointer = p.read(train/"latest.s16.json")
    v = pointer["version"]
    need(type(v) is int and 0 < v < 10**9 and pointer == dict(version=v,receipt=receipt), "Stale latest")
    ck = train/f"trained-v{v}.s16.pt"
    meta = verified(ck.with_suffix(".json"), receipt)
    c = meta["contract"]
    need(c["schema"] == 16 and c["format"] == "schema16.trained-scratch.v1"
         and c["clock"]["version"] == v and p.safe(ck).stat().st_size == meta["bytes"] > 0,
         "Stale trained receipt")
    return v, meta["sha256"]


def review(path, expected, *, job_pin, receipt):
    # No S16 cloud job is implied. Require an explicit receipt-bound future schema.
    data = verified(path, job_pin)
    v = data["version"]
    need(data["schema"] == 16 and data["job_id"] == path.stem and data["status"] == expected
         and data["receipt"] == receipt and type(v) is int and 0 < v < 10**9,
         "Invalid S16 review")
    return v


def index():
    path = os.getenv("STS2_NOTES_S16_INDEX")
    pin = os.getenv("STS2_NOTES_S16_SHA256")
    if not path and not pin:
        return dict(schema=16, entries={}, panels=[])
    need(path and pin and Path(path).is_absolute(), "Incomplete S16 Notes configuration")
    index = verified(Path(path),pin)
    need(index["schema"] == 16 and type(index["entries"]) is dict, "Wrong S16 catalog")
    return index


def catalog():
    return index()["entries"]


def inspect_entry(ident, spec):
    match = ID.fullmatch(ident)
    need(match and Path(spec["root"]).is_absolute(), "Invalid S16 id or root")
    v, key = int(match[1]), match[2]
    root = p.safe(Path(spec["root"]))
    folder = p.safe(root/"ema-eval"/ident)
    path = folder/"summary.json"
    detail = verified(path,spec["summary"])
    receipt = verified(root/"train"/f"trained-v{v}.s16.json",spec["receipt"])
    report = verified(root/f"eval-v{v}.json",spec["report"])
    need(receipt["contract"]["schema"] == detail["schema"] == 16
         and receipt["contract"]["format"] == "schema16.trained-scratch.v1"
         and receipt["contract"]["clock"]["version"] == report["version"] == v
         and detail["checkpoint"] == f"v{v}" and detail["weights"] == key
         and detail["sha256"] == report["checkpoint"] == receipt["sha256"]
         and detail["panel_sha256"] == spec["report"]
         and detail["receipt"] == report["s16"]["receipt"] == spec["receipt"]
         and detail["actor_sha256"] == report["s16"]["actors"][key]
         and detail["policy"] == "greedy" and detail["panel"] == "S15_BLOCK1"
         and detail["runtime"] == "schema16-bf16-abi2"
         and detail["act_list"] == "seeded" and detail["seeds"] == 192
         and report["seeds"] == list(p.SEEDS), "Mismatched S16 catalog entry")
    return root, folder, v, key, report, detail


def entries():
    for ident, spec in catalog().items():
        root, folder, v, key, _, detail = inspect_entry(ident,spec)
        path = folder/"summary.json"
        mtime = path.stat().st_mtime_ns
        meta = dict(id=ident, schema=16, checkpoint=f"v{v}", weights=key, act_list="seeded",
                    label=f"S16 v{v} · {LABELS[key]} · Block 1 · 192 frön",
                    evaluated_at=detail["evaluated_at"], revision=spec["summary"])
        yield mtime,(16,v,list(LABELS).index(key)),meta,path,None


def routes(ident, spec):
    """Validate all ordered hashes before menu aggregation or single-seed display."""
    root, folder, v, key, report, detail = inspect_entry(ident,spec)
    receipts = json.loads(p.safe(folder/"receipts.json").read_bytes(), object_pairs_hook=p.unique)
    need(len(receipts) == len(p.SEEDS), "Incomplete receipts")
    hashes = []
    for i, (seed,row) in enumerate(zip(p.SEEDS,receipts,strict=True)):
        game = p.safe(folder/"games"/(seed+".json"))
        route = p.safe(folder/"routes"/(seed+".json"))
        raw = route.read_bytes()
        hashes.append([p.digest(game),sha256(raw).hexdigest()])
        data = json.loads(raw, object_pairs_hook=p.unique)
        ref = p.read(root/f"paired-v{v}"/f"block1-{key}-{i:03}.json")
        p.check_game((seed,i,key), ref, report["s16"])
        need(data["checkpoint"] == ident and data["seed"] == seed == row["seed"]
             and p.encode(data["receipt"]) == p.encode(row)
             and type(row["win"]) is bool and type(row["steps"]) is int
             and row["status"] == ("step_limit" if ref["capped"] else "terminal")
             and (row["win"],row["steps"],row["step_limit"]) == (ref["won"],ref["steps"],ref["capped"]),
             "Route drift")
    need(sha256(p.encode(hashes)).hexdigest() == detail["files_sha256"], "Changed route files")
    return folder, receipts


def routed_root(ident):
    folder, _ = routes(ident,catalog()[ident])
    return folder.parent.parent


def panels(specs):
    import panels15
    seen = {}
    for ident,spec in specs.items():
        root,folder,v,key,report,detail = inspect_entry(ident,spec)
        signature = (root,spec["report"],spec["receipt"])
        if v in seen:
            need(seen[v] == signature, "Conflicting S16 histories")
            continue
        seen[v] = signature
        row = reader16.history(root,v,expected_receipt=spec["receipt"],
                               expected_report=spec["report"],panels15=panels15)
        yield dict(row,schema=16,id=f"s16-v{v}-block1")


def trends(reports, specs):
    """Keep S16 trend baselines separate. Use the same public route measurements."""
    import route_trends15 as rt
    models = json.loads(rt.CATALOG.read_bytes())["models"]
    previous = {}
    for panel in reports:
        v = panel["version"]
        current = {}
        for arm,stats in panel["stats"].items():
            ident = f"s16-v{v}-{arm}-block1"
            if ident not in specs:
                continue
            folder, receipts = routes(ident,specs[ident])
            summary = verified(folder/"summary.json",specs[ident]["summary"])
            rows = {}
            n = 0
            for receipt in receipts:
                seed = receipt["seed"]
                row = rt.measure(json.loads((folder/"routes"/(seed+".json")).read_bytes()),models)
                n += row["rewards"]
                if receipt["status"] == "terminal" and row["clear"]:
                    rows[seed] = row
            need(n == summary["card_reward"]["by_act"]["1"]["decisions"], "Missing route rewards")
            if not rows:
                continue
            current[arm] = rows
            result = stats["routes"] = rt.describe(list(rows.values()))
            if arm in previous:
                old,before = previous[arm]
                result.update(previous=old,change=rt.paired(rows,before))
            previous[arm] = v,rows
        if "raw" in current and "ema5m" in current:
            for a,b in (("raw","ema5m"),("ema5m","raw")):
                panel["stats"][a]["routes"]["other"] = rt.paired(current[a],current[b])
    return reports


def freeze(specs):
    """Offline only. Caller pins returned canonical bytes outside the dashboard process."""
    import panels15
    ordered = sorted(panels(specs), key=lambda x:x["version"])
    rows = trends(list(panels15.paired_history(ordered)),specs)
    return p.encode(dict(schema=16,entries=specs,panels=rows))
