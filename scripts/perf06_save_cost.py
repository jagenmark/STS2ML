"""Bound the cache and wire cost on archived private maps. Never starts a host."""
import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import zlib

from perf06_bench import ART, clock, finish, setup, summary

ARCHIVE = ART / "schema13-pilots"
SOURCES = ("feedback-v17920/inputs2", "feedback-v18560/inputs2", "feedback-v18816/inputs")


def read(path):
    wire = path.read_bytes()
    item = json.loads(zlib.decompress(wire))
    text = zlib.decompress(base64.b64decode(item["save"], validate=True)).decode("utf-8")
    data = json.loads(text)
    slots = item["relics"]
    if (item["prefix"][0].get("action") != "select_map_node" or
            not all(len(s) in (2, 3) for s in slots)):
        raise ValueError("Expected map relic statuses and a map action")
    state = dict(context=dict(act=data["current_act_index"] + 1),
                 player=dict(relics=[dict(id=s[0], status=s[1]) for s in slots]))
    # An unrecorded counter is unknown, even when the public display was zero.
    reply = dict(success=True, save_json=text, melted_counters=[s[2] if len(s) == 3 else None for s in slots])
    return (hashlib.sha256(wire).hexdigest(), item, data,
            (reply, SimpleNamespace(state=state), data["rng"]["seed"], item["prefix"][0], 0))


def cost(check):
    from schema14_env import _codec
    from schema14_save import SaveCache, validate

    encode = _codec().json.encode
    stats, sources, cache = Counter(), {}, SaveCache()
    samples = {k: [] for k in ("validate_cycles", "validate_ns", "encode_cycles", "encode_ns",
                                "text_bytes", "request_bytes", "retain_ns")}
    ticks = clock()
    for part in SOURCES:
        ids = []
        for i, path in enumerate(sorted((ARCHIVE/part).glob("root*.z"))):
            if i % 16 == 0:
                check()
            sha, job, data, args = read(path)
            ids.append(sha)
            stats["examined"] += 1
            stats["melted"] += any(flag["name"] == "IsMelted" and flag["value"] is True
                for item in data["players"][0]["relics"]
                for flag in (item.get("props") or {}).get("bools") or ())
            stats["raw_negative_odds"] += any(x < 0 for x in data["odds"].values())
            t, c = time.perf_counter_ns(), ticks()
            saved = validate(*args)
            samples["validate_cycles"].append(ticks() - c)
            samples["validate_ns"].append(time.perf_counter_ns() - t)
            if saved is None:
                stats["unsupported"] += 1
                continue
            if (saved.text != args[0]["save_json"] or [list(x) for x in saved.relics] != job["relics"]):
                raise ValueError("Lossy re-encoding")
            samples["text_bytes"].append(sys.getsizeof(saved.text))
            ticket = dict(prefix=[saved.command], seed=saved.seed)
            start = time.perf_counter_ns()
            cache.put(ticket, saved)
            samples["retain_ns"].append(time.perf_counter_ns() - start)
            t, c = time.perf_counter_ns(), ticks()
            packet = encode(saved.request())
            samples["encode_cycles"].append(ticks() - c)
            samples["encode_ns"].append(time.perf_counter_ns() - t)
            samples["request_bytes"].append(len(packet))
        if not ids:
            raise ValueError("Missing archive")
        sources[part] = dict(count=len(ids), sha256=hashlib.sha256("".join(ids).encode()).hexdigest())
    return dict(counts=dict(stats), inputs=sources, cache=dict(cache.stats),
                samples={k: dict(summary(v), maximum=max(v)) for k, v in samples.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    guard, readings = setup()
    from schema14_cpu import private_dir
    folder = private_dir(args.folder)
    report = cost(guard)
    guard()
    finish(folder, "archived-cost", report, readings)
    print(report["counts"], report["cache"])
