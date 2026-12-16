"""Audit one opt-in 14-collection capture. Recorded times overlap, never sum the columns."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean


def summarize(path):
    def read(group, seq):
        row = json.loads((path/f"{group}-{seq:02}.json").read_bytes())
        if row["sequence"] != seq or row["group"] != group or row["start"] >= row["end"]:
            raise ValueError(f"Bad group/sequence {group}/{seq}")
        return row

    parent, groups, last = [], [[] for _ in range(8)], Counter()
    versions, modes, saving = [], set(), set()
    for seq in range(2, 16):
        p = read("parent", seq)
        versions.append(p["version"])
        calls, elapsed = p["calls"], p["elapsed"]
        if (calls.get("receive_decode") != 8 or
                sorted(x["group"] for x in p["arrivals"]) != list(range(8))):
            raise ValueError("Incomplete worker arrivals")
        observations = []
        for j in range(8):
            w = read(j, seq)
            modes.add((w["candidate"], w["single"], w["count"]))
            c, t = w["calls"], w["elapsed"]
            hosts = w["hosts"]
            saves = w.get("saves", {})
            if j < 3:
                saving.add("saves" in w)
            elif "saves" in w:
                raise ValueError("Unexpected map captures outside practice groups")
            for cmd, metric in (("capture", "captures"), ("save", "restores")):
                if c.get(cmd + "_send", 0) != c.get(cmd + "_receive", 0) or (
                        c.get(cmd + "_receive", 0) != saves.get(metric, 0)):
                    raise ValueError(f"Unmatched {cmd} commands at {j}/{seq}")
            if "saves" in w and saves.get("prefixes", 0) != c.get("prefix_receive", 0):
                raise ValueError("Miss count does not match full restores")
            if (w["count"] != p["count"] or w["version"] != p["version"] or
                    c["sampling"] != 3*p["count"] or c["public"] > c["matrix"] or
                    not 0 <= c["sampling"] - c.get("native", 0) <= c.get("single", 0) or
                    c["shard"] != 3 or c["checkpoint"] != 3 or
                    [h["lane"] for h in hosts] != [j, j+8, j+16] or
                    sum(h["prefix_calls"] for h in hosts) != c.get("prefix_receive", 0) or
                    c.get("prefix_receive", 0) != c.get("prefix_send", 0) or
                    any(h["prefix_calls"] for h in hosts if h["lane"] >= 3)):
                raise ValueError(f"Check dispatch, transport or topology at {j}/{seq}")
            observations.append(w["sending"])
            values = dict(worker_to_send=w["sending"]-w["received"],
                          load_and_hooks=w["ready"]-w["received"],
                          worker_process_cpu=w["process_cpu"],
                          host0_cpu=hosts[0]["cpu"], host1_cpu=hosts[1]["cpu"], host2_cpu=hosts[2]["cpu"],
                          prefix_cpu=hosts[0]["prefix_cpu"],
                          save_cpu=sum(h.get("save_cpu", 0) for h in hosts),
                          capture_cpu=sum(h.get("capture_cpu", 0) for h in hosts),
                          validation=saves.get("validation_ns", 0),
                          host0_tail=hosts[0]["last_receive"]-max(h["last_receive"] for h in hosts[1:]),
                          to_last_host=max(h["last_receive"] for h in hosts)-w["received"],
                          after_last_host=w["sending"]-max(h["last_receive"] for h in hosts),
                          dispatch_send_to_ack=w["end"]-w["sending"], **t)
            groups[j].append(dict(prefix_count=hosts[0]["prefix_calls"], saves=saves,
                                  skipped=c["sampling"] - c.get("native", 0),
                                  commands=hosts[0]["prefix_commands"],
                                  seconds={k: v*1e-9 for k,v in values.items()}))
        last[max(range(8), key=observations.__getitem__)] += 1
        parent.append(dict(receive_decode=elapsed["receive_decode"]*1e-9, wait=elapsed["wait"]*1e-9,
                           collection=(p["end"]-p["start"])*1e-9,
                           last_send_to_end=(p["end"]-max(observations))*1e-9,
                           practice_gap=(max(observations[:3])-max(observations[3:]))*1e-9))
    if len(modes) != 1 or len(saving) != 1 or any(b != a+1 for a,b in zip(versions, versions[1:])):
        raise ValueError("Mixed paths, horizons or behavior versions")

    def means(rows):
        return {key: fmean(r.get(key, 0) for r in rows) for key in sorted(set().union(*rows))}

    def cache_counts(rows):
        totals = {k: sum(r["saves"].get(k, 0) for r in rows) for k in (
            "captures", "unsupported", "stored", "restores", "prefixes", "avoided_commands")}
        totals["peak_text_bytes"] = max(r["saves"].get("peak_text_bytes", 0) for r in rows)
        return totals

    candidate, single, count = modes.pop()
    return dict(first=versions[0], last=versions[-1], samples=len(versions), candidate=candidate,
                horizon=count, single=single, map_saves=saving.pop(), last_sender=last,
                parent_mean_s=means(parent),
                workers=[dict(group=j, prefix_calls=sum(r["prefix_count"] for r in rs),
                              commands=sum(r["commands"] for r in rs), skipped=sum(r["skipped"] for r in rs),
                              cache=cache_counts(rs), mean_s=means([r["seconds"] for r in rs]))
                         for j,rs in enumerate(groups)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    print(json.dumps(summarize(parser.parse_args().profile), indent=2))
