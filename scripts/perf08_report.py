"""Audit one published Schema 14 run using local logs only. No Torch or simulator."""
import argparse
import ast
from collections import Counter, deque
import datetime as dt
import hashlib
from itertools import pairwise
import json
import math
from pathlib import Path
import re
from statistics import mean, median

if __package__:
    from .perf08_device import gpu_summary
    from .perf08_groups import group_phases, group_report
    from .archive.perf_legacy.perf07_receipts import MAIN, REQUIRED, ROWS
else:
    from perf08_device import gpu_summary
    from perf08_groups import group_phases, group_report
    from archive.perf_legacy.perf07_receipts import MAIN, REQUIRED, ROWS


GIB = 2 ** 30
MODE_MANIFEST = "bd10589fa1d1b9d00bf8831a387a9a3e7c08ca030865e094fec177e8abd69770"
ROLES = ("learner", "workers", "hosts")
TAG = re.compile(r"\d{8}-\d{6}")
READY = re.compile(r"^ready ([0-9a-f]{32}) (\d+) ", re.M)


def scalar(n):
    return round(n / GIB, 4)


def objects(path):
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                raise ValueError(f"Incomplete record in {path.name}")
            yield json.loads(line)


def journal(paths):
    """Continue a bounded observer in a new file without reordering samples."""
    last = -math.inf
    for path in [paths] if isinstance(paths, Path) else paths:
        for sample in objects(path):
            if not last < sample["timestamp"] < math.inf:
                raise ValueError("Nonmonotonic or overlapping observer logs")
            last = sample["timestamp"]
            yield sample


def _pointer(train):
    latest = json.loads((train / "latest.json").read_bytes())
    if (type(latest["version"]) is not int or latest["version"] < 0
            or not isinstance(latest["manifest"], str) or not latest["manifest"]
            or json.loads((train / "protocol.json").read_bytes()) != dict(
                schema=14, manifest=latest["manifest"])):
        raise ValueError("Inconsistent latest and protocol")
    return latest


def canonical(main, archive=None):
    """Later resumptions supersede provisional data, including repeated origins."""
    latest = _pointer(main / "train")
    starts = []
    closed = set()
    for event in objects(main / "segments.jsonl"):
        if event["event"] == "start":
            n = event["generation"]
            while starts and starts[-1][0] >= n:
                starts.pop()
            starts.append((n, event["segment"]))
        elif event["event"] == "end":
            closed.add((event["segment"], event["end_generation"]))
    ends = [n for n, _ in starts[1:]] + [latest["version"]]
    valid = {sid: (n, end) for (n, sid), end in zip(starts, ends, strict=True)}
    if archive is not None:
        # A migration changes the live manifest. Use its original pair of files
        # only for segments that closed by that exact, still-canonical boundary.
        old = _pointer(archive)
        limit = old["version"]
        if (not 0 < limit <= latest["version"] or limit % 16
                or not any(end == limit and (sid, end) in closed
                           for sid, (_, end) in valid.items())):
            raise ValueError("Archive is not a closed publication boundary")
        return old["manifest"], {sid: (n, end) for sid, (n, end) in valid.items()
                                 if n < end <= limit}
    return latest["manifest"], valid


def validate(row, version, manifest, mode):
    desktop = mode == "desktop"
    reduced = row["memory_mode"] in ("pressure", "eval")
    expected = dict(REQUIRED, mode=mode, manifest=manifest, version=version,
                    behavior_version=version-1, serial_collection=desktop, group_cache=True,
                    native_overlap=not desktop, desktop_low_memory=desktop,
                    active_groups=4 if reduced or desktop else 8,
                    actor_backend="gpu" if desktop else "native",
                    micro_rows=128 if desktop else 256 if reduced else 512,
                    target_rows=128 if desktop else 256 if reduced else 1024,
                    practice_bank="silent-mix-v2", practice_lanes=6)
    if version >= 12112:
        expected["human_mix"] = "human-mix-v2"
    elif version >= 11904:
        expected["human_mix"] = "human-mix-v1"
    if version >= 12560:
        practice = row.get("practice_rows")
        if (manifest != MODE_MANIFEST or row.get("mode_emb") is not True
                or type(practice) is not int or not 0 <= practice <= ROWS
                or row.get("mode_practice_rows") != practice
                or row.get("mode_full_rows") != ROWS - practice):
            raise ValueError(f"Unverified episode mode at input v{version}")
    elif manifest == MODE_MANIFEST or row.get("mode_emb"):
        raise ValueError("Unexpected episode mode before v12560")
    if (mode not in ("desktop", "full") or row["memory_mode"] not in (mode, "eval", "pressure")
            or any(row.get(k) != v for k, v in expected.items())
            or not all(math.isfinite(x) for x in row.values() if isinstance(x, float))
            or not (row["collection_seconds"] > 0 and row["update_seconds"] > 0)
            or not all(v <= row["free"][k] < math.inf
                       for k, v in (("ram", 4), ("commit", 7.5), ("disk", 15)))
            or not all(v <= row["min_headroom_gib"][k] < math.inf
                       for k, v in (("ram", 4), ("commit", 7.5)))
            or (row.get("public_device") is not None) != desktop):
        raise ValueError(f"Unverified schedule or resources at input v{version}")
    if desktop:
        stats = row["public_device"]
        if (row["host_gc_conserve"] != 9 or not 0 < stats["service_seconds"] < math.inf
                or not 0 < stats["batches"] <= stats["requests"] <= stats["menus"] <= ROWS
                or stats["menus"] > stats["actions"]):
            raise ValueError("Bad desktop device counters")
    collected = row.get("collection_min_headroom_gib")
    if version >= 12544 and collected is None:
        raise ValueError("Missing collection margins")
    if collected is not None and (not isinstance(collected, dict) or not all(
            limit <= collected.get(k, 0) < math.inf
            for k, limit in (("ram", 4), ("commit", 7.5), ("disk", 15)))):
        raise ValueError("Invalid collection margins")


def receipt(main, tag, *, archive=None):
    if not TAG.fullmatch(tag):
        raise ValueError("Invalid run tag")
    path = main.parent / f"s14-main-{tag}.log"
    log = path.read_text(encoding="utf-8")
    ready = READY.findall(log)
    if not ready:
        raise ValueError("No restored segment")
    manifest, valid = canonical(main, archive)
    start = int(ready[0][1])
    rows = []
    saved = [int(n) for n in re.findall(r"^saved (\d+)$", log, re.M)]
    for sid, n in ready:
        n = int(n)
        if n != start + len(rows) or sid not in valid or valid[sid][0] != n:
            raise ValueError("Unpublished, missing or superseded segment")
        stop = valid[sid][1]
        if stop <= n:
            break
        for line in objects(main / "train" / f"metrics-{n}-{sid}.jsonl"):
            version = start + len(rows)
            validate(line, version, manifest, rows[0]["mode"] if rows else line["mode"])
            if rows and (line["timestamp"] <= rows[-1]["timestamp"]
                         or line["decisions"] != rows[-1]["decisions"] + ROWS):
                raise ValueError("Decision or wall clock discontinuity")
            rows.append(line)
            if version + 1 == stop:
                break
        if start + len(rows) != stop:
            raise ValueError("Incomplete published receipts")
    end = start + len(rows)
    if not rows or end not in saved or max(saved) != end:
        raise ValueError("No matching publication for this run")
    return path, log, rows, saved


def guard_minima(rows):
    # Older loggers took a separate post-update reading. Count it in every arm.
    return {k: min(min(r["min_headroom_gib"][k], r["free"][k]) for r in rows)
            for k in ("ram", "commit")}


def resource_line(line):
    measurement = ast.literal_eval(line)
    if (not isinstance(measurement, dict) or set(measurement) != {"ram", "commit", "disk"}
            or not all(type(v) in (float, int) and 0 < v < math.inf for v in measurement.values())):
        raise ValueError("Invalid resource measurement")
    return measurement


def match_guards(launches, lines):
    """One successful preflight per process, in creation order. Skip watch warnings."""
    guards = []
    for line in lines:
        if not line.startswith("{"):
            continue
        guards.append(resource_line(line))
    if not guards or len(launches) != len(guards) or len(set(launches)) != len(guards):
        raise ValueError("Ambiguous preflight series")
    return dict(zip(launches, guards, strict=True))


def preflights(watch, launches_dir=None):
    """Require the original Windows watch output and all its launch logs."""
    meta = watch.stat()
    birth = getattr(meta, "st_birthtime", None)
    if birth is None:
        raise ValueError("Watch creation time required")
    directory = watch.parent if launches_dir is None else launches_dir
    launches = sorted((p.stat().st_birthtime, p.stem[9:])
                      for p in directory.glob("s14-main-????????-??????.log"))
    tags = [tag for t, tag in launches if birth <= t <= meta.st_mtime+2]
    return match_guards(tags, watch.read_text(encoding="utf-8-sig").splitlines())


def preflight_delta(watch, tag, rows, launches_dir=None):
    starts = preflights(watch, launches_dir)
    if tag not in starts:
        raise ValueError("Launch not covered by this watch")
    initial = starts[tag]
    minimum = guard_minima(rows)
    # This includes the rest of the system, with no attribution from private commit.
    source = watch.name
    if launches_dir and watch.resolve().is_relative_to(launches_dir.resolve()):
        source = watch.resolve().relative_to(launches_dir.resolve()).as_posix()
    return dict(source=source, launch_index=list(starts).index(tag)+1,
                free_gib={k:round(v, 4) for k, v in initial.items()},
                system_drop_to_guard_gib={k:round(initial[k]-v, 4) for k, v in minimum.items()})


def desktop_trip(initial, error, rows):
    """Unpublished attempts measure pressure only. Never return a throughput."""
    match = re.fullmatch(r"RuntimeError: Pilot headroom: (\{.*\})", error.strip().splitlines()[-1])
    if not match or not re.search(r'schema14_workers\.py", line \d+, in collect\b', error):
        raise ValueError("Not a collection guard failure")
    stop = resource_line(match[1])
    if stop["ram"] >= 4 or stop["commit"] < 7.5 or stop["disk"] < 15:
        raise ValueError("Not an isolated physical guard trip")
    if not rows:
        raise ValueError("Missing prior desktop update")
    minima = guard_minima(rows)
    drop = {k:round(initial[k] - min(minima[k], stop[k]), 4) for k in minima}
    return dict(observed_updates=len(rows), schedule=dict(Counter(r["memory_mode"] for r in rows)),
                start_gib={k:round(initial[k], 4) for k in minima},
                update_min_gib={k:round(v, 4) for k, v in minima.items()},
                stop_gib={k:round(v, 4) for k, v in stop.items()},
                last_update_to_trip_ram_gib=round(rows[-1]["free"]["ram"]-stop["ram"], 4),
                whole_system_drop_gib=drop)


def desktop_trips(main, watch):
    """Read the specific guard failures separately from canonical training receipts."""
    out = dict(source=watch.name, excluded_without_error=[], failures=[])
    samples = list(objects(main/"watch-memory.jsonl"))
    for tag, initial in preflights(watch, main.parent).items():
        path = main.parent/f"s14-main-{tag}.log"
        error = path.with_suffix(".err").read_text(encoding="utf-8")
        if not error.strip():
            out["excluded_without_error"].append(tag)
            continue
        log = path.read_text(encoding="utf-8")
        (sid, origin), = READY.findall(log)
        rows = list(objects(main/"train"/f"metrics-{origin}-{sid}.jsonl"))
        sequence = [int(n) for n in re.findall(r"^update (\d+) ", log, re.M)]
        if sequence != list(range(int(origin)+1, int(origin)+1+len(rows))):
            raise ValueError("Inconsistent desktop attempt")
        for i, row in enumerate(rows):
            validate(row, int(origin)+i, rows[0]["manifest"], "desktop")
        trip = desktop_trip(initial, error, rows)
        _, counters = summarize_watch(samples, tag, -math.inf, math.inf)
        out["failures"].append(dict(tag=tag, origin=int(origin), **trip, watch=counters))
    if not out["failures"]:
        raise ValueError("No desktop failures")
    return out


def wall(path, log, rows, saved, skip, count):
    """Use cold-to-cold time for a complete rotation and separate warm intervals."""
    sample = rows[skip:skip+count]
    origin = rows[0]["version"]
    if skip < 0 or count <= 0 or len(sample) != count:
        raise ValueError("Requested interval not yet published")
    # Windows file creation closely matches process launch. Never use mtime as launch.
    birth = getattr(path.stat(), "st_birthtime", None)
    if birth is None or abs(dt.datetime.strptime(path.stem[9:], "%Y%m%d-%H%M%S").timestamp()-birth) > 3:
        raise ValueError("Untrusted launch time. Run on the source machine with the original logs")
    fingerprint = hashlib.sha256()
    for row in sample:
        fingerprint.update(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()+b"\n")
    result = dict(origin=origin, mode=sample[0]["mode"], first=origin+skip+1, last=origin+skip+count,
                  metrics_sha256=fingerprint.hexdigest(),
                  schedule=dict(Counter(r["memory_mode"] for r in sample)),
                  saves=[n for n in saved if origin+skip < n <= origin+skip+count],
                  transport_mib=round(mean(r["transport_bytes"] for r in sample)/2**20, 2),
                  mean_collect=round(mean(r["collection_seconds"] for r in sample), 3),
                  mean_update=round(mean(r["update_seconds"] for r in sample), 3),
                  bundles=dict(Counter(r.get("cpu_bundle", "unrecorded") for r in sample)),
                  trims=sum(bool(r.get("residency", {}).get("trimmed")) for r in sample),
                  trims_failed=sum(r.get("residency", {}).get("trimmed") is False
                                   or "error" in r.get("residency", {}) for r in sample),
                  maintenance_s=round(sum(r.get("residency", {}).get("seconds", 0) for r in sample), 4),
                  practice_rejected=sum(r["practice_rejected"] for r in sample),
                  first_completion_s=round(rows[0]["timestamp"]-birth, 3),
                  guard_min_gib={k:round(v, 4) for k, v in guard_minima(sample).items()})
    last = sample[-1]["timestamp"]
    collected = [r["collection_min_headroom_gib"] for r in sample if r.get("collection_min_headroom_gib")]
    if collected:
        result["collections_with_margins"] = len(collected)
        result["collection_min_gib"] = {k:round(min(r[k] for r in collected), 4)
                                        for k in ("ram", "commit", "disk")}
    if not skip:
        result["launch_to_update_dps"] = round(count * ROWS / (last - birth), 2)
    if skip or count > 1:
        left = rows[skip-1] if skip else sample[0]
        result["warm_intervals"] = count if skip else count-1
        result["warm_dps"] = round(result["warm_intervals"]*ROWS/(last-left["timestamp"]), 2)
    # A clean supervisor cycle includes its own launch, all saves, shutdown and
    # watcher delay. Never bridge a failed or manually switched session.
    marker = re.fullmatch(r"recycle (\d+) (\d+)", log.strip().splitlines()[-1])
    if not skip and count == len(rows) and marker and int(marker[1]) == result["last"]:
        nxt = min((f for f in path.parent.glob("s14-main-????????-??????.log") if f.name > path.name),
                  default=None)
        following = READY.search(nxt.read_text(encoding="utf-8")) if nxt else None
        if (following and not path.with_suffix(".err").stat().st_size
                and int(following[2]) == result["last"]):
            end = nxt.stat().st_birthtime
            if end <= last:
                raise ValueError("Invalid recycle interval")
            result.update(rotation_seconds=round(end-birth, 3),
                          rotation_dps=round(count*ROWS/(end-birth), 2),
                          recycle_pid=int(marker[2]))
    return result, birth if not skip else rows[skip-1]["timestamp"], last


def watch_samples(main, tag, left, right):
    return summarize_watch(objects(main / "watch-memory.jsonl"), tag, left, right)


def summarize_watch(samples, tag, left, right):
    entries = []
    pids = set()
    for r in samples:
        if r["tag"] != tag:
            continue
        pids.add(r["pid"])
        if left <= dt.datetime.fromisoformat(r["utc"]).timestamp() <= right and (
                r["workers"], r["hosts"]) == (8, 24):
            entries.append(r)
    if len(pids) != 1 or not entries:
        raise ValueError("Missing complete groups or conflicting owner")
    peak = max(entries, key=lambda x:x["learner"]+x["actors"]+x["engines"])
    outside = [r["system_process_private"]-r["learner"]-r["actors"]-r["engines"]
               for r in entries]
    return pids.pop(), dict(samples=len(entries),
                            outside_private_commit_range_gib=[scalar(min(outside)), scalar(max(outside))],
                            private_commit_gib=scalar(peak["learner"]+peak["actors"]+peak["engines"]),
                            workers_gib=scalar(peak["actors"]), learner_gib=scalar(peak["learner"]),
                            hosts_gib=scalar(peak["engines"]), completed=peak["version"])


def adjusted_drop(x, key, index, free0, outside0):
    outside = x["all_private"][index] - x["train"][index]
    return free0 - x[key] - (outside-outside0)


def _peaks(items, baseline):
    """Simultaneous private resident peak and independent maxima and minima."""
    age, at = max(items, key=lambda p:p[1]["train"][1])
    out = dict(samples=len(items), private_ws_gib=scalar(at["train"][1]),
               ws_roles_at_peak_gib={k:scalar(at[k][1]) for k in ROLES},
               private_commit_gib=scalar(max(x["train"][2] for _, x in items)),
               min_available_gib=scalar(min(x["available"] for _, x in items)),
               min_commit_free_gib=scalar(min(x["commit_free"] for _, x in items)))
    if age is not None:
        out["peak_age"] = age
    for field, index, label, free0, outside0 in baseline:
        cost, age = max((adjusted_drop(x, field, index, free0, outside0), age)
                        for age, x in items)
        out["adjusted_"+label+"_drop_gib"] = scalar(cost)
        if age is not None:
            out["adjusted_"+label+"_peak_age"] = age
    return out


def phase_peaks(records, rows, saved, birth, baseline=(), *, reloads=(), released_pointer=None,
                skip=0):
    """Place each observed sample in one interval. No extrapolation across saves."""
    phases = {}
    seen = set()
    published = set(saved)
    if not 0 <= skip < len(rows) or (skip and rows[skip]["version"] in published):
        raise ValueError("Phase window must include the update before a save")
    resumed = {}
    starts = []
    for i, row in enumerate(rows):
        # The metric timestamp follows its monotonic end counter. Translate
        # each interval separately so wall-clock drift does not accumulate.
        length = row["learner_end"] - row["learner_start"]
        start = row["timestamp"] - length
        previous = rows[i-1]["timestamp"] if i else birth
        if not (math.isfinite(start) and previous <= start < row["timestamp"]
                and 0 < row["update_seconds"] <= length + .05):
            raise ValueError("Invalid learner interval")
        if i and row["version"] in reloads:
            collection = start - row["collection_seconds"]
            if row["version"] not in published or not previous < collection < start:
                raise ValueError("Invalid pipeline reload interval")
            resumed[i] = collection
        starts.append(start)
    first = starts[0] - rows[0]["collection_seconds"]
    if not birth < first < starts[0]:
        raise ValueError("Invalid first collection interval")

    ready = []
    i = 0
    prior = None
    for x in records:
        when = x["timestamp"]
        if (when < birth or (skip and when <= rows[skip-1]["timestamp"])
                or (prior is not None and when <= prior)):
            raise ValueError("Non-monotonic phase sample")
        while i < len(rows) and when > rows[i]["timestamp"]:
            i += 1
        boundary = rows[i-1]["version"] + 1 if i else None
        age = i + 1
        if boundary in published and boundary not in seen:
            if prior is None or when - prior > 2:
                raise ValueError("Sampling gap during publication")
            if x["latest"] > boundary or (i < len(rows) and when >= starts[i]):
                raise ValueError("Missing publication sample before the next update")
            phase = "publication"
            age = i
            if x["latest"] == boundary:
                seen.add(boundary)
                if i in resumed:
                    if when >= resumed[i]:
                        raise ValueError("Publication sample overlaps a reloaded collection")
                    ready.append(dict(version=boundary, pre_collection_s=round(resumed[i]-when, 3)))
        elif i == len(rows):
            raise ValueError("Unmatched sample after final update")
        elif when < first:
            phase = "before_collection"
        elif i in resumed and when < starts[i]:
            phase = "pipeline_reload" if when < resumed[i] else "reload_collection"
        elif when < starts[i]:
            phase = "between_updates" if i else "first_collection"
        elif rows[i]["serial_collection"]:
            phase = "serial_update"
        elif rows[i]["version"] + 1 in published:
            phase = "draining_update"
        else:
            phase = "prefetch_update"
        phases.setdefault(phase, []).append((age, x))
        prior = when
    expected = {r["version"] + 1 for r in rows[skip:]} & published
    if released_pointer is not None:
        # A legacy observer lost the PID when the lock closed. It can still
        # timestamp the last pointer. Never assign its unowned data to a role.
        if (released_pointer != rows[-1]["version"]+1 or released_pointer in seen
                or released_pointer not in published):
            raise ValueError("Unexpected pointer after owner release")
        seen.add(released_pointer)
    if seen != expected:
        raise ValueError("Incomplete publication coverage")
    result = {key:_peaks(items, baseline) for key, items in phases.items()}
    out = dict(publications=sorted(seen), intervals=result)
    if skip:
        out["skip"] = skip
    else:
        out["pre_collection_s"] = round(first-birth, 3)
    if released_pointer is not None:
        out["pointer_after_owner_release"] = released_pointer
    if ready:
        out["in_process_reloads"] = ready
    return out


def observed(samples, pid, left, right, birth, published, mode, *, intervals=None,
             tag=None, rotation=False, skip=0, groups=False):
    """Match the Windows owner and wall clock. Outside load already includes user apps."""
    before, during, saving, retiring = [], [], [], []
    publication = released_pointer = gone = None
    for r in samples:
        stamp = r["timestamp"]
        if stamp < birth-30:
            continue
        vacant = not r["pid"] and not r["train"][0] and not r.get("cpu_lock", False)
        if stamp < birth and vacant:
            before.append(r)
        if stamp < left:
            continue
        same = tag is None or r["tag"] == tag
        if not same or r["pid"] != pid or not r["train"][0]:
            if stamp > right:
                if (rotation and tag is not None and same and vacant and r["mode"] == mode
                        and published is not None and r["latest"] == published and during):
                    if retiring:
                        if "cpu_lock" in r and 0 < stamp-retiring[-1]["timestamp"] <= 2:
                            gone = stamp
                    elif stamp <= right+15:
                        previous = (saving or during)[-1]["timestamp"]
                        if not 0 < stamp-previous <= 2:
                            raise ValueError("Sampling gap during publication")
                        publication, released_pointer = stamp, published
                break
            if during:
                raise ValueError("Observer lost the supervisor during the measured interval")
            continue
        if (r["mode"] != mode or r["learner"][0] != 1
                or any(r["train"][i] != sum(r[role][i] for role in ROLES) for i in range(3))):
            raise ValueError("Inconsistent role or mode sample")
        if retiring:
            if ("cpu_lock" not in r or r["latest"] != published
                    or not 0 < stamp-retiring[-1]["timestamp"] <= 2
                    or (r["cpu_lock"] and not retiring[-1]["cpu_lock"])):
                raise ValueError("Invalid owner or sampling gap during retirement")
            retiring.append(r)
            continue
        if stamp > right:
            if published is None or stamp > right+15 or r["latest"] > published:
                break
            saving.append(r)
            if r["latest"] == published:
                publication = stamp
                if not rotation or "cpu_lock" not in r:
                    break
                retiring.append(r)
            continue
        during.append(r)
    if len(during) < 2 or not any(r["train"][0] == 33 for r in during):
        raise ValueError("Incomplete process sample window")
    gap = max(b["timestamp"]-a["timestamp"] for a, b in zip(during, during[1:]))
    if (during[0]["timestamp"]-left > (2 if skip else 12)
            or right-during[-1]["timestamp"] > 2 or gap > 6
            or any(b["timestamp"] <= a["timestamp"] for a, b in zip(during, during[1:]))):
        raise ValueError("Sampling gap in measured interval")
    at = max(during, key=lambda x:x["train"][1])
    out = dict(samples=len(during), max_gap_seconds=round(gap, 3),
               private_ws_gib=scalar(at["train"][1]),
               ws_roles_at_peak_gib={k:scalar(at[k][1]) for k in ROLES},
               private_commit_gib=scalar(max(x["train"][2] for x in during)),
               min_available_gib=scalar(min(x["available"] for x in during)),
               min_commit_free_gib=scalar(min(x["commit_free"] for x in during)),
               peak_app_private_ws_gib=scalar(max(x["apps"][1] for x in during)),
               game_samples=sum(x["game"] for x in during),
               outside_ws_at_peak_gib=scalar(at["all_private"][1]-at["train"][1]))
    if all("apps_present" in r for r in during):
        complete = [r for r in during
                    if {"game", "firefox", "discord", "spotify"}.issubset(r["apps_present"])]
        out["all_four_samples"] = len(complete)
        if complete:
            out["all_four_min_ram_gib"] = scalar(min(r["available"] for r in complete))
            out["all_four_min_commit_gib"] = scalar(min(r["commit_free"] for r in complete))
    if publication is not None:
        if any(not 0 < b["timestamp"]-a["timestamp"] <= 2
               for a, b in zip([during[-1]]+saving, saving)):
            raise ValueError("Sampling gap during publication")
        out["publication_observed_seconds"] = round(publication-left, 3)
        out["save_samples"] = len(saving)
    if released_pointer is not None:
        out["pointer_after_owner_release"] = released_pointer
    elif publication is not None:
        out["save_peak_ws_gib"] = scalar(max(x["train"][1] for x in saving))
        out["save_peak_commit_gib"] = scalar(max(x["train"][2] for x in saving))
        out["save_min_available_gib"] = scalar(min(x["available"] for x in saving))
        out["save_min_commit_free_gib"] = scalar(min(x["commit_free"] for x in saving))
        out["through_save_peak_ws_gib"] = max(out["private_ws_gib"], out["save_peak_ws_gib"])
    baseline = []
    if before:
        # A proxy for system consumption, including shared pages and drivers.
        # Changes outside process-private pages can still confound the estimate.
        for key, index, label in (("available", 1, "ram"), ("commit_free", 2, "commit")):
            free0 = median(x[key] for x in before[-3:])
            outside0 = median(x["all_private"][index] for x in before[-3:])
            baseline.append((key, index, label, free0, outside0))
            out["before_"+label+"_gib"] = scalar(free0)
            out["adjusted_"+label+"_drop_gib"] = scalar(max(
                adjusted_drop(x, key, index, free0, outside0) for x in during))
            if publication is not None and released_pointer is None:
                out["through_save_adjusted_"+label+"_drop_gib"] = max(
                    out["adjusted_"+label+"_drop_gib"], scalar(max(
                        adjusted_drop(x, key, index, free0, outside0) for x in saving)))
    if retiring:
        # The pointer sample belongs to both endpoints. These windows must
        # be compared by maxima, never by summing their sample counts.
        tail = _peaks([(None, x) for x in retiring], baseline)
        peak = max(retiring, key=lambda x:x["train"][1])
        tail.update(after_unlock_samples=sum(not x["cpu_lock"] for x in retiring),
                    peak_after_update_s=round(peak["timestamp"]-right, 3),
                    peak_after_unlock=not peak["cpu_lock"], exit_observed=gone is not None)
        if gone is not None:
            tail["absent_after_update_s"] = round(gone-right, 3)
        out["retirement"] = tail
    if intervals is not None:
        rows, saved, reloads = intervals
        out["phases"] = phase_peaks(during+saving, rows, saved, birth, baseline,
                                    reloads=reloads, released_pointer=released_pointer, skip=skip)
        if groups:
            out["group_phases"] = {k:dict(_peaks(items, baseline), windows=len({i for i, _ in items if i}))
                                   for k, items in group_phases(during+saving, rows).items()}
        if any("wddm" in r for r in during):
            out["wddm"] = gpu_summary(during+saving, rows[skip:])
    return out


def outside_growth(samples):
    """Measure the last 30 seconds ending at a recorded physical stop."""
    recent = deque()
    for r in samples:
        if recent and r["timestamp"] <= recent[-1]["timestamp"]:
            raise ValueError("Nonmonotonic pressure samples")
        recent.append(r)
        while recent[0]["timestamp"] < r["timestamp"] - 30:
            recent.popleft()
    if not recent or recent[-1]["available"] >= 4 * GIB:
        raise ValueError("Expected a final physical trip")
    first, last = recent[0], recent[-1]
    elapsed = last["timestamp"] - first["timestamp"]
    if (elapsed < 29 or not last["pid"]
            or any(b["timestamp"] - a["timestamp"] > 1 for a, b in pairwise(recent))):
        raise ValueError("Incomplete pressure window")
    for r in recent:
        if ((r["pid"], r["tag"]) != (last["pid"], last["tag"])
                or [r[k][0] for k in ROLES] != [1, 8, 24]
                or any(r["all_private"][i] < r["train"][i]
                       or r["train"][i] != sum(r[role][i] for role in ROLES)
                       for i in range(3))):
            raise ValueError("Incomplete pressure window")
    out = dict(tag=last["tag"], pid=last["pid"], seconds=round(elapsed, 3), samples=len(recent))
    for k, i in [("ram", 1), ("commit", 2)]:
        start, end = [r["all_private"][i] - r["train"][i] for r in (first, last)]
        out[k] = dict(start_gib=scalar(start), end_gib=scalar(end), growth_gib=scalar(end-start))
    return out


def budget(physical, burst):
    """Arithmetic scenario only. Keep the two operating limits independent."""
    table = {}
    for k, guard in (("ram", 4), ("commit", 7.5)):
        key = "adjusted_" + k + "_drop_gib"
        peak = physical.get("through_save_" + key, physical.get(key))
        if peak is None:
            raise ValueError("Need idle samples for the outside adjustment")
        peak = max(peak, physical.get("retirement", {}).get(key, peak))
        quiet = peak + guard
        replay = quiet + max(0, burst[k]["growth_gib"])
        table[k] = dict(adjusted_draw_gib=peak, quiet_min_gib=round(quiet, 4),
                        with_burst_gib=round(replay, 4))
    return table


def rotation_timing(out, rows, birth):
    """Partition a full cycle by completion times. Collection and learning overlap."""
    n = len(rows)
    if ("rotation_seconds" not in out or out["schedule"] != {"full": n}
            or out["mode"] != "full" or out["first"] != rows[0]["version"]+1
            or out["last"] != rows[-1]["version"]+1 or out["last"] not in out["saves"]):
        raise ValueError("Timing analysis requires a complete ordinary full rotation")
    total = out["rotation_seconds"]
    first = rows[0]
    cold_update = first["learner_end"] - first["learner_start"]
    cold_collection = first["collection_seconds"]
    restore = first["timestamp"] - birth - cold_collection - cold_update
    ordinary, drains = [], []
    for previous, row in pairwise(rows):
        if row["version"] != previous["version"]+1:
            raise ValueError("Missing completion in timing analysis")
        series = drains if row["version"] in out["saves"] else ordinary
        series.append(row["timestamp"] - previous["timestamp"])
    tail = total - (rows[-1]["timestamp"]-birth)
    collection = sum(r["collection_seconds"] for r in rows)
    residual = total-collection
    if (not ordinary or len(drains)+1 != len(out["saves"])
            or not all(0 < x < math.inf for x in
                       [restore, cold_collection, cold_update, tail, collection, residual,
                        *ordinary, *drains])):
        raise ValueError("Inconsistent full rotation times")
    # Each collection must finish before the next starts. The learner, in
    # contrast, runs concurrently with the next collection between drains.
    target = n*ROWS/4500
    return dict(pre_collection_s=round(restore, 3), first_collection_s=round(cold_collection, 3),
                first_update_s=round(cold_update, 3), ordinary_intervals=len(ordinary),
                ordinary_s=round(sum(ordinary), 3), ordinary_median_s=round(median(ordinary), 3),
                after_save_intervals_s=[round(x, 3) for x in drains], final_to_launch_s=round(tail, 3),
                total_collection_s=round(collection, 3), outside_collection_s=round(residual, 3),
                total_update_s=round(sum(r["update_seconds"] for r in rows), 3),
                collection_only_dps=round(n*ROWS/collection, 2), target_4500_s=round(target, 3),
                minimum_collection_cut_pct=round(100*max(0, collection-target)/collection, 2),
                cut_at_fixed_residual_pct=round(100*max(0, total-target)/collection, 2))


def trim_history(rows, restored_versions, rule):
    """Reconstruct eligibility from a full native launch, including reduced windows."""
    if rule not in ("grid", "interval") or not rows or rows[0]["version"] not in restored_versions:
        raise ValueError("Trim verification requires a cold full launch")
    previous = 0
    restores, full, reduced = [], [], []

    def checked(stats, age, floor, due):
        size = stats.get("resident_before")
        if (stats.get("age") != age or "error" in stats or type(size) is not int or size < 0
                or not math.isfinite(stats.get("seconds", math.inf)) or stats["seconds"] < 0):
            raise ValueError(f"Unverified residency at age {age}")
        expected = size >= floor and due
        if ("trimmed" in stats) != expected or (expected and stats["trimmed"] is not True):
            raise ValueError(f"Missed, failed or unexpected trim at age {age}")
        return expected

    for age, row in enumerate(rows, 1):
        start = row["version"] in restored_versions
        mode = row["memory_mode"]
        if (row["mode"] != "full" or row["actor_backend"] != "native"
                or mode not in ("full", "eval", "pressure")
                or row["version"] != rows[0]["version"] + age - 1
                or start != ("segment_residency" in row)):
            raise ValueError(f"Unexpected segment or mode at age {age}")
        if start and checked(row["segment_residency"], 0, GIB // 2, True):
            previous = age - 1
            restores.append(previous)
        stats = row["residency"]
        interval = rule == "interval" and mode == "full"
        if (("previous_trim_age" in stats) != interval or
                (interval and (type(stats["previous_trim_age"]) is not int
                               or stats["previous_trim_age"] != previous))):
            raise ValueError(f"Wrong previous trim at age {age}")
        if interval:
            due = age == 1 or (age % 4 == 0 and age >= previous + 16)
        else:
            due = age == 1 or age % (16 if mode == "full" else 4) == 0
        if checked(stats, age, 3 * GIB // 2, due):
            (full if mode == "full" else reduced).append(age)
            previous = age
    if not any(r["memory_mode"] == "full" for r in rows):
        raise ValueError("No ordinary full record to verify")
    return dict(rule=rule, rows=len(rows), restores=restores, full=full, reduced=reduced,
                max_before_gib=scalar(max(x["residency"]["resident_before"] for x in rows)))


def learner_windows(rows, ages):
    """Compare pre-maintenance learner counters over (left age, right age]."""
    if (len(ages) < 2 or any(type(a) is not int or not 1 <= a <= len(rows) for a in ages)
            or any(a >= b for a, b in pairwise(ages))):
        raise ValueError("Expected increasing learner ages inside the published window")
    for age in range(ages[0], ages[-1]+1):
        r = rows[age-1]
        stats, pinned = r.get("residency"), r.get("pinned_host")
        if not isinstance(stats, dict) or not isinstance(pinned, dict):
            raise ValueError(f"Missing learner counters at age {age}")
        commit = stats.get("private_before")
        allocated, reserved = r.get("gpu_allocated_bytes"), r.get("gpu_reserved_bytes")
        sizes = (commit, stats.get("resident_before"), allocated, reserved,
                 pinned.get("allocated_peak"), r.get("transport_bytes"))
        if (type(stats.get("age")) is not int or stats["age"] != age or "error" in stats
                or r["version"] != rows[0]["version"] + age - 1
                or (age > ages[0] and "segment_residency" in r)
                or any(type(v) is not int or v < 0 for v in sizes)
                or not commit or allocated > reserved):
            raise ValueError(f"Unverified learner counters or reload at age {age}")

    def private(r):
        return r["residency"]["private_before"]

    result = []
    for left, right in pairwise(ages):
        window = rows[left:right]
        modes = {r["memory_mode"] for r in window}
        if len(modes) != 1:
            raise ValueError("Split each learner window at schedule changes")
        end = private(window[-1])
        result.append(dict(
            ages=[left+1, right], schedule=window[0]["memory_mode"],
            learner_commit_at_end_gib=scalar(end),
            learner_commit_change_gib=scalar(end-private(rows[left-1])),
            post_cache_device_live_median_gib=scalar(median(r["gpu_allocated_bytes"] for r in window)),
            post_cache_device_reserved_median_gib=scalar(median(r["gpu_reserved_bytes"] for r in window)),
            host_allocator_peak_bytes=max(r["pinned_host"]["allocated_peak"] for r in window),
            private_ws_max_before_gib=scalar(max(r["residency"]["resident_before"] for r in window)),
            transport_median_mib=round(median(r["transport_bytes"] for r in window)/2**20, 2)))
    return result


def audit(main, tag, *, samples=None, skip=0, updates=None, preflight=None, archive=None,
          burst_log=None, phases=False, timings=False, trim_rule=None, learner_ages=None, groups=False):
    if groups and (skip or (samples and not phases)):
        raise ValueError("Group timing requires a launch window and --phases with --samples")
    if phases and not samples:
        raise ValueError("Phase attribution requires observer samples")
    if burst_log and (not samples or skip):
        raise ValueError("A pressure scenario requires samples starting at launch")
    path, log, rows, saved = receipt(main, tag, archive=archive)
    count = len(rows)-skip if updates is None else updates
    out, left, right = wall(path, log, rows, saved, skip, count)
    pid, watch = watch_samples(main, tag, left, right)
    if out.get("recycle_pid", pid) != pid:
        raise ValueError("Wrong rotation PID")
    out.update(tag=tag, pid=pid, watch=watch)
    if groups:
        out["group_times"] = group_report(rows[:count], saved)
    if learner_ages is not None:
        if skip:
            raise ValueError("Learner ages are relative to the original launch")
        out["learner_windows"] = learner_windows(rows[:count], learner_ages)
    if trim_rule:
        if skip:
            raise ValueError("Trim verification must start at launch")
        out["trim_history"] = trim_history(rows[:count], {int(n) for _, n in READY.findall(log)}, trim_rule)
    if timings:
        out["timings"] = rotation_timing(out, rows, path.stat().st_birthtime)
    if preflight:
        if skip:
            raise ValueError("A preflight comparison must start at launch")
        out["preflight"] = preflight_delta(preflight, tag, rows[:count], main.parent)
    if samples:
        reloads = {int(n) for _, n in READY.findall(log)[1:]} if phases else ()
        # A partial observer window can end at a verified rotation. The
        # launch-to-launch rate still belongs only to the whole receipt.
        rotation = "rotation_seconds" in out
        if skip and skip+count == len(rows):
            rotation = "rotation_seconds" in wall(path, log, rows, saved, 0, len(rows))[0]
        data = observed(journal(samples), pid, left, right, path.stat().st_birthtime,
                        out["last"] if out["last"] in saved else None, out["mode"],
                        tag=tag, rotation=rotation, skip=skip, groups=groups,
                        intervals=(rows[:skip+count], saved, reloads) if phases else None)
        if out["last"] in saved and "publication_observed_seconds" in data:
            data["through_publication_dps"] = round(count*ROWS/data["publication_observed_seconds"], 2)
        out["physical"] = data
        if burst_log:
            growth = outside_growth(objects(burst_log))
            out["outside_growth"] = growth
            out["budget"] = budget(data, growth)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", nargs="?", help="Local launch tag, YYYYMMDD-HHMMSS")
    parser.add_argument("--skip", type=int, default=0, help="Omit this many updates from launch")
    parser.add_argument("--updates", type=int, help="Limit to this many published updates")
    parser.add_argument("--samples", type=Path, action="append",
                        help="Passive Windows journal. Repeat in order for consecutive files")
    parser.add_argument("--phases", action="store_true",
                        help="Split the sampled window by learner intervals and observed publications")
    parser.add_argument("--timings", action="store_true",
                        help="Measure the collection time needed for 4,500/s on a full rotation")
    parser.add_argument("--trim-rule", choices=("grid", "interval"),
                        help="Verify successful learner trims from launch, including reduced windows")
    parser.add_argument("--learner-ages", type=int, nargs="+", metavar="N",
                        help="Measure private commit changes between consecutive launch ages")
    parser.add_argument("--groups", action="store_true",
                        help="Measure native wait results, read order and decode costs in the parent")
    parser.add_argument("--preflight", type=Path, help="Original watcher stdout for whole-system deltas")
    parser.add_argument("--archive", type=Path,
                        help="Directory holding the original latest and protocol from a closed migration")
    parser.add_argument("--burst-log", type=Path,
                        help="Replay outside private growth from a passive log ending at a physical trip")
    parser.add_argument("--desktop-trips", type=Path, help="Watch output for pressure-only analysis")
    args = vars(parser.parse_args())
    watch = args.pop("desktop_trips")
    if watch:
        if any(args.values()):
            parser.error("--desktop-trips uses a watcher log only")
        report = desktop_trips(MAIN, watch)
    elif args["tag"]:
        report = audit(MAIN, **args)
    else:
        parser.error("Provide a launch tag or --desktop-trips")
    print(json.dumps(report, indent=2, allow_nan=False))
