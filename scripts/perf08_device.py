"""Join measured Windows GPU counters to Schema 14 maintenance intervals."""

from bisect import bisect_left
import math
from statistics import median


def gib(value):
    return round(value/2**30, 4)


def change(first, last, key, index):
    # Positive means more headroom. Correct only for other private pages.
    def outside(x):
        return x["all_private"][index] - x["train"][index]

    return last[key] - first[key] + outside(last) - outside(first)


def gpu_summary(records, rows):
    """Report each WDDM view separately and compare paired maintenance edges."""
    sample = []
    eligible = 0
    devices = {}
    for r in records:
        if r["train"][0] != 33:
            continue
        eligible += 1
        if not r.get("wddm") or not 0 <= r["wddm_delay_s"] <= .05:
            continue
        for key, views in r["wddm"].items():
            if (set(views) != {"adapter", "learner"}
                    or any(len(values) != 3 or any(type(x) is not int or x < 0 for x in values)
                           for values in views.values())):
                raise ValueError("Invalid WDDM counter")
            devices.setdefault(key, []).append(views)
        sample.append(r)
    result = dict(complete_groups=eligible, paired_samples=len(sample))
    if not sample:
        return result

    # Select one adapter for the time series, even on a hybrid machine.
    # An adapter may already include the same allocations as its learner.
    keys = sorted(devices, key=lambda k:max(v["learner"][2] for v in devices[k]), reverse=True)
    result["adapters"] = []
    for key in keys:
        observations = devices[key]
        summary = dict(samples=len(observations))
        for view in ("learner", "adapter"):
            summary[view] = {field:[gib(min(col)), gib(max(col))]
                             for field, col in zip(("dedicated", "shared", "committed"),
                                                   zip(*(v[view] for v in observations)), strict=True)}
        result["adapters"].append(summary)
    selected = keys[0]
    sample = [r for r in sample if selected in r["wddm"]]
    timestamps = [r["timestamp"] for r in sample]
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("Unordered GPU observations")
    release, trims = [], []
    for row in rows:
        stop = row["timestamp"]
        # The metric defines learner_start as the end of training minus
        # update_seconds. The remaining interval includes cache releases,
        # guards, and, on selected updates, host working set maintenance.
        duration = row["learner_end"] - row["learner_start"] - row["update_seconds"]
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid maintenance interval")
        start = stop - duration
        i = bisect_left(timestamps, start) - 1
        j = bisect_left(timestamps, stop)
        if i < 0 or j == len(sample):
            continue
        a, b = sample[i], sample[j]
        if (start - timestamps[i] > 1 or timestamps[j] - stop > 1
                or timestamps[i] + a["wddm_delay_s"] > start):
            continue

        def delta(view, index):
            return a["wddm"][selected][view][index] - b["wddm"][selected][view][index]

        relief = b["commit_free"] - a["commit_free"]
        residual = relief + b["all_private"][2] - a["all_private"][2]
        release.append(dict(
            torch_released=row[row["mode"]+"_released_bytes"],
            learner_committed_drop=delta("learner", 2),
            adapter_committed_drop=delta("adapter", 2),
            learner_shared_drop=delta("learner", 1),
            free_commit_gain=relief, free_ram_gain=b["available"]-a["available"],
            residual_commit_gain=residual, absolute_tracking_error=abs(delta("learner", 2)-residual)))
        if row.get("residency", {}).get("trimmed"):
            k = bisect_left(timestamps, stop + 3)
            if k < len(sample) and timestamps[k] <= stop+4:
                trims.append(dict(learner_ws_drop=a["learner"][1]-b["learner"][1],
                                  immediate_gain=change(a, b, "available", 1),
                                  later_gain=change(a, sample[k], "available", 1)))

    for field, data in [("release", release), ("trim", trims)]:
        result[field] = dict(pairs=len(data))
        if data:
            result[field]["median_gib"] = {k:gib(median(r[k] for r in data)) for k in data[0]}
    return result
