"""Summarize exclusive actor timings from the instrumented v0.114 host."""

from collections import Counter
import json

from benchmark import OUT, START, WARMUP, rows, write


def profile(arm):
    folder = OUT / arm
    metrics, = (folder / "train").glob(f"metrics-{START}-*.jsonl")
    warm = rows(metrics)[WARMUP:]
    windows = [(r["dispatch"], r["barrier"]) for r in warm]
    versions = {r["version"] for r in warm}
    host = Counter()
    py = Counter()
    for path in (OUT / f"host-{arm}").glob("*.tsv"):
        for line in path.read_text().splitlines():
            step, encode, wire, size, t, _, _ = line.split("\t")
            tick = float(t.replace(",", "."))
            if any(start <= tick <= stop for start, stop in windows):
                host.update(step=int(step), observation=int(encode), serialization_and_pipe=int(wire),
                            bytes=int(size), replies=1)
    for path in folder.glob("profile-actor*.jsonl"):
        for sample in rows(path):
            if sample["version"] in versions:
                py.update(sample["lane_seconds"])
    assert len(versions) == 4 and len(list(folder.glob("profile-actor*.jsonl"))) == 12
    assert host["replies"] and py["infer_total"] and (not arm.startswith("B") or py["c_forward"])
    normalizer = 24 * len(warm)
    return dict(warm_generations=len(warm), lane_generations=normalizer,
                python_ms_per_lane_gen={k: v * 1000 / normalizer for k, v in py.items()},
                csharp_ms_per_lane_gen={k: host[k] / 1e6 / normalizer
                                        for k in ("step", "observation", "serialization_and_pipe")},
                csharp_replies=host["replies"], csharp_response_bytes=host["bytes"])


if __name__ == "__main__":
    result = {arm: profile(arm) for arm in ("A-profile", "B-ship-profile")}
    write(OUT / "profile-summary.json", result)
    print(json.dumps(result, indent=2))
