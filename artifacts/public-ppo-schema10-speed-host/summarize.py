"""Summarize warm PPO clock intervals and verify source checkpoint integrity."""

from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BASE = 1755
WARMUP = 2
GIB = 2**30


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def metrics(folder):
    (path,) = (folder / "train").glob(f"metrics-{BASE}-*.jsonl")
    return path, rows(path)


def benchmark(arm):
    folder = OUT / arm
    path, records = metrics(folder)
    train = folder / "train"
    warm = records[WARMUP:]
    last = records[-1]["version"] + 1
    assert last == 1767
    assert [r["version"] for r in records] == list(range(BASE, last))
    assert all(r["unique"] == 3072 and r["optimizer_steps"] == 24 for r in records)
    assert [r["behavior_version"] for r in records] == [BASE, *range(BASE, last - 1)]
    boundary = read(train / f"boundary-{last}.json")
    assert boundary["weights"]["current"]["sha256"] == records[-1]["sha"]
    assert boundary["weights"]["previous"]["sha256"] == records[-2]["sha"]
    duration = read(train / "times.json")["training"] - records[WARMUP - 1]["seconds"]
    (episodes,) = train.glob(f"episodes-{BASE}-*.jsonl")
    errors = [r for r in rows(episodes) if r["status"] == "host_error"]
    ram = [r for r in rows(folder / "ram.jsonl") if "groups" in r]
    return dict(
        decisions=sum(r["unique"] for r in warm),
        warm_generations=len(warm),
        warm_seconds=duration,
        decisions_per_second=sum(r["unique"] for r in warm) / duration,
        actor_seconds=mean(r["barrier"] - r["dispatch"] for r in warm),
        learner_seconds=mean(r["learner_end"] - r["learner_start"] for r in warm),
        checkpoint_seconds=read(train / f"checkpoint-time-{last}.json")["seconds"],
        warm_host_errors=sum(r["version"] >= BASE + WARMUP for r in errors),
        host_errors=len(errors),
        private_peak_gib=max(r["private"] for r in ram) / GIB,
        rss_peak_gib=max(sum(g["rss"] for g in r["groups"].values()) for r in ram) / GIB,
        metrics=path.relative_to(OUT).as_posix(),
        episodes=episodes.relative_to(OUT).as_posix(),
        error_details=errors,
    )


def profile(arm):
    folder = OUT / f"profile-{arm}"
    _, records = metrics(folder)
    warm = records[WARMUP:]
    versions = {r["version"] for r in warm}
    windows = [(r["dispatch"], r["barrier"]) for r in warm]
    host = Counter()
    commands = defaultdict(Counter)
    python = Counter()
    for path in (OUT / f"host-profile-{arm}").glob("*.tsv"):
        for line in path.read_text().splitlines():
            step, observation, wire, size, t, phase, command = line.split("\t")
            t = float(t.replace(",", "."))
            if any(start <= t <= stop for start, stop in windows):
                row = dict(step_ns=int(step), observation_ns=int(observation),
                           serialization_and_pipe_ns=int(wire), bytes=int(size), replies=1)
                host.update(row)
                commands[command].update(row)
    for path in folder.glob("profile-actor*.jsonl"):
        for sample in rows(path):
            if sample["version"] in versions:
                python.update(sample["lane_seconds"])
    lane_generations = 24 * len(warm)
    return dict(lane_generations=lane_generations, host=host, by_command=commands,
                python_lane_seconds=python,
                actor_ms_per_lane_gen={k: v * 1000 / lane_generations for k, v in python.items()},
                host_ms_per_lane_gen={k.removesuffix("_ns"): v / 1e6 / lane_generations
                                      for k, v in host.items() if k.endswith("_ns")})


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


config = read(ROOT / "artifacts/public-ppo-schema10-speed-final-check/run-config.json")
original = ROOT / "artifacts/public-ppo-schema10-v114-10h/train"
hashes = {name: hash_file(original / name) for name in config["original_sha256"]}
assert hashes == config["original_sha256"]
assert all(hash_file(OUT / "checkpoint-v1755" / name) == digest for name, digest in hashes.items())
arms = ["A1", "B1", "A2", "B2"]
if (OUT / "full-json-ablation/train/times.json").exists():
    arms.append("full-json-ablation")
result = dict(base_commit=config["commit"], machine=config["host"], topology=[12, 2],
              precision="FP32", rollout_mode="overlap", baseline_generation=BASE,
              original_sha256=hashes, runtime_manifest_sha256={
                  "baseline": config["runtime_sha256"],
                  "candidate": hash_file(OUT / "runtime-fast/runtime.json"),
              }, benchmark_order=arms, runs={a: benchmark(a) for a in arms},
              profiles={"baseline": profile("A2"), "candidate": profile("B")})
(OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
