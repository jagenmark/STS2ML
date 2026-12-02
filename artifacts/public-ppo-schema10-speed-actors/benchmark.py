"""Alternate clean 12x2 FP32 continuations on the Sprint 3 shared runtime."""

import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import mean, median
import subprocess
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SOURCE = Path("experiments/silent_online/public_ppo")
BASE = "d121a0b"
START, WARMUP, END = 1755, 2, 1767
ORIGINAL = OUT.parent / "public-ppo-schema10-v114-10h"
HOST = OUT.parent / "public-ppo-schema10-speed-host"
RUNTIME = OUT / "runtime-v114-fixed"
GIB = 2**30


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def checkpoint_copy():
    expected = read(HOST / "summary.json")["original_sha256"]
    copy = OUT / "checkpoint-v1755"
    copy.mkdir(exist_ok=True)
    for name, digest in expected.items():
        assert sha(ORIGINAL / "train" / name) == digest
        if not (copy / name).exists():
            shutil.copyfile(ORIGINAL / "train" / name, copy / name)
        assert sha(copy / name) == digest
    return copy


def export(label):
    output = OUT / f"code-{label}"
    output.mkdir()
    for path in git("ls-tree", "--name-only", "-r", BASE, "--", SOURCE.as_posix()).decode().splitlines():
        relative = Path(path).relative_to(SOURCE)
        if len(relative.parts) != 1 or relative.suffix not in (".py", ".json"):
            continue
        if label.startswith("B"):
            data = (ROOT / path).read_bytes()
        else:
            data = git("show", f"{BASE}:{path}")
        (output / relative).write_bytes(data)
    if label.startswith("B"):
        for name in ("schema10_native.py", "schema10_actor.dll"):
            shutil.copyfile(ROOT / SOURCE / name, output / name)
        # Exclude the unrelated, pre-existing Episode diagnostics edit.
        actor = output / "ppo_actor.py"
        text = actor.read_bytes()
        base = git("show", f"{BASE}:{SOURCE.as_posix()}/ppo_actor.py")
        start, end = b"class Episode:", b"class Actor:"
        actor.write_bytes(text[:text.index(start)].replace(b"import json\n", b"").replace(b"import json\r\n", b"")
                          + base[base.index(start):base.index(end)] + text[text.index(end):])
    if "-profile" in label:
        shutil.copyfile(OUT / "lane_profile.py", output / "lane_profile.py")
        timed = output / "ppo_timed.py"
        data = timed.read_bytes()
        marker = b"def worker(i, folder, pipe, panel, resumed):"
        assert data.count(marker) == 1
        timed.write_bytes(data.replace(marker, b"from lane_profile import profile_worker\n\n\n@profile_worker\n" + marker))
    return output


def run(label, *, start=START, end=END, checkpoint_every=128, source=None):
    code = export(label)
    output = OUT / label
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("PUBLIC_") and k not in ("SILENT_NIGHT_TARGET", "SILENT_REPLICA")}
    env.update(PUBLIC_ROLLOUT_MODE="overlap", PUBLIC_LEARNER_BF16="0", PYTHONUTF8="1",
               PUBLIC_SCHEMA10_INFERENCE="native" if label.startswith("B") else "numpy")
    runtime = RUNTIME
    if "-profile" in label:
        runtime = OUT / "runtime-profile"
        host_profile = OUT / f"host-{label}"
        host_profile.mkdir()
        env["STS2_PROFILE_DIR"] = str(host_profile)
    args = [sys.executable, "-u", "-B", str(code / "ppo_long.py"), str(output),
            "--runtime", str(runtime), "--generations", str(end), "--seconds", "180",
            "--checkpoint-every", str(checkpoint_every), "--restart-seconds", "0", "--max-restarts", "0",
            "--available-gib", "3"]
    args += ["--resume-from", str(source or checkpoint_copy()), "--resume-generation", str(start)]
    if source is None:
        args += ["--previous-runtime", str(ORIGINAL / "runtime-a10")]
    print(label, args, flush=True)
    with (OUT / f"{label}-console.log").open("a", encoding="utf-8") as log:
        subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    checkpoint_copy()


def summarize(label):
    folder = OUT / label
    train = folder / "train"
    (metrics,) = train.glob(f"metrics-{START}-*.jsonl")
    records = rows(metrics)
    warm = records[WARMUP:]
    assert len(warm) == 10 and [r["version"] for r in records] == list(range(START, END))
    assert all(r["unique"] == 3072 and r["optimizer_steps"] == 24 and r["epochs"] == 2 for r in records)
    assert [r["behavior_version"] for r in records] == [START, *range(START, END - 1)]
    boundary = read(train / f"boundary-{END}.json")
    assert boundary["weights"]["current"]["sha256"] == records[-1]["sha"] == sha(train / f"v{END}.npz")
    assert boundary["weights"]["previous"]["sha256"] == records[-2]["sha"]
    duration = read(train / "times.json")["training"] - records[WARMUP - 1]["seconds"]
    (episodes,) = train.glob(f"episodes-{START}-*.jsonl")
    errors = [r for r in rows(episodes) if r["status"] == "host_error"]
    ram = [r for r in rows(folder / "ram.jsonl") if "groups" in r]
    singles = sum(r["inference_batches"][0] for r in warm) if "inference_batches" in warm[0] else None
    pairs = sum(r["inference_batches"][1] for r in warm) if singles is not None else 0
    return dict(
        inference_backend="native (required)" if label.startswith("B") else "numpy",
        inference_singles=singles, inference_pairs=pairs,
        paired_row_fraction=2 * pairs / (singles + 2 * pairs) if singles is not None else 0,
        decisions=len(warm) * 3072, warm_generations=len(warm), warm_seconds=duration,
        decisions_per_second=len(warm) * 3072 / duration,
        actor_seconds=mean(r["barrier"] - r["dispatch"] for r in warm),
        learner_seconds=mean(r["learner_end"] - r["learner_start"] for r in warm),
        lean_learner_seconds=mean(r["learner_end"] - r["learner_start"] for r in warm
                                  if "value_mse_after" not in r),
        learner_by_gen=[r["learner_end"] - r["learner_start"] for r in warm],
        weight_export_seconds=mean(r["weights_checkpoint_seconds"] for r in warm),
        checkpoint_seconds=read(train / f"checkpoint-time-{END}.json")["seconds"],
        warm_host_errors=sum(r["version"] >= START + WARMUP for r in errors),
        host_errors=len(errors),
        error_details=errors,
        private_peak_gib=max(r["private"] for r in ram) / GIB,
        rss_peak_gib=max(sum(g["rss"] for g in r["groups"].values()) for r in ram) / GIB,
        vram_peak_allocated_gib=max(r["vram_peak_allocated"] for r in warm) / GIB,
        vram_peak_reserved_gib=max(r["vram_peak_reserved"] for r in warm) / GIB,
        metrics=metrics.relative_to(OUT).as_posix(), episodes=episodes.relative_to(OUT).as_posix(),
    )


def compare():
    order = ("A5", "B6", "A6", "B7", "A7", "B8")
    runs = {label: summarize(label) for label in order}
    averages = {}
    for arm, labels in (("baseline", order[::2]), ("candidate", order[1::2])):
        samples = [runs[label] for label in labels]
        averages[arm] = dict(
            decisions_per_second=sum(r["decisions"] for r in samples) / sum(r["warm_seconds"] for r in samples),
            median_run_decisions_per_second=median(r["decisions_per_second"] for r in samples),
            actor_seconds=mean(r["actor_seconds"] for r in samples),
            paired_row_fraction=mean(r["paired_row_fraction"] for r in samples),
            host_errors=sum(r["host_errors"] for r in samples),
            learner_seconds=mean(r["learner_seconds"] for r in samples),
        )
    copy = checkpoint_copy()
    files = ("ppo_actor.py", "ppo_timed.py", "numeric.py", "schema10_features.py",
             "schema10_effects.py", "schema10_model.py", "schema10_native.py", "schema10_actor.dll")
    code = {name: sha(OUT / "code-B6" / name) for name in files}
    for name in files:
        assert all(code[name] == sha(OUT / f"code-{label}" / name) for label in order[1::2])
    write(OUT / "summary.json", dict(
        pilot_runs={label: summarize(label) for label in ("A1", "B1", "B2", "A2", "B3", "A3", "B4", "A4", "B5")
                    if (OUT / label / "train/times.json").exists()},
        base_commit=git("rev-parse", BASE).decode().strip(), machine=os.environ["COMPUTERNAME"],
        python=sys.version, runtime_sha256=sha(RUNTIME / "runtime.json"),
        original_sha256={f.name: sha(f) for f in copy.iterdir()}, candidate_sha256=code,
        topology=[12, 2], horizon=128, minibatch=256, precision="FP32", rollout_mode="overlap",
        benchmark_order=order, runs=runs, averages=averages,
    ))


if __name__ == "__main__":
    for label in sys.argv[1:]:
        if label == "--summary":
            compare()
        elif "-profile" in label:
            run(label, end=1761)
        else:
            run(label)
            print(json.dumps(summarize(label), indent=2), flush=True)
