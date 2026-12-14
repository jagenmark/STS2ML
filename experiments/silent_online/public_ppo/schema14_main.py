"""Continuous Schema 14 PPO. Restart explicitly from the last published boundary."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

from schema14_pilot import ROOT, check
from schema14_speed import stopped

OUT = ROOT / "artifacts/public-ppo-schema14-v114-main"
DLL = ROOT / "artifacts/schema14-native-ig9b1bb4/schema14_native.dll"
SHA = "d2cedd93565b92a58e4238bd5a6c3e3dc2adad0befae5d5fa21bce3b1da543e9"
MANIFEST = "af2e04f660842ee3d3d2f5ea8c1f80a93bf16691dad07e1f0fa4e8c6b056a609"
COMBAT_MANIFEST = "23da3bf868fd348a5e4280da7050c2359ec174dfe40daf75cc0253ff029c105a"


def published_contract(train, latest):
    if latest is None:
        return COMBAT_MANIFEST
    identity = latest.get("manifest")
    if (identity not in (MANIFEST, COMBAT_MANIFEST) or
            json.loads((train / "protocol.json").read_bytes()) != dict(schema=14, manifest=identity)):
        raise ValueError("Unexpected checkpoint identity or incomplete host migration")
    return identity


def guard():
    return check(SHA, retired=True)


def append(path, rows):
    with path.open("a", encoding="utf8") as file:
        file.writelines(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows)


def block_sizes(start):
    if start == 0:
        yield 4
        start = 4
    end = (start // 256 + 1) * 256
    while start < end:
        size = 64 - start % 64
        yield size
        start += size


def main(out, resume):
    if out.resolve() != OUT.resolve():
        raise ValueError("Unexpected main path")
    stopped()
    guard()
    import torch
    from schema14_pipeline import Plan, fast18b_pipeline
    from schema14_env import _codec, _writer
    from schema14_packed import projection
    if not (_codec() and _writer() and projection()):
        raise RuntimeError("Missing compiled wire dependencies")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train = out / "train"
    stop = out / "STOP"
    if stop.exists():
        raise RuntimeError("Schema 14 is paused")
    train.mkdir(parents=True, exist_ok=resume)
    pointer = train / "latest.json"
    latest = json.loads(pointer.read_bytes()) if resume else None
    identity = published_contract(train, latest)
    version = latest["version"] if resume else 0
    if not resume:
        (train / "protocol.json").write_text(json.dumps(dict(schema=14, manifest=identity)))
    if identity == COMBAT_MANIFEST:
        from schema14_practice import RULE
        os.environ["STS2_S14_PRACTICE"] = RULE
        from schema14_selection import SELECTOR
        os.environ["STS2_S14_RESTORE"] = "1"
        os.environ["STS2_S14_SELECTOR"] = SELECTOR
    (out / "supervisor.pid").write_text(str(os.getpid()))
    while not stop.exists():
        guard()
        start = version
        sid = uuid.uuid4().hex
        with tempfile.TemporaryDirectory(dir=out) as folder, fast18b_pipeline(
                folder, lane_count=24, groups=8, guard=guard, dll=DLL, seed=141,
                plan=Plan(micro_rows=256, half_life=10_000_000), device="cuda",
                capture_private=True, resume=train / f"v{start}.pt" if start else None,
                combat_v2=identity == COMBAT_MANIFEST) as p:
            if p.manifest != identity or p.run.version != start:
                raise RuntimeError("Unexpected training contract")
            for block in p.run.learner.actor.trunk.blocks:
                block.bf16 = True
            append(out / "segments.jsonl", [dict(event="start", segment=sid, generation=start)])
            print("ready", sid, start, guard(), flush=True)

            def updated(row):
                end = time.perf_counter()
                v = row["version"] - 1
                if row["optimizer_steps"] != 12 or row["behavior_version"] != max(0, v-1):
                    raise RuntimeError("Invalid training schedule")
                episodes = sorted(row.pop("episodes"), key=lambda e: (e["offset"], e["lane"]))
                if len(episodes) != row["terminal"]:
                    raise ValueError("Incomplete terminal reports")
                practices = [e for e in episodes if e.get("practice")]
                episodes = [e for e in episodes if not e.get("practice")]
                row.update(practice_selector=os.environ.get("STS2_S14_SELECTOR"),
                           learner_bf16=p.run.learner.actor.trunk.blocks[0].bf16,
                           practice_episodes=len(practices), practice_wins=sum(e["win"] for e in practices),
                           practice_rule=os.environ.get("STS2_S14_PRACTICE"))
                for e in episodes:
                    e["version"] = v
                row.update(version=v, unique=row["rows"], epochs=2, horizon=1024,
                           minibatch=row["effective_rows"], learning_rate=row["rate"],
                           gae_lambda=row["macro_lambda"], step_limits=sum(e["step_limit"] for e in episodes),
                           learner_end=end, learner_start=end-row["update_seconds"],
                           gradient_norm_max=row["peak_grad_norm"], timestamp=time.time(),
                           free=guard(), manifest=p.manifest)
                append(out / "ram.jsonl", [dict(segment=sid, seconds=end,
                       available=int(row["free"]["ram"] * 2**30),
                       commit_free=int(row["free"]["commit"] * 2**30))])
                append(train / f"episodes-{start}-{sid}.jsonl", episodes)
                append(train / f"metrics-{start}-{sid}.jsonl", [row])
                print("update", v+1, end, len(episodes), row["free"], flush=True)

            # Rejoin the same rotation grid after the initial short checkpoint.
            for count in block_sizes(start):
                if stop.exists():
                    break
                p.run_block(count, guard=guard, on_update=updated, stop_requested=stop.exists)
                guard()
                version = p.run.version
                # Immutable checkpoints, with three recent boundaries and sparse milestones.
                target = train / f"v{version}.pt"
                p.save(target)
                tmp = pointer.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(version=version, manifest=p.manifest)))
                tmp.replace(pointer)
                print("saved", version, flush=True)
                for old in range(version - 240, version - 191, 16):
                    if old > 0 and old % 512 and old % 16 == 0 and old not in (3920, 4032):
                        (train / f"v{old}.pt").unlink(missing_ok=True)
            append(out / "segments.jsonl", [dict(event="end", segment=sid, end_generation=version)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    lock = os.open(ROOT / "artifacts/s14-cpu.lock",
                   os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY)
    try:
        main(args.out, args.resume)
    finally:
        os.close(lock)
