"""Continuous Schema 14 PPO. Restart explicitly from the last published boundary."""
import argparse
from dataclasses import replace
import json
import math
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


MACRO_MANIFEST = "9b5d3755db33aece7558658f5f140f7c77d7fc037f489f1946e0f75d2759a801"


MODE_MANIFEST = "bd10589fa1d1b9d00bf8831a387a9a3e7c08ca030865e094fec177e8abd69770"
MODE_DLL = ROOT / "artifacts/schema14-native-mode-v1/schema14_native.dll"
SEQUENCE_MANIFEST = "f42408ed4bfb4ec490f21f0f17c9093a3ae7313de33e6022f2c5618724e3527d"
CURSE_MANIFEST = "884064b488a1b8eb4bb60f3a9ffaef3147a8821135e15b121d6ac93459a65e0c"
EVENT_MANIFEST = "b55936d1d73b3ed431a05d3e3735f0bce3df7d1ca9b758939fd93a127fb044d4"
CALC_MANIFEST = "8c1d25ac5e4951a11df0d503bb62126a22d328470b42fa595492651ccd3b6574"
EVENTS = (EVENT_MANIFEST, CALC_MANIFEST)
CURSED = (CURSE_MANIFEST, *EVENTS)
SEQUENCED = (SEQUENCE_MANIFEST, *CURSED)
MODES = (MODE_MANIFEST, *SEQUENCED)
ROUTES = (MACRO_MANIFEST, *MODES)
COMBAT_V2 = (COMBAT_MANIFEST, *ROUTES)


def actor_dll(identity):
    return MODE_DLL if identity in MODES else DLL


def published_contract(train, latest):
    if latest is None:
        return COMBAT_MANIFEST
    identity = latest.get("manifest")
    if (identity not in (MANIFEST, *COMBAT_V2) or
            json.loads((train / "protocol.json").read_bytes()) != dict(schema=14, manifest=identity)):
        raise ValueError("Unexpected checkpoint identity or incomplete host migration")
    return identity


def guard():
    return check(SHA, retired=True)


def _nonfinite_paths(value, path="row"):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _nonfinite_paths(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            yield from _nonfinite_paths(child, f"{path}[{i}]")
    elif isinstance(value, float) and not math.isfinite(value):
        yield f"{path}={value}"


def append(path, rows):
    with path.open("a", encoding="utf8") as file:
        for row in rows:
            try:
                file.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            except ValueError as exc:
                raise ValueError(f"{path.name} invalid JSON fields {list(_nonfinite_paths(row))[:10]}") from exc


PHASE_TWO = 4512
PHASE_THREE = 27408
PHASE_THREE_POLISH = 28832
POLISH_ROWS = 8192
POLISH_HALF_LIFE = 40_000_000
HEAD_BF16 = True
GROUP_CACHE = True
OVERLAP_NATIVE = True


def check_publication(train, version):
    """Refuse orphaned files without changing any checkpoint or pointer."""
    if type(version) is not int or version < 0:
        raise ValueError("Invalid published version")
    if version and not (train / f"v{version}.pt").is_file():
        raise FileNotFoundError(f"Missing published checkpoint v{version}")
    conflicts = []
    for path in train.iterdir():
        name = path.name.lower()
        if (name == "latest.tmp" or name.startswith("tmp")
                or (name.startswith("v") and name.endswith(".pt")
                    and (not name[1:-3].isascii() or not name[1:-3].isdigit()
                         or int(name[1:-3]) > version))):
            conflicts.append(path.name)
    if conflicts:
        raise RuntimeError(f"Unpublished checkpoint files after v{version}, review required: "
                           + ", ".join(sorted(conflicts)[:10]))


def release_update_cache(torch, *, desktop):
    """As in the paced learner, reclaim unused device and pinned host buffers."""
    reserved = torch.cuda.memory_reserved()
    started = time.perf_counter()
    torch.cuda.empty_cache()
    prefix = "desktop" if desktop else "full"
    metrics = {"desktop_low_memory": desktop, f"{prefix}_released_bytes": reserved - torch.cuda.memory_reserved()}
    release_host = getattr(getattr(torch, "accelerator", None), "empty_host_cache", None)
    if release_host is not None:
        stats = getattr(torch.cuda.memory, "host_memory_stats", None)
        host = stats() if stats else {}
        before = host.get("allocated_bytes.current")
        release_host()
        if before is not None:
            after = stats()
            metrics[f"{prefix}_host_released_bytes"] = before - after["allocated_bytes.current"]
            metrics["pinned_host"] = dict(allocated_before=before,
                                          allocated_after=after["allocated_bytes.current"],
                                          active_after=after.get("active_bytes.current"),
                                          allocated_peak=after.get("allocated_bytes.peak"))
    metrics[f"{prefix}_trim_seconds"] = time.perf_counter() - started
    return metrics


def configure_practice(*, desktop=False, sequencing=False, events=False, turn_barrier=False):
    from schema14_practice import OPENINGS, RULE
    from schema14_selection import SELECTOR
    os.environ.update(STS2_S14_PRACTICE=RULE, STS2_S14_RESTORE="1",
                      STS2_S14_SELECTOR=SELECTOR, STS2_S14_OPENINGS=OPENINGS)
    from schema14_cpu import check_bundle
    from schema14_save_bundle import verify
    cpu = ROOT / "artifacts/perf06-s14-20261216-opt4-mode"
    if events:
        from schema14_event_bundle import NAME
    else:
        from schema14_sequence_bundle import NAME
    from schema14_save_bundle import SYNC_DIR
    save = ROOT / "artifacts" / (NAME if sequencing else SYNC_DIR)
    check_bundle(cpu)
    verify(save)
    if turn_barrier:
        if not (sequencing and events):
            raise ValueError("Turn barrier requires the event host")
        # Preserve the checkpoint's event protocol and verify the runtime patch separately.
        from schema14_void_bundle import NAME as patched
        save = ROOT / "artifacts" / patched
        verify(save)
    os.environ.update(STS2_S14_CPU=str(cpu), STS2_S14_SINGLE="1", STS2_S14_SAVE=str(save),
                      STS2_S14_MICRO="128" if desktop else "512",
                      STS2_S14_LOW_MEMORY="1" if desktop else "0", STS2_S14_GROUP_CACHE=str(int(GROUP_CACHE)),
                      STS2_S14_OVERLAP_NATIVE=str(int(OVERLAP_NATIVE and not desktop)))


def checkpoint_plan(contract_plan, manifest, version):
    """The pinned boundary still has the original plan. Its first update applies polish."""
    if manifest in MODES and version > PHASE_THREE_POLISH:
        return replace(contract_plan, effective_rows=POLISH_ROWS, half_life=POLISH_HALF_LIFE)
    return contract_plan


def configure_stage(run):
    """Advance only at the approved boundary, including retries from that boundary."""
    if run.version == PHASE_TWO and run.stage == 0:
        run.advance_stage()
    if run.version == PHASE_THREE and run.stage == 1:
        run.advance_stage()
    if run.version == PHASE_THREE_POLISH and (
            run.plan.effective_rows != POLISH_ROWS or run.plan.half_life != POLISH_HALF_LIFE):
        run.configure_polish(effective_rows=POLISH_ROWS, half_life=POLISH_HALF_LIFE)
    stage = int(run.version >= PHASE_TWO) + int(run.version >= PHASE_THREE)
    if run.stage != stage:
        raise ValueError("Unexpected Schema 14 stage at this checkpoint")
    expected_eff = POLISH_ROWS if run.version >= PHASE_THREE_POLISH else 4096
    expected_hl = POLISH_HALF_LIFE if run.version >= PHASE_THREE_POLISH else 10_000_000
    expected = ((24576, 2e-4, 12), (49152, 1e-4, 24), (98304, 5e-5, 2 * 98304 // expected_eff))[stage]
    decisions = (run.version + max(0, run.version - PHASE_TWO)
                 + 2 * max(0, run.version - PHASE_THREE)) * 24576
    if (run.plan.schedule(stage) != expected or run.plan.effective_rows != expected_eff
            or run.plan.half_life != expected_hl
            or run.optimizer.param_groups[0]["lr"] != expected[1]
            or run.decisions != decisions):
        raise ValueError("Unexpected rollout, rate or cumulative count")
    return expected


def block_sizes(start, *, desktop=False):
    if start in (PHASE_TWO, PHASE_THREE, PHASE_THREE_POLISH):
        yield 4
        start += 4
    if start == 0:
        yield 4
        start = 4
    if start in (5648, 6528):
        yield 16  # Confirm the first shared-bank checkpoint early.
        start += 16
    end = (start // 256 + 1) * 256
    interval = 16 if desktop else 64
    while start < end:
        size = interval - start % interval
        yield size
        start += size


def sequence_start(train, identity, version):
    """Only the transition boundary may have a fresh gradient sampler."""
    if identity not in SEQUENCED:
        return None
    receipt = json.loads((train / "sequence-start.json").read_bytes())
    start = receipt["version"]
    if (type(start) is not int or start <= PHASE_THREE_POLISH or start % 16
            or start > version or receipt["manifest"] != SEQUENCE_MANIFEST):
        raise ValueError("Invalid sequencing transition")
    return start


def curse_start(train, identity, version, transition):
    if identity not in CURSED:
        return None
    receipt = json.loads((train / "curse-start.json").read_bytes())
    start = receipt["version"]
    if (type(start) is not int or start <= transition or start % 16 or start > version
            or receipt["manifest"] != CURSE_MANIFEST or receipt["terms"] != 25827):
        raise ValueError("Invalid curse transition")
    return start


def event_start(train, identity, version, curse):
    if identity not in EVENTS:
        return None
    receipt = json.loads((train / "event-start.json").read_bytes())
    start = receipt["version"]
    if (type(start) is not int or curse is None or start <= curse or start % 16 or start > version
            or receipt["manifest"] != EVENT_MANIFEST or receipt["terms"] != 27634):
        raise ValueError("Invalid event transition")
    return start


def publication_count(run, transition, *, desktop=False, curse=None, event=None):
    count = next(block_sizes(run.version, desktop=desktop))
    if transition is not None:
        if not run.aux234 or run.aux.enabled != (2, 3, 4):
            raise ValueError("Missing combat forecasts")
        first = run.version == transition
        if first != (run.aux.controller.microbatches == 0):
            raise ValueError("Inconsistent gradient sampler on resume")
        if first or run.version in (curse, event):
            return 4
    return count


def inference_bundle(desktop, gpu_inference):
    if not gpu_inference:
        return None
    if not desktop:
        raise ValueError("GPU actor inference requires desktop mode")
    from schema14_gfx_build import BUNDLE, check_deployment
    return check_deployment(BUNDLE)


def recycle_due(origin, version, private_bytes):
    """Only retire at a normal publication, never during the first block."""
    age = version - origin
    limit = (7.0 if version >= PHASE_THREE else 5.5) * 2**30
    return (version % 64 == 0 and age >= 64 and
            (age >= 256 or private_bytes >= limit))


def main(out, resume, *, desktop=False, gpu_inference=False, supervised=False):
    if out.resolve() != OUT.resolve():
        raise ValueError("Unexpected main path")
    if os.name == "nt":
        try:
            import psutil
            psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    stopped()
    guard()
    device_folder = inference_bundle(desktop, gpu_inference)
    import torch
    from schema14_pipeline import Plan, fast18b_pipeline
    from schema14_residency import reclaim
    from schema14_env import _codec, _writer
    from schema14_packed import projection, slice_ext
    if not (_codec() and _writer() and projection() and slice_ext()):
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
    if gpu_inference and (identity not in COMBAT_V2 or not resume or latest["version"] <= PHASE_TWO):
        raise ValueError("GPU actor inference requires the verified phase 2 resume")
    version = latest["version"] if resume else 0
    transition = sequence_start(train, identity, version)
    curse = curse_start(train, identity, version, transition)
    event = event_start(train, identity, version, curse)
    origin = version
    recycle = False
    check_publication(train, version)
    if not resume:
        (train / "protocol.json").write_text(json.dumps(dict(schema=14, manifest=identity)))
    if identity in COMBAT_V2:
        configure_practice(desktop=desktop, sequencing=identity in SEQUENCED, events=identity in EVENTS,
                           turn_barrier=identity == CALC_MANIFEST and version >= 31488)
        if version >= 5648:
            if version >= 6528:
                from schema14_curriculum import VERSION
            else:
                from schema14_bank import VERSION
            os.environ["STS2_S14_BANK"] = VERSION
            if identity in ROUTES and version >= 11904:
                from schema14_human_pool import VERSION as human_version, RESET_VERSION, CHAIN_VERSION, roster
                reset = version >= 12112
                for lane in range(6):
                    roster(ROOT / "artifacts/human-decks", lane, reset=reset)
                os.environ["STS2_S14_HUMAN"] = RESET_VERSION if reset else human_version
                if identity in MODES and version >= 15120:
                    os.environ["STS2_S14_HUMAN"] = CHAIN_VERSION
                    if version >= 16128:
                        from schema14_gap import V3_VERSION, V4_VERSION, current_version
                        if version >= PHASE_THREE_POLISH:
                            os.environ["STS2_S14_GAP"] = V4_VERSION
                        elif version >= 23888:
                            os.environ["STS2_S14_GAP"] = V3_VERSION
                        else:
                            os.environ["STS2_S14_GAP"] = current_version()
        if GROUP_CACHE or OVERLAP_NATIVE:
            from schema14_workers import overlap_extension
            overlap_extension()
    (out / "supervisor.pid").write_text(str(os.getpid()))
    while not stop.exists():
        guard()
        start = version
        sid = uuid.uuid4().hex
        with tempfile.TemporaryDirectory(dir=out) as folder, fast18b_pipeline(
                folder, lane_count=24, groups=8, guard=guard, dll=actor_dll(identity), seed=141,
                plan=Plan(micro_rows=256, half_life=10_000_000), device="cuda",
                capture_private=True, resume=train / f"v{start}.pt" if start else None,
                combat_v2=identity in COMBAT_V2, desktop=desktop,
                macro_v1=identity in ROUTES, mode_emb=identity in MODES,
                sequencing=identity in SEQUENCED,
                curses=identity in CURSED, events=identity in EVENTS, calc=identity == CALC_MANIFEST,
                aux234=transition is not None,
                hl_gauss=identity in MODES and start >= 16816,
                bf16=(identity in MODES and not desktop and
                      os.getenv("STS2_S14_NATIVE_BF16") == "1"),
                device_folder=device_folder) as p:
            if p.manifest != identity or p.run.version != start:
                raise RuntimeError("Unexpected training contract")
            if event is not None and (len(p.run.streams) != 24 or any(
                    stream.get("event_start") != event for stream in p.run.streams.values())):
                raise RuntimeError("Event stream schedule disagrees with receipt")
            rows, lr, steps = configure_stage(p.run)
            for block in p.run.learner.actor.trunk.blocks:
                block.bf16 = True
            from schema14_heads import configure_heads
            configure_heads(p.run.learner, HEAD_BF16)
            if identity in SEQUENCED and len(p.contract["vocab"]) > 25794:
                p.run.ext_emb_boost = (25794, 20.0, 6.0)
            # No learner work can start until the first collection completes.
            # Check both sides, including on an in-process pipeline reload.
            restored_free = guard()
            restored_memory = reclaim(desktop=desktop, age=0)
            append(out / "segments.jsonl", [dict(event="start", segment=sid, generation=start)])
            print("ready", sid, start, guard(), flush=True)
            from schema14_headroom import Schedule
            schedule = Schedule(out / "paired-evals", desktop)
            low = {}

            def sample_guard():
                try:
                    free = guard()
                except RuntimeError as exc:
                    if str(exc).startswith("Pilot headroom:"):
                        # Capture the ROCm allocator before exception unwinding frees buffers.
                        try:
                            print("pressure", p.run.version, str(exc),
                                  "allocated", torch.cuda.memory_allocated(),
                                  "reserved", torch.cuda.memory_reserved(), flush=True)
                        except Exception:
                            pass
                    raise
                for key in ("ram", "commit"):
                    low[key] = min(low.get(key, free[key]), free[key])
                return free

            def updated(row):
                v = row["version"] - 1
                if (row["optimizer_steps"] != steps or row["behavior_version"] != max(0, v-1)
                        or row["rows"] != rows or row["rate"] != lr or row["stage"] != p.run.stage):
                    raise RuntimeError("Invalid training schedule")
                episodes = sorted(row.pop("episodes"), key=lambda e: (e["offset"], e["lane"]))
                if len(episodes) != row["terminal"]:
                    raise ValueError("Incomplete terminal reports")
                practices = [e for e in episodes if e.get("practice")]
                replays = [e for e in episodes if e.get("seed_replay")]
                episodes = [e for e in episodes if not e.get("practice") and not e.get("seed_replay")]
                if os.getenv("STS2_S14_GAP"):
                    row.update(solver_mix=os.environ["STS2_S14_GAP"], seed_replay_episodes=len(replays),
                               seed_replay_wins=sum(e["win"] for e in replays),
                               seed_replay_limits=sum(e["step_limit"] for e in replays))
                if gpu_inference != (row.get("public_device") is not None):
                    raise ValueError("Unexpected actor inference mode")
                # The update has returned, so its transient tensors are no longer live.
                # Give back inactive ROCm slabs while the next collection finishes.
                learned = time.perf_counter()
                row.update(release_update_cache(torch, desktop=desktop))
                # Retain the existing post-update guard even if the following
                # optional maintenance would restore the physical margin.
                sample_guard()
                row["residency"] = reclaim(desktop=desktop, age=row["version"] - origin,
                                           reduced=schedule.reason != "full")
                if p.bf16:
                    from schema14_native import BF16_SHA
                    row.update(native_precision="bf16", native_abi=6, native_sha256=BF16_SHA)
                if v == start:
                    row["segment_residency"] = dict(restored_memory, free_before=restored_free)
                end = time.perf_counter()
                row.update(serial_collection=desktop, memory_mode=schedule.reason, mode="desktop" if desktop else "full", active_groups=p.workers.active_groups,
                           actor_backend="gpu" if gpu_inference else "native",
                           host_gc_conserve=9 if desktop else None,
                           native_overlap=os.getenv("STS2_S14_OVERLAP_NATIVE") == "1",
                           group_cache=os.getenv("STS2_S14_GROUP_CACHE") == "1",
                           gpu_allocated_bytes=torch.cuda.memory_allocated(),
                           gpu_reserved_bytes=torch.cuda.memory_reserved(),
                           cpu_packer=True, cpu_bundle=Path(os.getenv("STS2_S14_CPU", "")).name,
                           singleton_bypass=True, save_backed=True,
                           save_bundle=Path(os.environ["STS2_S14_SAVE"]).name,
                           sequencing=identity in SEQUENCED, curse_persistence=identity in CURSED,
                           event_offers=identity in EVENTS,
                           tactical_calc=identity == CALC_MANIFEST,
                           ext_emb_boost=list(p.run.ext_emb_boost) if p.run.ext_emb_boost else None,
                           vocab_size=len(p.contract["vocab"]),
                           head_bf16=HEAD_BF16, practice_openings=os.environ.get("STS2_S14_OPENINGS"),
                           human_mix=os.getenv("STS2_S14_HUMAN"),
                           practice_bank=os.getenv("STS2_S14_BANK"),
                           practice_lanes=6 if os.getenv("STS2_S14_BANK") else 3,
                           practice_selector=os.environ.get("STS2_S14_SELECTOR"),
                           learner_bf16=p.run.learner.actor.trunk.blocks[0].bf16,
                           practice_episodes=len(practices), practice_wins=sum(e["win"] for e in practices),
                           practice_rule=os.environ.get("STS2_S14_PRACTICE"))
                for e in episodes:
                    e["version"] = v
                row.update(version=v, unique=row["rows"], epochs=2, horizon=rows // p.contract["lanes"],
                           minibatch=row["effective_rows"], learning_rate=row["rate"],
                           gae_lambda=row["macro_lambda"], step_limits=sum(e["step_limit"] for e in episodes),
                           learner_end=end, learner_start=learned-row["update_seconds"],
                           gradient_norm_max=row["peak_grad_norm"], timestamp=time.time(),
                           free=sample_guard(), manifest=p.manifest)
                row["min_headroom_gib"] = dict(low)
                low.clear()
                append(out / "ram.jsonl", [dict(segment=sid, seconds=end,
                       available=int(row["free"]["ram"] * 2**30),
                       commit_free=int(row["free"]["commit"] * 2**30))])
                append(train / f"episodes-{start}-{sid}.jsonl", episodes)
                append(train / f"metrics-{start}-{sid}.jsonl", [row])
                schedule.acknowledge(row)
                print("update", v+1, end, len(episodes), row["free"], flush=True)

            # Rejoin the same rotation grid after the initial short checkpoint.
            # Recalculate after each drain. A reduced pass may finish on the
            # 16-grid before the next regular full-speed publication.
            limit = (start // 256 + 1) * 256
            while version < limit:
                count = publication_count(p.run, transition, desktop=desktop, curse=curse, event=event)
                if stop.exists():
                    break
                check_publication(train, version)
                p.run_block(count, guard=sample_guard, on_update=updated, schedule=schedule,
                            stop_requested=lambda: stop.exists() or schedule.reason != "full")
                guard()
                version = p.run.version
                # Immutable checkpoints, with three recent boundaries and sparse milestones.
                target = train / f"v{version}.pt"
                p.save(target)
                tmp = pointer.with_suffix(".tmp")
                with tmp.open("x", encoding="utf-8") as handle:
                    json.dump(dict(version=version, manifest=p.manifest), handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                tmp.replace(pointer)
                print("saved", version, flush=True)
                try:
                    from schema14_retention import prune
                    removed = prune(train, version, p.manifest, execute=True)
                    if removed:
                        print("retired checkpoints", removed, flush=True)
                except Exception as exc:
                    print("checkpoint retention deferred", repr(exc), flush=True)
                if supervised and not stop.exists():
                    import psutil
                    private = psutil.Process().memory_info().private
                    if recycle_due(origin, version, private):
                        recycle = True
                        break
            append(out / "segments.jsonl", [dict(event="end", segment=sid, end_generation=version)])
        if recycle and not stop.exists():
            check_publication(train, version)
            guard()
            print("recycle", version, os.getpid(), flush=True)
            return
        # A new segment must not load a second learner over idle references.
        del updated, p
        import gc
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--supervised-recycle", action="store_true")
    parser.add_argument("--desktop", "--half-speed", action="store_true",
                        help="Run at most four worker groups concurrently and conserve host memory")
    parser.add_argument("--gpu-inference", action="store_true",
                        help="Use the verified gfx1201 public trunk in desktop mode")
    args = parser.parse_args()
    if args.gpu_inference and not (args.desktop and args.resume):
        parser.error("--gpu-inference requires --desktop --resume")
    lock = os.open(ROOT / "artifacts/s14-cpu.lock",
                   os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY)
    try:
        main(args.out, args.resume, desktop=args.desktop, gpu_inference=args.gpu_inference,
             supervised=args.supervised_recycle)
    finally:
        os.close(lock)
