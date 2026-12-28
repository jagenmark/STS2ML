"""Session-independent Schema 15 supervisor. Legacy remains the default.

Scratch resumes an existing cold-start publication, checks Block 1 before
leaving each milestone, and tracks raw, 5M and 40M EMA wins independently.
"""

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter, sleep

REPO = Path(__file__).resolve().parent.parent
LIVE = REPO / "artifacts" / "public-ppo-schema15-v114-main"
TRAIN = LIVE / "train"
PYTHON = REPO / ".venv" / "rocm" / "Scripts" / "python.exe"
EVAL_SCRIPT = REPO / "scripts" / "schema15_eval_milestone.py"
STATE_PATH = LIVE / "supervisor_state.json"

CPU = REPO / ".venv/cpu/Scripts/python.exe"
SCRATCH_EVAL = REPO / "scripts/schema15_scratch_eval.py"
SCRATCH_KEYS = ("raw", "ema5m", "ema")
SCRATCH_MILESTONES = (512, 768, 1024)
INITIAL_MILESTONES = (128, 256, 512, 896)
MILESTONE_STEP = 512
MIN_DISK_GIB = 12.0
KEEP_UNPINNED_CHECKPOINTS = 4
DESKTOP_MIN_RAM_GIB = 4.8
DESKTOP_MIN_COMMIT_GIB = 7.2
MAX_SAME_CKPT_RETRIES = 3


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def next_milestone(v: int, mode="legacy") -> int:
    points = SCRATCH_MILESTONES if mode == "scratch" else INITIAL_MILESTONES
    for m in points:
        if v < m:
            return m
    return points[-1] + ((v - points[-1]) // MILESTONE_STEP + 1) * MILESTONE_STEP


def current_version() -> int:
    latest = json.loads((TRAIN / "latest.json").read_text(encoding="utf-8"))
    return int(latest["version"])


def free_disk_gib() -> float:
    return shutil.disk_usage(REPO).free / (1 << 30)


def free_ram_commit_gib() -> tuple[float, float]:
    status = (ctypes.c_ulonglong * 8)()
    status[0] = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Cannot sample Windows memory headroom")
    return status[2] / (1 << 30), status[4] / (1 << 30)


def is_desktop_ram_yield(live_dir: Path = LIVE) -> bool:
    if has_nonfinite_error() or free_disk_gib() < 15.0:
        return False
    for p in (live_dir / "resume.json", live_dir / "run.json"):
        if not p.exists():
            continue
        try:
            err = str(json.loads(p.read_text(encoding="utf-8", errors="ignore")).get("error") or "")
        except Exception:
            continue
        if "Helmer desktop guard tripped" in err or "Desktop four-sample restart gate unavailable" in err:
            return True
    return False


def sleep_with_stop_check(seconds: int, live_dir: Path = LIVE) -> bool:
    """Sleep up to `seconds`, returning True early if STOP appears."""
    remaining = seconds
    while remaining > 0:
        if (live_dir / "STOP").exists():
            return True
        step = min(5, remaining)
        sleep(step)
        remaining -= step
    return (live_dir / "STOP").exists()


def _is_reparse(path: Path) -> bool:
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def _safe_rmtree_no_junctions(root: Path) -> int:
    """Remove a directory tree without ever recursing into symlinks or NTFS junctions."""
    if _is_reparse(root) or not root.is_dir():
        return 0
    reclaimed = 0
    stack = [root]
    post = []
    while stack:
        cur = stack.pop()
        if _is_reparse(cur):
            continue
        post.append(cur)
        with os.scandir(cur) as it:
            for entry in it:
                p = Path(entry.path)
                if _is_reparse(p):
                    raise RuntimeError(f"Refusing to clean reparse point inside {root}: {p}")
                if entry.is_dir(follow_symlinks=False):
                    stack.append(p)
                else:
                    try:
                        reclaimed += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
                    p.unlink()
    for d in reversed(post):
        d.rmdir()
    return reclaimed


def cleanup_finished_lanes(live_dir: Path = LIVE) -> tuple[int, float]:
    """Delete finished `lane-*` temporary host folders after s15_main exits."""
    removed = 0
    reclaimed_bytes = 0
    if not live_dir.is_dir() or _is_reparse(live_dir):
        return 0, 0.0
    for entry in sorted(live_dir.iterdir(), key=lambda p: p.name):
        if not entry.name.startswith("lane-") or _is_reparse(entry) or not entry.is_dir():
            continue
        try:
            reclaimed_bytes += _safe_rmtree_no_junctions(entry)
            removed += 1
        except OSError as exc:
            print(f"[{now_iso()}] [SUPERVISOR] Skipped temp lane cleanup {entry.name}: {exc}", flush=True)
    return removed, reclaimed_bytes / (1 << 30)


def load_state(mode="legacy", practice_lanes=6, effective_rows=8192) -> dict:
    if STATE_PATH.exists():
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        config = state["config"]
        if config.get("mode", "legacy") != mode:
            raise ValueError("Supervisor mode changed")
        if mode == "scratch" and config["effective_rows"] != effective_rows:
            raise ValueError("Supervisor step geometry changed")
        if mode == "scratch" and practice_lanes != config["practice_lanes"]:
            if practice_lanes != 6:
                raise ValueError("Cannot discard an active curriculum")
            config["practice_lanes"] = 6
            state["events"].append(dict(time=now_iso(), event="enable_practice", version=current_version()))
        return state
    state = dict(
        started_at=now_iso(),
        status="starting",
        pid=os.getpid(),
        config=dict(
            optimizer="normuon",
            normuon_lr=5e-5,
            adam_peak_lr=5e-5,
            temperature=0.5,
            micro=512,
            combat_lambda=0.95,
            macro_lambda=0.95,
            entropy=[0.01, 0.05],
        ),
        best_raw=dict(version=51, wins=93, n=192),
        best_ema=dict(version=51, wins=101, n=192),
        milestones={},
        events=[],
    )
    if mode == "scratch":
        state["config"].update(
            mode=mode, normuon_lr=2e-4, adam_peak_lr=2e-4, temperature=1.0,
            effective_rows=effective_rows, shuffle_chunk=8, practice_lanes=practice_lanes,
        )
        for key in SCRATCH_KEYS:
            state[f"best_{key}"] = None
    return state


def save_state(state: dict):
    state["updated_at"] = now_iso()
    state["pid"] = os.getpid()
    state["current_version"] = current_version()
    state["free_disk_gib"] = round(free_disk_gib(), 2)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(STATE_PATH)


def pin_version(v: int, mode="legacy"):
    if not (TRAIN / f"v{v}.pt").exists():
        raise FileNotFoundError(f"Expected checkpoint missing: v{v}.pt")
    pin = TRAIN / f"v{v}.pin"
    if not pin.exists():
        pin.touch()
    if mode == "legacy" and (not (TRAIN / "v51.pin").exists() or not (TRAIN / "v51.pt").exists()):
        raise FileNotFoundError("Original v51.pt / v51.pin must remain intact")


def prune_unpinned_checkpoints(
    train_dir: Path | None = None,
    state: dict | None = None,
    keep_unpinned: int = KEEP_UNPINNED_CHECKPOINTS,
) -> tuple[int, float]:
    """Delete older unpinned v*.pt/.json files, keeping pinned milestones, latest, and the newest unpinned."""
    root = train_dir if train_dir is not None else TRAIN
    if _is_reparse(root) or not root.is_dir():
        return 0, 0.0
    protected: set[int] = set()
    latest_path = root / "latest.json"
    if latest_path.is_file():
        protected.add(int(json.loads(latest_path.read_text(encoding="utf-8"))["version"]))
    for pin in root.glob("v*.pin"):
        if pin.stem[1:].isdigit():
            protected.add(int(pin.stem[1:]))
    if state:
        for key in ("best_raw", "best_ema5m", "best_ema"):
            entry = state.get(key)
            if isinstance(entry, dict) and entry.get("version") is not None:
                protected.add(int(entry["version"]))
        for mk in state.get("milestones", {}):
            if isinstance(mk, str) and mk.startswith("v") and mk[1:].isdigit():
                protected.add(int(mk[1:]))
    unpinned = sorted(
        int(p.stem[1:])
        for p in root.glob("v*.pt")
        if not _is_reparse(p) and p.stem[1:].isdigit() and int(p.stem[1:]) not in protected
    )
    if keep_unpinned > 0:
        to_delete = unpinned[:-keep_unpinned]
    else:
        to_delete = unpinned
    removed = 0
    reclaimed = 0
    for v in to_delete:
        pt = root / f"v{v}.pt"
        if _is_reparse(pt) or not pt.is_file():
            continue
        reclaimed += pt.stat(follow_symlinks=False).st_size
        pt.unlink()
        removed += 1
        rec = root / f"v{v}.json"
        if rec.is_file() and not _is_reparse(rec):
            reclaimed += rec.stat(follow_symlinks=False).st_size
            rec.unlink()
    return removed, reclaimed / (1 << 30)


def scratch_eval(v, state):
    state["status"] = f"evaluating_v{v}"
    save_state(state)
    proc = subprocess.run([str(CPU), "-u", str(SCRATCH_EVAL), "--version", str(v)], cwd=REPO)
    if (LIVE / "STOP").exists():
        return
    if proc.returncode:
        state["status"] = f"evaluation_failed_v{v}"
        save_state(state)
        raise RuntimeError(f"Scratch milestone evaluation failed at v{v}")
    path = LIVE / f"eval-v{v}.json"
    ev = json.loads(path.read_bytes())
    receipt = json.loads((TRAIN / f"v{v}.json").read_bytes())
    if (ev["version"] != v or ev["checkpoint"] != receipt["sha256"]
            or len(ev["seeds"]) != 192 or len(set(ev["seeds"])) != 192
            or set(ev["summary"]) != set(SCRATCH_KEYS)
            or any(row["n"] != 192 for row in ev["summary"].values())):
        raise ValueError("Invalid scratch evaluation")
    milestone = dict(evaluated_at=now_iso(), eval_file=str(path), checkpoint=ev["checkpoint"])
    for key in SCRATCH_KEYS:
        wins = ev["summary"][key]["wins"]
        best = state[f"best_{key}"]
        if best is None or wins > best["wins"]:
            state[f"best_{key}"] = dict(version=v, wins=wins, n=192)
        milestone[f"{key}_wins"] = wins
    state["milestones"][f"v{v}"] = milestone
    save_state(state)
    pruned, freed_gib = prune_unpinned_checkpoints(TRAIN, state)
    if pruned:
        print(
            f"[{now_iso()}] [SUPERVISOR] Pruned {pruned} old unpinned checkpoints "
            f"(+{freed_gib:.2f} GiB, free={free_disk_gib():.2f} GiB)",
            flush=True,
        )


def run_eval(v: int, state: dict):
    out = LIVE / f"eval_v{v}_192.json"
    if not out.exists():
        print(f"[{now_iso()}] [SUPERVISOR] Running paired 192-seed greedy eval for v{v}...", flush=True)
        state["status"] = f"evaluating_v{v}"
        save_state(state)
        cmd = [
            str(PYTHON),
            "-u",
            str(EVAL_SCRIPT),
            "--ckpt",
            str(TRAIN / f"v{v}.pt"),
            "--out",
            str(out),
            "--label",
            f"t05_v{v}",
            "--workers",
            "6",
        ]
        proc = subprocess.run(cmd, cwd=str(REPO))
        if proc.returncode != 0:
            raise RuntimeError(f"Milestone eval failed at v{v} (exit {proc.returncode})")
    ev = json.loads(out.read_text(encoding="utf-8"))
    rw = int(ev["summary_raw"]["wins"])
    ew = int(ev["summary_ema"]["wins"])
    state["milestones"][f"v{v}"] = dict(
        evaluated_at=now_iso(),
        raw_wins=rw,
        ema_wins=ew,
        raw_vs_v0_pp=round(ev["paired_raw_vs_v0"]["delta_pp"], 2),
        ema_vs_v0_pp=round(ev["paired_ema_vs_v0"]["delta_pp"], 2),
        eval_file=str(out),
    )
    if rw > state["best_raw"]["wins"]:
        state["best_raw"] = dict(version=v, wins=rw, n=192)
        pin_version(v)
    if ew > state["best_ema"]["wins"]:
        state["best_ema"] = dict(version=v, wins=ew, n=192)
        pin_version(v)
    save_state(state)
    pruned, freed_gib = prune_unpinned_checkpoints(TRAIN, state)
    if pruned:
        print(
            f"[{now_iso()}] [SUPERVISOR] Pruned {pruned} old unpinned checkpoints "
            f"(+{freed_gib:.2f} GiB, free={free_disk_gib():.2f} GiB)",
            flush=True,
        )
    print(
        f"[{now_iso()}] [SUPERVISOR] Milestone v{v} eval: raw={rw}/192 ({100*rw/192:.2f}%) | "
        f"ema={ew}/192 ({100*ew/192:.2f}%) | best_raw=v{state['best_raw']['version']}({state['best_raw']['wins']}/192)",
        flush=True,
    )


def has_nonfinite_error() -> bool:
    for p in (LIVE / "resume.json", LIVE / "run.json"):
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if "Nonfinite" in txt or "NaN" in txt or "nan" in txt.lower() and "error" in txt.lower():
                try:
                    err = str(json.loads(txt).get("error") or "")
                    if any(tok in err.lower() for tok in ("nonfinite", "nan", "inf")):
                        return True
                except Exception:
                    pass
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("legacy", "scratch"), default="legacy")
    parser.add_argument("--practice-lanes", type=int, choices=(0, 6))
    parser.add_argument("--desktop", action="store_true")
    parser.add_argument("--desktop-groups", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    scratch = args.mode == "scratch"
    if not scratch and args.practice_lanes is not None:
        parser.error("--practice-lanes requires --mode scratch")
    lanes = (args.practice_lanes or 0) if scratch else 6
    protocol = json.loads((TRAIN / "protocol.json").read_bytes())
    if scratch != (protocol.get("init_seed") == 515 and protocol.get("warmups") == 0):
        parser.error("Mode does not match live protocol")
    effective_rows = protocol["effective_rows"] if scratch else 8192
    if scratch and (effective_rows not in (4096, 8192) or protocol["practice_lanes"] > lanes):
        parser.error("Incompatible scratch protocol")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "experiments" / "silent_online" / "public_ppo")
    state = load_state(args.mode, lanes, effective_rows)
    state["config"]["desktop"] = bool(args.desktop)
    state["config"]["desktop_groups"] = args.desktop_groups if args.desktop else None
    if not scratch:
        pin_version(51)
    state["status"] = "running"
    state["events"].append(
        dict(
            time=now_iso(),
            event="supervisor_start",
            version=current_version(),
            desktop=bool(args.desktop),
            desktop_groups=args.desktop_groups if args.desktop else None,
        )
    )
    save_state(state)

    same_ckpt_failures = 0
    last_failed_v = None
    waiting_ram_logged = False

    while True:
        if (LIVE / "STOP").exists():
            state["status"] = "stopped_by_user"
            state["events"].append(dict(time=now_iso(), event="stop_file_detected", version=current_version()))
            save_state(state)
            print(f"[{now_iso()}] [SUPERVISOR] STOP file detected; exiting cleanly.", flush=True)
            return

        cur = current_version()
        needs_panel = (
            scratch and next_milestone(cur - 1, args.mode) == cur
            and f"v{cur}" not in state["milestones"]
        )
        # Match the CPU trace and learner restart guards before taking a retry.
        disk_floor = (15.25 if needs_panel else 15.0) if scratch else MIN_DISK_GIB
        disk = free_disk_gib()
        if disk < disk_floor:
            state["status"] = "stopped_low_disk"
            state["events"].append(dict(time=now_iso(), event="critical_low_disk", free_disk_gib=round(disk, 2)))
            save_state(state)
            raise RuntimeError(f"Critical disk space: {disk:.2f} GiB < {disk_floor} GiB")

        if needs_panel:
            pin_version(cur, args.mode)
            scratch_eval(cur, state)
            continue
        if args.desktop:
            ram_gib, commit_gib = free_ram_commit_gib()
            if ram_gib < DESKTOP_MIN_RAM_GIB or commit_gib < DESKTOP_MIN_COMMIT_GIB:
                state["status"] = "desktop_waiting_ram"
                save_state(state)
                if not waiting_ram_logged:
                    print(
                        f"[{now_iso()}] [SUPERVISOR] Desktop waiting for RAM headroom "
                        f"(ram={ram_gib:.2f}/{DESKTOP_MIN_RAM_GIB} GiB, "
                        f"commit={commit_gib:.2f}/{DESKTOP_MIN_COMMIT_GIB} GiB)...",
                        flush=True,
                    )
                    waiting_ram_logged = True
                sleep_with_stop_check(30)
                continue
            waiting_ram_logged = False
        target = next_milestone(cur, args.mode)
        seg = min(256, target - cur)
        state["status"] = f"training_v{cur}_to_v{target}"
        save_state(state)
        mode_tag = f"{args.mode}+desktop(g={args.desktop_groups})" if args.desktop else args.mode
        print(
            f"\n[{now_iso()}] [SUPERVISOR] Launching s15_main: v{cur} -> milestone v{target} "
            f"(--updates {seg}, mode={mode_tag}, disk={disk:.2f} GiB)",
            flush=True,
        )
        t0 = perf_counter()
        cmd = [
            str(PYTHON), "-u", "-m", "schema15.s15_main", "--live", str(LIVE),
            "--resume", "--mode", args.mode, "--updates", str(seg),
        ]
        if args.desktop:
            cmd.extend(["--desktop", "--desktop-groups", str(args.desktop_groups)])
        if scratch:
            cmd.extend(["--effective-rows", str(effective_rows), "--practice-lanes", str(lanes)])
        else:
            cmd.extend(["--optimizer", "normuon", "--normuon-lr", "5e-5", "--temperature", "0.5"])
        proc = subprocess.run(cmd, cwd=str(REPO), env=env)
        new_v = current_version()
        dt = perf_counter() - t0
        cleaned, freed_gib = cleanup_finished_lanes(LIVE)
        if cleaned:
            print(
                f"[{now_iso()}] [SUPERVISOR] Cleaned {cleaned} finished lane-* temp dirs "
                f"(+{freed_gib:.2f} GiB, free={free_disk_gib():.2f} GiB)",
                flush=True,
            )
        print(
            f"[{now_iso()}] [SUPERVISOR] s15_main exited code={proc.returncode} in {dt/60:.1f}m | v{cur} -> v{new_v}",
            flush=True,
        )

        if proc.returncode != 0:
            if has_nonfinite_error():
                state["status"] = "stopped_nonfinite"
                state["events"].append(dict(time=now_iso(), event="nonfinite_stop", version=new_v))
                save_state(state)
                raise RuntimeError(f"Numerical instability detected at v{new_v}; stopping immediately.")
            if args.desktop and is_desktop_ram_yield():
                ram_gib, commit_gib = free_ram_commit_gib()
                state["status"] = "desktop_waiting_ram"
                state["events"].append(
                    dict(
                        time=now_iso(),
                        event="desktop_ram_yield",
                        version=new_v,
                        ram_gib=round(ram_gib, 2),
                        commit_gib=round(commit_gib, 2),
                    )
                )
                save_state(state)
                print(
                    f"[{now_iso()}] [SUPERVISOR] Desktop yielded cleanly for foreground RAM "
                    f"(v{new_v}, ram={ram_gib:.2f} GiB, commit={commit_gib:.2f} GiB); waiting...",
                    flush=True,
                )
                waiting_ram_logged = True
                sleep_with_stop_check(30)
                continue
            if new_v == cur:
                same_ckpt_failures = (same_ckpt_failures + 1) if last_failed_v == cur else 1
                last_failed_v = cur
                state["events"].append(
                    dict(time=now_iso(), event="transient_failure", version=cur, attempt=same_ckpt_failures, code=proc.returncode)
                )
                save_state(state)
                if same_ckpt_failures >= MAX_SAME_CKPT_RETRIES:
                    state["status"] = "stopped_persistent_failure"
                    save_state(state)
                    raise RuntimeError(f"Checkpoint v{cur} failed {same_ckpt_failures} times without progress.")
                print(
                    f"[{now_iso()}] [SUPERVISOR] Transient failure at v{cur} ({same_ckpt_failures}/{MAX_SAME_CKPT_RETRIES}); retrying in 60s...",
                    flush=True,
                )
                sleep(60)
                continue
            same_ckpt_failures = 0
            last_failed_v = None
        else:
            same_ckpt_failures = 0
            last_failed_v = None
            if new_v == cur and not (LIVE / "STOP").exists():
                state["status"] = "stopped_no_progress"
                save_state(state)
                raise RuntimeError(f"s15_main exited 0 without advancing from v{cur}")

        if not scratch and new_v == target and not (LIVE / "STOP").exists():
            pin_version(target)
            run_eval(target, state)


if __name__ == "__main__":
    main()
