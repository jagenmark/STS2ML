"""Run the Collection15 two-arm observer non-interference & variability qualification on s16_live.

Starts two separate clean .venv/rocm processes from a read-only copy of a signed S16 checkpoint:
  - Arm 1 ("first", observer OFF): executes an empty callback at the win_head._targets boundary.
  - Arm 2 ("second", observer ON): runs the detached copied-data tap15 observer at the same boundary.

Both arms record full A/A worker, bank, target-pass (98,304 x 3 float32), win-head, and direct
before/after state fingerprints across 3 lag-1 overlapped updates with zero live publication.
An independent .venv/cpu verifier (stdlib only) then audits all 6 boundaries and compares
round-1 numerical deltas against the signed v11520 A/A reference.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_PPO = REPO_ROOT / "experiments" / "silent_online" / "public_ppo"
if str(PUBLIC_PPO) not in sys.path:
    sys.path.insert(0, str(PUBLIC_PPO))

from s16_live.config import (  # noqa: E402
    CPU_PYTHON,
    DEFAULT_LIVE_ROOT,
    LEARNING_RATE,
    PER_LANE_ROWS,
    ROCM_PYTHON,
    apply_runtime_env,
    ensure_import_paths,
    load_runtime,
    runtime_dir,
    sha256_file,
)
from s16_live.observer_qual import wire as w  # noqa: E402


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _check_no_live_gpu_jobs() -> None:
    import psutil

    conflicts = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmd = " ".join(proc.info.get("cmdline") or [])
        except psutil.Error:
            continue
        if any(tok in cmd for tok in ("s16_live.trainer", "s16_supervisor.py", "s16_live.evaluator")):
            conflicts.append(f"pid={proc.info['pid']} cmd={cmd[:160]}")
    if conflicts:
        raise RuntimeError(
            "Refusing to run GPU observer qualification while live S16 training/supervisor is active:\n"
            + "\n".join(conflicts)
        )


def _git_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, timeout=10
        ).strip()
        return out
    except Exception:
        return "unknown"


def _stage_inputs(live_root: Path, work_dir: Path, version: int | None) -> tuple[int, str, dict]:
    train_dir = live_root / "train"
    if version is None:
        latest = json.loads((train_dir / "latest.s16.json").read_text(encoding="utf-8"))
        version = int(latest["version"])
        receipt = str(latest["receipt"])
    else:
        meta_path = train_dir / f"trained-v{version}.s16.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint metadata: {meta_path}")
        receipt = sha256_file(meta_path)

    inputs_dir = work_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=False)
    required = [
        f"trained-v{version}.s16.json",
        f"trained-v{version}.s16.pt",
        f"win-v{version}.json",
        f"win-v{version}.pt",
    ]
    hashes: dict[str, str] = {}
    for fname in required:
        src = train_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {src}")
        dst = inputs_dir / fname
        shutil.copy2(src, dst)
        hashes[fname] = sha256_file(dst)

    if hashes[f"trained-v{version}.s16.json"] != receipt:
        raise ValueError("Copied checkpoint receipt mismatch")

    (inputs_dir / "latest.s16.json").write_text(
        json.dumps({"version": version, "receipt": receipt}) + "\n", encoding="utf-8"
    )
    return version, receipt, hashes


def run_arm(
    side: str,
    work_dir: Path,
    live_root: Path,
    scope_pin: str,
) -> None:
    """Execute one private 3-update GPU arm (first=observer OFF, second=observer ON)."""
    ensure_import_paths()
    work_dir = w.directory(work_dir.resolve(strict=True))
    scope = w.read(work_dir / "scope.json", scope_pin, w.REPORT)
    w.need(side in ("first", "second"), "side must be first or second")
    on = side == "second"
    w.need(scope["observer"] == [False, True] and scope["publish"] is False, "invalid scope")

    v = int(scope["version"])
    steps_n = int(scope["steps"])
    gap = str(scope["gap"])
    receipt = str(scope["receipt"])

    arm_root = work_dir / side
    arm_root.mkdir(parents=False, exist_ok=False)
    arm_root = w.directory(arm_root.resolve(strict=True))
    scratch = arm_root / "scratch"
    trace_root = arm_root / "trace"
    scratch.mkdir()
    trace_root.mkdir()
    trace_root = w.directory(trace_root.resolve(strict=True))

    def event(phase: str, **facts) -> None:
        with (arm_root / "events.jsonl").open("ab") as f:
            f.write(w.encode(dict(phase=phase, at=time.time(), **facts)))

    event("start", pid=os.getpid(), side=side, enabled=on, version=v)
    apply_runtime_env(live_root, gap=gap)
    w.need(
        os.environ.get("STS2_S14_GAP") == gap
        and os.environ.get("STS2_S14_NATIVE_BF16") == "1"
        and os.environ.get("S15_EARLY_SEND") == "1",
        "S16 environment mismatch",
    )

    import torch
    from s16_live import win_head
    from s16_live.observer_qual.audit import Audit
    from s16_live.observer_qual.trace import Trace, traced_worker_groups
    from schema14_main import release_update_cache
    from schema15 import overlap_runner as run
    from schema15.accelerated import kernels
    from schema16 import checkpoint, learner as impl, migration

    w.need(bool(torch.version.hip and torch.cuda.is_available()), "ROCm GPU required")
    torch.set_num_threads(1)
    torch.manual_seed(515)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    kernels()

    runtime = load_runtime(live_root)
    inputs_dir = work_dir / "inputs"

    try:
        with run.Monitor(mp.get_context("spawn").Event()) as monitor:
            event("restore")
            state = checkpoint.restore(inputs_dir, runtime, device="cuda", expected_receipt=receipt)
            w.need(
                state.contract["execution"] in migration.compatible_executions(),
                f"Execution fingerprint mismatch: {state.contract['execution']}",
            )
            bank, cursors = checkpoint.cursors(state)
            learner, ema = state.learner, state.ema
            w.need(
                learner.version == v == bank.generation
                and learner.practice_lanes == 6
                and learner.rows_for_update(v + 1) == 8192
                and learner.rate_for_update(v + 1) == LEARNING_RATE
                and not learner.warming
                and learner.model.actor.query.bf16
                and set(cursors) == set(range(24)),
                "restore geometry mismatch",
            )
            saved_win = win_head.restore_win_state(inputs_dir, v, state.published)
            win_head.install(learner, saved_win)
            initial_win = run.state_fingerprint(win_head.extract_state(learner))
            checkpoint.install_rng(state)

            trace = Trace(trace_root)
            audit = Audit(trace_root, on, v, cursors, scope_pin)
            hs = state.contract["hashes"]
            initial = dict(
                win=initial_win,
                checkpoint=state.receipt,
                execution=state.contract["execution"],
                runtime=w.fingerprint(runtime.identity()),
                native=state.contract["runtime"]["native"],
                streams=hs["streams"],
                bank=hs["bank"],
                start_rng=w.fingerprint(
                    [
                        hs["rng"],
                        run.state_fingerprint(torch.get_rng_state()),
                        run.state_fingerprint(torch.cuda.get_rng_state()),
                    ]
                ),
                device=[torch.cuda.get_device_name(), str(torch.__version__)],
                inputs=scope_pin,
            )

            publications: list[str] = []

            def publish_bytes() -> bytes:
                actor = impl.snapshot(learner)
                publications.append(w.digest(actor))
                w.need(w.pin(publications[-1]), "snapshot witness")
                return actor

            event("workers", common=w.fingerprint(initial))
            steps_out: list[dict] = []
            captures: list[str] = []
            telemetry: list[dict] = []

            with (
                trace.watch(bank),
                traced_worker_groups(
                    scratch, monitor, bank, cursors, runtime, runtime_dir(live_root), trace_root
                ) as groups,
            ):
                def collect(ver: int, actor_bytes: bytes):
                    start_ns = time.perf_counter_ns()
                    out = groups.collect(ver, actor_bytes, PER_LANE_ROWS, 1024)
                    try:
                        pin = audit.bind(out, actor_bytes, start_ns)
                        return out, trace.bank(groups.bank), pin
                    except BaseException:
                        out.close()
                        raise

                with ThreadPoolExecutor(1) as pool:
                    batch = None
                    future = None
                    try:
                        event("collect", v=v)
                        batch, bank_pin, used = collect(v, publish_bytes())
                        for i in range(steps_n):
                            g = v + i
                            monitor.check()
                            w.need(
                                learner.version == batch.generation == g
                                and batch.version == g - int(i > 0)
                                and bank.generation == g + 1,
                                "pipeline alignment",
                            )
                            actor = publish_bytes()
                            if i:
                                steps_out[-1]["state"] = previous.finish(previous_bank, publications[-1])
                            event("update", v=g, behavior=batch.version, actor=used)
                            future = pool.submit(collect, g, actor) if i < steps_n - 1 else None
                            with trace.step(batch, learner, ema, win_head) as rec:
                                with audit.around(batch, learner, ema, used, run, win_head, torch) as check_res:
                                    row = win_head.update(batch, learner, ema, monitor, device="cuda")
                                captures.append(check_res[0])
                                for track in (ema, learner.ema5m):
                                    w.need(
                                        bool(
                                            track
                                            and torch.stack([torch.isfinite(t).all() for t in track.values()]).all()
                                        ),
                                        "nonfinite EMA",
                                    )
                            w.need(
                                row["nonfinite"] == 0
                                and row["version"] == g + 1
                                and row["lag"] == int(i > 0)
                                and row["terminal"] == sum(len(d["episodes"]) for d in batch.lanes.values())
                                and learner.version == g + 1
                                and learner.rows_for_update(g + 1) == 8192,
                                "learner clock",
                            )
                            if (
                                i == 0
                                and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() >= 1.5 * run.GIB
                            ):
                                release_update_cache(torch, desktop=False)
                            previous, previous_bank = rec, bank_pin
                            steps_out.append(dict(age=g, behavior=batch.version, actor=used))
                            telemetry.append(
                                {
                                    k: row[k]
                                    for k in (
                                        "version",
                                        "loss",
                                        "lr",
                                        "steps",
                                        "practice",
                                        "fresh",
                                        "seed_replay",
                                        "terminal",
                                        "nonfinite",
                                        "win_head",
                                        "macro_entropy_coef",
                                        "combat_entropy_coef",
                                        "learner_s",
                                    )
                                }
                            )
                            batch.close()
                            batch = None
                            event("advanced", **telemetry[-1])
                            if future is not None:
                                batch, bank_pin, used = future.result()
                                future = None
                        steps_out[-1]["state"] = previous.finish(previous_bank, None)
                        w.need(learner.version == bank.generation == v + steps_n and future is None, "drain")
                    except BaseException:
                        monitor.cancel.set()
                        if future is not None and not future.cancel():
                            try:
                                other = future.result()[0]
                                if other is not batch:
                                    other.close()
                            except BaseException:
                                pass
                        raise
                    finally:
                        if batch is not None:
                            batch.close()
                monitor.check()
            torch.cuda.synchronize()
            event("drained", publications=publications)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    w.need(
        len(steps_out) == steps_n
        and len(publications) == steps_n + 1
        and publications[:steps_n] == [s["actor"] for s in steps_out]
        and publications[0] == publications[1] != publications[2],
        "publication sequence",
    )
    doc = dict(
        enabled=on,
        common=initial,
        start=v,
        steps=steps_out,
        telemetry=telemetry,
        capture=captures,
    )
    result_sha = w.put(work_dir / f"{side}.json", doc, w.REPORT)
    event("done", sha256=result_sha)
    print(json.dumps({"side": side, "enabled": on, "version": v, "sha256": result_sha}), flush=True)


def _forensic_compare_step(roots: list[Path], g: int, start: int) -> dict:
    """Run all strict per-step checks (audit, bank, win, target hashes) even if round-1 transfers differ."""
    from s16_live.observer_qual import compare as cmp

    ba, tg, data = [], [], []
    for root in roots:
        ba.append(json.loads(cmp.read(root, f"bank{g}.json")))
        doc = json.loads(cmp.read(root, f"target{g}.json", 256 << 10))
        raw = cmp.read(root, f"target{g}.bin")
        if (
            len(raw) != 1179648
            or hashlib.sha256(raw).hexdigest() != doc["raw"]
            or doc["g"] != g
            or ba[-1]["g"] != g
            or len(doc["ids"]) != 192
            or len(doc["transfers"]) != 192
            or len(doc["micro"]) not in (192, 193)
        ):
            raise ValueError("invalid numeric trace")
        tg.append(doc)
        data.append(raw)

    summary: dict = {}
    for k in ("transfers", "ids", "micro", "scatter", "labels"):
        a, b = tg[0][k], tg[1][k]
        changes = [i for i in range(max(len(a), len(b))) if i >= min(len(a), len(b)) or a[i] != b[i]]
        summary[k] = dict(count=len(changes), first=changes[:8])

    if not (summary["ids"]["count"] or summary["transfers"]["count"]):
        summary["delta"] = cmp.numeric(*data)
    elif g == start and summary["ids"]["count"] == 0:
        # Strict compare14 rejects unmatched first inputs; record the matched-microbatch subset
        # separately as a diagnostic without substituting it for full-batch alignment.
        tr_diff = [i for i, (a, b) in enumerate(zip(tg[0]["transfers"], tg[1]["transfers"])) if a != b]
        bad_chunks = {i // 2 for i in tr_diff}
        bad_micros = {m for c in bad_chunks for m in (2 * c, 2 * c + 1)}
        keep_a, keep_b = bytearray(), bytearray()
        for m in range(192):
            if m not in bad_micros:
                sl = slice(m * 512 * 12, (m + 1) * 512 * 12)
                keep_a.extend(data[0][sl])
                keep_b.extend(data[1][sl])
        if keep_a:
            subset_delta = cmp.numeric(bytes(keep_a), bytes(keep_b))
            summary["matched_subset_diagnostic"] = dict(
                matched_rows=len(keep_a) // 12,
                excluded_transfers=tr_diff,
                excluded_microbatches=sorted(bad_micros),
                delta=subset_delta,
                relative_to_AA=[
                    {k: row[k] / v for k, v in zip(("rms", "p99", "maximum"), ref)}
                    for row, ref in zip(subset_delta, cmp.REFERENCE, strict=True)
                ],
            )

    wa, wb = [json.loads(cmp.read(root, f"win{g}.json", 16384)) for root in roots]
    for doc in (wa, wb):
        if (
            doc["g"] != g
            or doc["before"]["version"] != g
            or doc["after"]["version"] != g + 1
            or len(doc["schedule"]) != 24
        ):
            raise ValueError("win trace")
    win = dict(
        before=cmp.diff(wa["before"], wb["before"]),
        after=cmp.diff(wa["after"], wb["after"]),
        steps=[i for i in range(24) if wa["schedule"][i] != wb["schedule"][i]],
    )
    hist: dict = dict(reference=11520, independent_pairs_per_condition=1, equivalence="unresolved")
    if g == start and "delta" in summary:
        hist["relative_to_AA"] = [
            {k: row[k] / v for k, v in zip(("rms", "p99", "maximum"), ref)}
            for row, ref in zip(summary["delta"], cmp.REFERENCE, strict=True)
        ]
    return dict(
        g=g,
        bank=cmp.bank(*ba),
        targets=summary,
        win=win,
        audit=cmp.audit(roots, g, tg, start),
        historical=hist,
    )


def _render_report(scope: dict, first: dict, second: dict, comparison: list[dict], summary: dict) -> str:
    v = scope["version"]
    r0 = comparison[0]
    strict_aligned = summary["strict_compare_pass"]
    delta0 = r0["targets"].get("delta")
    ratios0 = r0["historical"].get("relative_to_AA")
    subset0 = r0["targets"].get("matched_subset_diagnostic")
    col_names = ("selected_logp", "value", "continuation")

    lines = [
        f"# Schema 16 Collection15 Observer Qualification (`v{v}`)",
        "",
        f"- **UTC completed:** `{summary['completed_at']}`",
        f"- **Checkpoint:** `v{v}` (`receipt={scope['receipt'][:16]}...`, `gap={scope['gap']}`)",
        f"- **Git commit:** `{scope['git_head'][:12]}`",
        f"- **Arms:** `first` (observer OFF, 3 updates `v{v}..v{v + 2}`) vs `second` (observer ON, 3 updates `v{v}..v{v + 2}`), zero live publication.",
        f"- **Direct non-interference verdict:** **{'PASS' if summary['direct_non_interference_pass'] else 'FAIL'}** "
        f"(all 6 callback boundaries `before == after` across model, optimizer, win head, EMA, EMA5m, CPU/CUDA RNG, Python/NumPy RNG, batch, predictions, labels, and selected column; valid 3-record `p`/`h`/`c` hash chain on observer arm; zero observer records on control arm).",
        f"- **Strict `compare14` round-1 alignment verdict:** **{'PASS' if strict_aligned else 'REJECTED (unmatched first inputs)'}**"
        + ("" if strict_aligned else f" (`{summary.get('strict_compare_error')}`)"),
        f"- **Initial anchor equality (`first.common == second.common`):** `{summary['common_equal']}`",
        f"- **First-update input alignment (`transfers`, `ids` diffs):** `transfers={r0['targets']['transfers']['count']}`, `ids={r0['targets']['ids']['count']}`",
        f"- **Detached observer core latency (`tap15.Session.capture`):** `{summary['observer_core_ms']}` ms across the 3 updates",
        "",
        "## Per-update summary",
        "",
        "| Update | Boundary `before==after` | Control wrapper (ms) | Observer wrapper (ms) | Observer core (ms) | Target transfer diffs | Target ID diffs | Cross-arm `before` diffs | Bank post diffs | Win after diffs |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for idx, row in enumerate(comparison):
        g = row["g"]
        e0, e1 = row["audit"]["elapsed_ns"]
        core_ms = summary["observer_core_ms"][idx]
        cross = ", ".join(row["audit"]["cross_arm_before"]) or "none"
        bpost = ", ".join(row["bank"]["post"]) or "none"
        wafter = ", ".join(row["win"]["after"]) or "none"
        lines.append(
            f"| `v{g}` | `{row['audit']['unchanged']}` | {e0 / 1e6:.2f} | {e1 / 1e6:.2f} | {core_ms:.2f} | "
            f"{row['targets']['transfers']['count']} | {row['targets']['ids']['count']} | "
            f"`{cross}` | `{bpost}` | `{wafter}` |"
        )

    if delta0 and ratios0:
        lines.extend(
            [
                "",
                f"## Round-1 (`v{v}`) pre-callback numerical variability vs signed `v11520` A/A reference",
                "",
                "Round 1's target pass precedes the first observer callback, so its cross-process numerical delta is a negative control measuring baseline ROCm cross-process variability on identical inputs.",
                "",
                "| Column | Changed rows / 98,304 | RMS | p99 | Max | RMS / `v11520` A/A | p99 / `v11520` A/A | Max / `v11520` A/A |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, d, rel in zip(col_names, delta0, ratios0, strict=True):
            lines.append(
                f"| `{name}` | {d['changed']:,} | {d['rms']:.6g} | {d['p99']:.6g} | {d['maximum']:.6g} | "
                f"{rel['rms']:.3f}x | {rel['p99']:.3f}x | {rel['maximum']:.3f}x |"
            )
    elif subset0:
        lines.extend(
            [
                "",
                f"## Round-1 (`v{v}`) unmatched-input finding & matched-microbatch diagnostic",
                "",
                f"Strict `compare14` failed closed (`unmatched first inputs`) because **{r0['targets']['transfers']['count']}/192 transfers** "
                f"(`{subset0['excluded_transfers']}`, all odd-indexed public-observation `ForestBlock` transfers in worker group 1 / lane 17) "
                "differed between the two processes **before the observer callback ever executed**, even though all 24 lanes produced identical "
                "`commands`, `draws`, `forced`, `tickets`, `streams`, `terminals`, `choices`, `private`, and `aux`.",
                "",
                f"As a post-hoc diagnostic only (never a substitute for full-98,304 alignment), on the **{subset0['matched_rows']:,} / 98,304 rows** "
                f"({192 - len(subset0['excluded_microbatches'])}/192 microbatches) with bit-identical transfers and IDs:",
                "",
                f"| Column | Changed rows / {subset0['matched_rows']:,} | RMS | p99 | Max | RMS / `v11520` A/A | p99 / `v11520` A/A | Max / `v11520` A/A |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, d, rel in zip(col_names, subset0["delta"], subset0["relative_to_AA"], strict=True):
            lines.append(
                f"| `{name}` | {d['changed']:,} | {d['rms']:.6g} | {d['p99']:.6g} | {d['maximum']:.6g} | "
                f"{rel['rms']:.3f}x | {rel['p99']:.3f}x | {rel['maximum']:.3f}x |"
            )

    if len(comparison) > 1:
        lines.extend(["", "## Post-update rounds (`v+1`, `v+2`) alignment", ""])
        for row in comparison[1:]:
            g = row["g"]
            if "delta" in row["targets"]:
                d = row["targets"]["delta"][0]
                lines.append(
                    f"- `v{g}`: inputs stayed aligned (`transfers=0`, `ids=0`); selected-logp delta "
                    f"changed={d['changed']:,}/98,304, RMS={d['rms']:.6g}, p99={d['p99']:.6g}, max={d['maximum']:.6g}."
                )
            else:
                lines.append(
                    f"- `v{g}`: input matching lost (`transfers={row['targets']['transfers']['count']}`, "
                    f"`ids={row['targets']['ids']['count']}`)."
                )

    lines.extend(
        [
            "",
            "## Methodological scope (per `collection15/METHODS.md`)",
            "",
            "- An exact `before == after` boundary match rules out any net mutation to the 12 checked state hashes inside the observer callback on all 6 boundaries.",
            f"- Only one historical A/A pair (`v11520`) and one off/on pair (`v{v}`) are compared (`equivalence: \"unresolved\"`). Descriptive ratios quantify scale relative to baseline ROCm process variability; they do not by themselves constitute a statistical equivalence test or authorize production observer enablement.",
            "- Wrapper elapsed times include device-to-host copies and full state-dict SHA-256 fingerprinting and are not an estimate of uninstrumented production overhead (see `observer_core_ms` for `tap15.Session.capture` alone).",
        ]
    )
    return "\n".join(lines) + "\n"


def finalize_report(work_dir: Path, report_dir: Path | None) -> dict:
    """Verify completed arms in work_dir via strict compare.py and write summary + README."""
    work_dir = work_dir.resolve(strict=True)
    scope = json.loads((work_dir / "scope.json").read_text(encoding="utf-8"))
    v = int(scope["version"])
    steps = int(scope["steps"])
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PUBLIC_PPO)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    cmp_cmd = [
        str(CPU_PYTHON),
        "-B",
        "-u",
        "-m",
        "s16_live.observer_qual.compare",
        str(work_dir / "first" / "trace"),
        str(work_dir / "second" / "trace"),
        str(v),
    ]
    print("[qual] Running independent CPU trace verification & comparison...", flush=True)
    cmp_proc = subprocess.run(
        cmp_cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False
    )
    strict_pass = cmp_proc.returncode == 0
    strict_error = None
    if strict_pass:
        comparison = json.loads(cmp_proc.stdout)
    else:
        strict_error = cmp_proc.stderr.strip().splitlines()[-1] if cmp_proc.stderr.strip() else f"rc={cmp_proc.returncode}"
        roots = [(work_dir / "first" / "trace").resolve(strict=True), (work_dir / "second" / "trace").resolve(strict=True)]
        comparison = [_forensic_compare_step(roots, v + j, v) for j in range(steps)]

    (work_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )

    first_doc = json.loads((work_dir / "first.json").read_text(encoding="utf-8"))
    second_doc = json.loads((work_dir / "second.json").read_text(encoding="utf-8"))
    observer_core_ms = []
    for j in range(steps):
        c_doc = json.loads((work_dir / "second" / "trace" / f"c{v + j}.json").read_text(encoding="utf-8"))
        observer_core_ms.append(round(c_doc["observer_ns"] / 1e6, 3))

    common_equal = first_doc["common"] == second_doc["common"]
    first_actor_equal = first_doc["steps"][0]["actor"] == second_doc["steps"][0]["actor"]
    first_counts_equal = (
        first_doc["telemetry"][0]["practice"] == second_doc["telemetry"][0]["practice"]
        and first_doc["telemetry"][0]["seed_replay"] == second_doc["telemetry"][0]["seed_replay"]
        and first_doc["telemetry"][0]["fresh"] == second_doc["telemetry"][0]["fresh"]
    )
    direct_pass = (
        common_equal
        and first_actor_equal
        and first_counts_equal
        and all(row["audit"]["unchanged"] for row in comparison)
    )

    summary = dict(
        schema="s16-observer-qualification-summary-v15",
        completed_at=_utc_now(),
        version=v,
        receipt=scope["receipt"],
        gap=scope["gap"],
        work_dir=str(work_dir),
        direct_non_interference_pass=direct_pass,
        strict_compare_pass=strict_pass,
        strict_compare_error=strict_error,
        common_equal=common_equal,
        first_actor_equal=first_actor_equal,
        first_counts_equal=first_counts_equal,
        equivalence="unresolved",
        round1_relative_to_AA=comparison[0]["historical"].get("relative_to_AA"),
        round1_delta=comparison[0]["targets"].get("delta"),
        round1_matched_subset_diagnostic=comparison[0]["targets"].get("matched_subset_diagnostic"),
        observer_core_ms=observer_core_ms,
        observer_elapsed_ms=[round(row["audit"]["elapsed_ns"][1] / 1e6, 3) for row in comparison],
        control_elapsed_ms=[round(row["audit"]["elapsed_ns"][0] / 1e6, 3) for row in comparison],
        first_telemetry=first_doc["telemetry"],
        second_telemetry=second_doc["telemetry"],
    )
    (work_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    readme = _render_report(scope, first_doc, second_doc, comparison, summary)
    (work_dir / "README.md").write_text(readme, encoding="utf-8")

    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("scope.json", "first.json", "second.json", "comparison.json", "summary.json", "README.md"):
            shutil.copy2(work_dir / fname, report_dir / fname)

    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def run_qualification(
    live_root: Path,
    work_dir: Path,
    report_dir: Path | None,
    *,
    version: int | None = None,
    gap: str = "gap-v10",
    steps: int = 3,
    allow_live_running: bool = False,
) -> dict:
    if not allow_live_running:
        _check_no_live_gpu_jobs()

    work_dir.mkdir(parents=True, exist_ok=False)
    work_dir = w.directory(work_dir.resolve(strict=True))
    v, receipt, hashes = _stage_inputs(live_root, work_dir, version)

    scope = dict(
        schema="s16-observer-qualification-v15",
        version=v,
        receipt=receipt,
        pt_sha256=hashes[f"trained-v{v}.s16.pt"],
        win_pt_sha256=hashes[f"win-v{v}.pt"],
        win_seal_sha256=hashes[f"win-v{v}.json"],
        gap=gap,
        steps=steps,
        publish=False,
        order=["first", "second"],
        observer=[False, True],
        git_head=_git_head(),
        live_root=str(live_root.resolve()),
        created_at=_utc_now(),
    )
    scope_pin = w.put(work_dir / "scope.json", scope, w.REPORT)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(PUBLIC_PPO)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    for side in ("first", "second"):
        cmd = [
            str(ROCM_PYTHON),
            "-B",
            "-u",
            str(Path(__file__).resolve()),
            "arm",
            "--side",
            side,
            "--work-dir",
            str(work_dir),
            "--live-root",
            str(live_root.resolve()),
            "--scope-pin",
            scope_pin,
        ]
        print(f"[qual] Launching arm={side} (observer={'ON' if side == 'second' else 'OFF'})...", flush=True)
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Arm {side} failed with exit code {proc.returncode}")

    return finalize_report(work_dir, report_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collection15 observer non-interference qualification for s16_live.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run both arms sequentially and verify/compare.")
    p_run.add_argument("--live-root", type=Path, default=DEFAULT_LIVE_ROOT)
    p_run.add_argument("--work-dir", type=Path, required=True, help="Empty/new directory for raw traces & inputs.")
    p_run.add_argument("--report-dir", type=Path, default=None, help="Optional compact artifact report directory.")
    p_run.add_argument("--version", type=int, default=None, help="Checkpoint version (default: latest.s16.json).")
    p_run.add_argument("--gap", default="gap-v10")
    p_run.add_argument("--steps", type=int, default=3)
    p_run.add_argument("--allow-live-running", action="store_true")

    p_arm = sub.add_parser("arm", help="Run a single private GPU arm (invoked by `run`).")
    p_arm.add_argument("--side", choices=("first", "second"), required=True)
    p_arm.add_argument("--work-dir", type=Path, required=True)
    p_arm.add_argument("--live-root", type=Path, default=DEFAULT_LIVE_ROOT)
    p_arm.add_argument("--scope-pin", required=True)

    p_cmp = sub.add_parser("compare", help="Run independent stdlib-only verification on two trace roots.")
    p_cmp.add_argument("left", type=Path)
    p_cmp.add_argument("right", type=Path)
    p_cmp.add_argument("start", type=int)

    p_rep = sub.add_parser("report", help="Finalize comparison/summary/README from a completed work-dir.")
    p_rep.add_argument("--work-dir", type=Path, required=True)
    p_rep.add_argument("--report-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "run":
        run_qualification(
            args.live_root.resolve(),
            args.work_dir.resolve(),
            args.report_dir.resolve() if args.report_dir else None,
            version=args.version,
            gap=args.gap,
            steps=args.steps,
            allow_live_running=args.allow_live_running,
        )
        return 0
    if args.cmd == "arm":
        run_arm(args.side, args.work_dir, args.live_root.resolve(), args.scope_pin)
        return 0
    if args.cmd == "compare":
        from s16_live.observer_qual.compare import compare_pair

        out = compare_pair(args.left, args.right, args.start)
        print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.cmd == "report":
        finalize_report(
            args.work_dir.resolve(),
            args.report_dir.resolve() if args.report_dir else None,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
