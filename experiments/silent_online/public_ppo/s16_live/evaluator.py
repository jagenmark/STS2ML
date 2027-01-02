"""Clean CPU milestone evaluation runner (192-seed Block 1 panel + Karta route export + notes index)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import time

from .config import (
    DEFAULT_LIVE_ROOT,
    ORIGIN_S15_RECEIPT,
    ORIGIN_S15_VERSION,
    apply_runtime_env,
    atomic_write_json,
    ensure_import_paths,
    free_disk_gib,
    free_ram_commit_gib,
    load_runtime,
    runtime_dir,
)

EVAL_KIT = Path(__file__).resolve().parent / "eval_kit"
STS2NOTES_DIR = Path(__file__).resolve().parents[5] / "sts2notes"


def _ensure_eval_paths() -> None:
    ensure_import_paths()
    for folder in (str(EVAL_KIT), str(STS2NOTES_DIR)):
        if folder not in sys.path:
            sys.path.insert(0, folder)


class EvalHeartbeat:
    """Updates runner_heartbeat.json during CPU milestone evaluation."""

    def __init__(self, root: Path, run_id: str, version: int, receipt: str):
        import psutil

        self.path = root / "runner_heartbeat.json"
        self.run_id = run_id
        self.version = version
        self.receipt = receipt
        self.pid = os.getpid()
        self.created = psutil.Process(self.pid).create_time()
        self.seq = 0
        self.counts = {"panel": 0, "karta_ema": 0, "karta_raw": 0}
        self.inventory_counts: dict[str, int] = {}

    def _emit(self, phase: str, status: str = "running", *, eval_sha256=None, karta=None, error=None):
        self.seq += 1
        ram, commit = free_ram_commit_gib()
        disk = free_disk_gib()
        payload = {
            "schema": "s16-runner-heartbeat-v2",
            "run_id": self.run_id,
            "pid": self.pid,
            "created": self.created,
            "at": time(),
            "utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "seq": self.seq,
            "phase": phase,
            "status": status,
            "reason": None,
            "error": error,
            "version": self.version,
            "receipt": self.receipt,
            "stop_version": self.version,
            "metric_lines": 0,
            "nonfinite_updates": 0,
            "last_update_s": None,
            "origin_s15_version": ORIGIN_S15_VERSION,
            "origin_s15_receipt": ORIGIN_S15_RECEIPT,
            "progress": {
                "version": self.version,
                "rows": 0,
                "blocks": 0,
                "games": sum(self.counts.values()),
                "inventory": dict(self.inventory_counts),
            },
            "evaluation": dict(self.counts),
            "eval_sha256": eval_sha256,
            "karta": karta or {},
            "free_gib": {"ram": ram, "commit": commit, "disk": disk},
        }
        atomic_write_json(self.path, payload)

    def __call__(self, **updates: int) -> None:
        self.counts.update(updates)
        self._emit("evaluation", "running")

    def inventory(self, key: str, count: int) -> None:
        self.inventory_counts[key] = count
        self._emit("evaluation", "running")


def update_notes_index(live_root: Path, version: int, receipt: str, eval_sha256: str, karta: dict) -> None:
    """Append the newly verified milestone into STS2ML-s16-live-main/notes-index.json atomically."""
    _ensure_eval_paths()
    import notes16

    index_path = live_root / "notes-index.json"
    specs = {}
    if index_path.is_file():
        existing = json.loads(index_path.read_text(encoding="utf-8"))
        specs = dict(existing.get("entries", {}))

    for arm, summary_sha in karta.items():
        ident = f"s16-v{version}-{arm}-block1"
        specs[ident] = {
            "root": str(live_root),
            "receipt": receipt,
            "report": eval_sha256,
            "summary": summary_sha,
        }
    frozen = json.loads(notes16.freeze(specs).decode("utf-8"))
    atomic_write_json(index_path, frozen)


def run_evaluation(
    live_root: Path = DEFAULT_LIVE_ROOT,
    *,
    version: int,
    run_id: str,
    workers: int = 6,
) -> dict:
    """Run standard 192-seed x 3-arm Block 1 milestone evaluation + Karta export on CPU."""
    _ensure_eval_paths()
    env = apply_runtime_env(live_root)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(EVAL_KIT), str(STS2NOTES_DIR), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[4] / "scripts")]
    )

    import torch

    if torch.version.hip or torch.cuda.is_available():
        raise RuntimeError("Milestone evaluation must run in CPU Python (.venv/cpu)")
    torch.set_num_threads(1)

    train_dir = live_root / "train"
    latest = json.loads((train_dir / "latest.s16.json").read_text(encoding="utf-8"))
    if int(latest["version"]) != version:
        raise RuntimeError(f"Expected latest.s16.json at v{version}, found v{latest['version']}")
    receipt = str(latest["receipt"])

    runtime = load_runtime(live_root)
    parity = (Path(env["S16_EVAL_PARITY"]), env["S16_EVAL_PARITY_DIGEST"])
    hb = EvalHeartbeat(live_root, run_id, version, receipt)
    hb._emit("evaluation", "running")

    stop_file = live_root / "STOP"

    def eval_guard() -> None:
        if stop_file.exists():
            raise InterruptedError("Evaluation stopped by STOP file")

    import evaluation

    try:
        result = evaluation.evaluate(
            live_root,
            version,
            runtime=runtime,
            expected_receipt=receipt,
            parity=parity,
            guard=eval_guard,
            progress=hb,
            workers=workers,
        )
        update_notes_index(live_root, version, receipt, result["eval_sha256"], result["karta"])
        hb._emit("terminal", "completed_target", eval_sha256=result["eval_sha256"], karta=result["karta"])
        return {
            "version": version,
            "receipt": receipt,
            "eval_sha256": result["eval_sha256"],
            "karta": result["karta"],
            "summary": result["report"]["summary"],
        }
    except BaseException as exc:
        status = "stopped_by_user" if isinstance(exc, InterruptedError) else "failed"
        hb._emit("terminal", status, error=None if status == "stopped_by_user" else repr(exc)[:1024])
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Schema 16 CPU milestone evaluation.")
    parser.add_argument("--root", type=Path, default=DEFAULT_LIVE_ROOT)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    out = run_evaluation(
        args.root.resolve(),
        version=args.version,
        run_id=args.run_id,
        workers=args.workers,
    )
    print(json.dumps(out, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
