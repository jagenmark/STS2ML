"""Schema 16 metrics, episode, segment, and RAM journal compatible with STS2 Notes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter, time

from .config import (
    COMBAT_LAMBDA,
    EFFECTIVE_ROWS,
    EPOCHS,
    EXPECTED_EXECUTION,
    MACRO_LAMBDA,
    ORIGIN_S15_VERSION,
    PRACTICE_LANES,
    SHUFFLE_CHUNK,
    ensure_import_paths,
)


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    blob = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        for row in rows
    ).encode("utf-8")
    with path.open("ab") as handle:
        handle.write(blob)
        handle.flush()
        os.fsync(handle.fileno())


class Journal:
    """Append-only segment journal matching the exact JSONL layout read by sts2notes."""

    def __init__(self, root: Path, start_version: int, run_id: str):
        self.folder = root
        self.train = root / "train"
        self.sid = f"s{time_ns()}"
        self.run_id = run_id
        self.version = start_version
        self.metrics = self.train / f"metrics-{start_version}-{self.sid}.jsonl"
        self.episodes = self.train / f"episodes-{start_version}-{self.sid}.jsonl"
        self.header = dict(
            segment=self.sid,
            generation=start_version,
            start_generation=start_version,
            metrics=self.metrics.name,
            episodes=self.episodes.name,
            run_id=run_id,
            schema=16,
            execution=EXPECTED_EXECUTION,
        )
        for out in (self.metrics, self.episodes):
            out.touch(exist_ok=False)
        _append_jsonl(self.folder / "segments.jsonl", [dict(self.header, event="start", timestamp=time())])
        self.closed = False

    def record(self, row: dict, episodes: list[dict], free: tuple[float, float, float]) -> None:
        ensure_import_paths()
        from schema15.live import GIB, episode, manifest_hash

        if self.closed:
            raise RuntimeError("Journal already closed")
        v = self.version
        if row["version"] != v + 1 or len(episodes) != row["terminal"]:
            raise ValueError("Noncontiguous generation or missing episode receipts")

        records = [episode(v, r) for r in sorted(episodes, key=lambda r: (r["offset"], r["lane"]))]
        metric = dict(
            row,
            schema=16,
            execution=EXPECTED_EXECUTION,
            run_id=self.run_id,
            origin_s15_version=ORIGIN_S15_VERSION,
            version=v,
            budget_update=v + 1,
            policy_lag=row["lag"],
            behavior_version=v - row["lag"],
            unique=row["rows"],
            decisions=row["rows"],
            rate=row["lr"],
            learning_rate=row["lr"],
            optimizer_steps=row["steps"],
            micro_rows=row["micro"],
            effective_rows=EFFECTIVE_ROWS,
            shuffle_chunk=SHUFFLE_CHUNK,
            epochs=EPOCHS,
            gamma=1,
            combat_lambda=COMBAT_LAMBDA,
            macro_lambda=MACRO_LAMBDA,
            practice_lanes=PRACTICE_LANES,
            practice_bank="silent-mix-v2",
            human_mix="human-mix-v3",
            solver_mix=os.getenv("STS2_S14_GAP", "gap-v10"),
            practice_rows=row["practice"],
            seed_replay_rows=row["seed_replay"],
            fresh_decision_fraction=row["fresh"] / row["rows"],
            encounter_decision_fraction=row["practice"] / row["rows"],
            seed_decision_fraction=row["seed_replay"] / row["rows"],
            manifest=manifest_hash(),
            mode="full",
            actor_backend="native",
            learner_bf16=True,
            timestamp=time(),
            update_seconds=row["learner_s"],
            free=dict(zip(("ram", "commit", "disk"), free, strict=True)),
        )
        for key in ("practice", "seed_replay"):
            selected = [r for r in records if r[key]]
            metric[f"{key}_episodes"] = len(selected)
            metric[f"{key}_wins"] = sum(r["win"] for r in selected)
        for domain, count in zip(("combat", "macro"), row["panel_choice_counts"], strict=True):
            metric[f"{domain}_choices"] = count
            for ref in ("start", "behavior"):
                metric[f"{domain}_{ref}_kl"] = row["panel"][-1][ref][domain]

        _append_jsonl(
            self.folder / "ram.jsonl",
            [
                dict(
                    segment=self.sid,
                    seconds=perf_counter(),
                    available=int(free[0] * GIB),
                    commit_free=int(free[1] * GIB),
                    private=row["private"],
                )
            ],
        )
        _append_jsonl(self.episodes, records)
        _append_jsonl(self.metrics, [metric])
        self.version += 1

    def close(self, reason: str) -> None:
        if self.closed:
            return
        _append_jsonl(
            self.folder / "segments.jsonl",
            [dict(self.header, event="end", reason=reason, end_generation=self.version, timestamp=time())],
        )
        self.closed = True


def time_ns() -> int:
    return int(time() * 1_000_000_000)
