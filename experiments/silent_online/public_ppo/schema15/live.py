"""Append-only dashboard journal. Versions index the input learner generation."""

import json
import os
from time import perf_counter, time, time_ns

from .kickstart import SHA256
from .manifest import manifest_hash
from .overlap_runner import GIB, write_json


def append(path, rows):
    data = "".join(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows)
    with path.open("a", encoding="utf8") as stream:
        stream.write(data)


def episode(version, record):
    practice = bool(record.get("practice"))
    seed = bool(record.get("seed_replay"))
    if practice and seed:
        raise ValueError("Mixed practice and replay")
    replay = practice or seed
    status = record.get("status", "step_limit" if record.get("step_limit") else "terminal")
    if not replay and status != "host_error" and not (record.get("act") and "floor" in record):
        raise ValueError("Missing fresh terminal progress")
    won = bool(record.get("win")) and not record.get("step_limit")
    return dict(
        record,
        version=version,
        status="replayed" if replay else status,
        outcome_status=status,
        practice=practice,
        seed_replay=seed,
        replayed=replay,
        replay_kind="seed" if seed else "practice" if practice else None,
        act=record.get("act"),
        floor=record.get("floor"),
        act1_name=record.get("act1_name"),
        win=won,
        host_error=status == "host_error",
        act2_clear=None if replay else bool(record.get("a2") or (record.get("act") or 0) >= 3),
        act3_boss=None
        if replay
        else bool(
            won
            or record.get("act3_boss1_clear")
            or (record.get("act") == 3 and (record.get("act_floor") or 0) >= 15)
        ),
        act3_boss1_clear=None if replay else bool(won or record.get("act3_boss1_clear")),
    )


def scratch_protocol(effective_rows, practice_lanes):
    from .packed_learner import ScratchLearner

    if effective_rows not in (4096, 8192) or practice_lanes not in (0, 6):
        raise ValueError("Invalid scratch protocol")
    return dict(
        schema=15,
        width=256,
        heads=4,
        layers=4,
        ffn=768,
        optimizer="normuon",
        normuon_lr=ScratchLearner.LR,
        ppo_reference="start",
        temperature=1.0,
        init_seed=515,
        lr=ScratchLearner.LR,
        effective_rows=effective_rows,
        practice_lanes=practice_lanes,
        warmups=0,
        manifest=manifest_hash(),
    )


class Segment:
    def __init__(
        self,
        folder,
        start,
        optimizer,
        normuon_lr,
        *,
        temperature=1.0,
        shuffle_chunk=512,
        effective_rows=8192,
        practice_lanes=6,
    ):
        self.folder = folder
        self.train = folder / "train"
        self.train.mkdir(exist_ok=True)
        self.version = start
        self.sid = f"s{time_ns()}"
        self.metrics = self.train / f"metrics-{start}-{self.sid}.jsonl"
        self.episodes = self.train / f"episodes-{start}-{self.sid}.jsonl"
        self.header = dict(
            segment=self.sid,
            generation=start,
            start_generation=start,
            metrics=self.metrics.name,
            episodes=self.episodes.name,
        )
        self.practice_lanes = practice_lanes
        self.effective_rows = effective_rows
        self.shuffle_chunk = shuffle_chunk
        if shuffle_chunk == 8:
            protocol = scratch_protocol(effective_rows, practice_lanes)
            if optimizer != "normuon" or normuon_lr != protocol["lr"] or temperature != 1.0:
                raise ValueError("Invalid scratch protocol")
        else:
            protocol = dict(
                schema=15,
                width=256,
                heads=4,
                layers=4,
                ffn=768,
                optimizer=optimizer,
                normuon_lr=normuon_lr if optimizer == "normuon" else None,
                ppo_reference="start",
                temperature=float(temperature),
                student_sha256=SHA256,
                warmups=2,
                manifest=manifest_hash(),
            )
        path = self.train / "protocol.json"
        if path.exists() and json.loads(path.read_bytes()) != protocol:
            # Keep the original SCRATCH-01 protocol byte-for-byte on the one-way switch.
            if not (
                start
                and shuffle_chunk == 8
                and practice_lanes == 6
                and json.loads(path.read_bytes()) == scratch_protocol(effective_rows, 0)
            ):
                raise ValueError("Live training protocol changed")
            path = self.train / "protocol-practice.json"
        if path.exists() and json.loads(path.read_bytes()) != protocol:
            raise ValueError("Live training protocol changed")
        if not path.exists():
            write_json(path, protocol)
        if shuffle_chunk == 8:
            self.header.update(protocol=path.name, shuffle_chunk=8, practice_lanes=practice_lanes)
        self.metrics.touch(exist_ok=False)
        self.episodes.touch(exist_ok=False)
        (folder / "supervisor.pid").write_text(str(os.getpid()), encoding="ascii")
        append(folder / "segments.jsonl", [dict(self.header, event="start", timestamp=time())])

    def record(self, row, episodes, free):
        v = self.version
        if row["version"] != v + 1 or len(episodes) != row["terminal"]:
            raise ValueError("Noncontiguous generation or missing receipts")
        records = [episode(v, r) for r in sorted(episodes, key=lambda r: (r["offset"], r["lane"]))]
        metric = dict(
            row,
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
            effective_rows=self.effective_rows,
            shuffle_chunk=self.shuffle_chunk,
            epochs=2,
            gamma=1,
            combat_lambda=0.95,
            macro_lambda=0.95,
            practice_lanes=self.practice_lanes,
            practice_bank="silent-mix-v2" if self.practice_lanes else None,
            human_mix="human-mix-v3" if self.practice_lanes else None,
            solver_mix=os.getenv("STS2_S14_GAP", "gap-v10") if self.practice_lanes else None,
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
            metric[key + "_episodes"] = len(selected)
            metric[key + "_wins"] = sum(r["win"] for r in selected)
        for domain, count in zip(("combat", "macro"), row["panel_choice_counts"], strict=True):
            metric[domain + "_choices"] = count
            for ref in ("start", "behavior"):
                metric[domain + "_" + ref + "_kl"] = row["panel"][-1][ref][domain]
        append(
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
        append(self.episodes, records)
        append(self.metrics, [metric])
        self.version += 1

    def close(self, reason):
        append(
            self.folder / "segments.jsonl",
            [
                dict(
                    self.header,
                    event="end",
                    reason=reason,
                    end_generation=self.version,
                    timestamp=time(),
                )
            ],
        )
        (self.folder / "supervisor.pid").unlink(missing_ok=True)


def archive_ema(journal, version, ema, ema5m=None):
    import torch

    folder = journal.train / "ema" / journal.sid
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"v{version}.pt"
    temp = path.with_suffix(".partial")
    if path.exists():
        raise FileExistsError(path)
    payload = dict(version=version, timestamp=time(), ema=ema)
    if ema5m is not None:
        payload.update(ema5m=ema5m, ema_halflives=dict(ema=40_000_000, ema5m=5_000_000))
    with temp.open("xb") as stream:
        torch.save(payload, stream)
    temp.rename(path)
