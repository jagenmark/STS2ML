"""Authorize one whole-process rollback for a narrowly identified live engine failure."""
import json
import re
import sys
import time
import zipfile
from pathlib import Path

MANIFEST = "bd10589fa1d1b9d00bf8831a387a9a3e7c08ca030865e094fec177e8abd69770"


def classify(trace):
    lines = [s for s in trace.splitlines() if s and not s[0].isspace()]
    if not lines or not re.fullmatch(
        r"lane=(?:[0-9]|1[0-9]|2[0-3]) trajectory=\d+ step=\d+ mode=(?:practice|full) action=play_card index=\d+", lines[-1]
    ):
        return None
    if "in _dispatch" not in trace or "in _receive" not in trace or "in pending_collection" not in trace:
        return None
    prefix = "Traceback (most recent call last):"
    block = [s for s in lines if s not in (prefix, "RuntimeError: " + prefix)]
    if not block:
        return None
    error = block[0]
    if re.fullmatch(r"RuntimeError: Invalid card index \d+, hand has \d+ cards", error):
        kind = "hand-index"
    elif re.fullmatch(
        r"RuntimeError: Combat turn timed out before reaching the next decision\. The run has not been marked as a defeat; "
        r"see stderr for engine diagnostics\. \[combat_turn_timeout \{'round': \d+, 'player_phase': '[A-Za-z]+', "
        r"'combat_in_progress': True, 'action_executor_running': (?:True|False), 'hp': \d+\}\]", error
    ):
        kind = "turn-timeout"
    else:
        return None
    expected = [error, lines[-1]]
    if len(block) > 1 and block[1].startswith("card_index="):
        expected.insert(1, block[1])
    return kind if block == expected * 2 else None


def active_segment(log, journal):
    # One supervisor log can span several pipeline reloads at 256 boundaries.
    starts = [i for i, line in enumerate(log) if line.startswith("ready")]
    count = 2 * len(starts) - 1
    if not starts or starts[0] != 0 or len(journal) < count:
        raise ValueError("Missing segment history")
    events = [json.loads(line) for line in journal[-count:]]
    seen = set()
    for i, offset in enumerate(starts):
        segment = events[2 * i]
        sid, generation = segment["segment"], segment["generation"]
        if (segment["event"] != "start" or type(generation) is not int or generation < 0
                or not re.fullmatch("[0-9a-f]+", sid) or sid in seen
                or not log[offset].startswith(f"ready {sid} {generation} ")):
            raise ValueError("Unverified segment start")
        seen.add(sid)
        if i:
            previous = events[2 * i - 2]
            boundary = (previous["generation"] // 256 + 1) * 256
            cursor = previous["generation"]
            saved = cursor
            for line in log[starts[i - 1] + 1:offset]:
                if line.startswith("update "):
                    cursor += 1
                    if not line.startswith(f"update {cursor} "):
                        raise ValueError("Non-contiguous updates before reload")
                elif line.startswith("saved "):
                    if line != f"saved {cursor}" or cursor <= saved:
                        raise ValueError("Unexpected publication before reload")
                    saved = cursor
                elif line.startswith("recycle "):
                    raise ValueError("Unexpected process change")
            if (generation != boundary or events[2 * i - 1] != dict(
                    event="end", segment=previous["segment"], end_generation=boundary)
                    or cursor != boundary or saved != boundary):
                raise ValueError("Unverified segment transition")
    return segment, log[starts[-1]:]


def contracts():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/silent_online/public_ppo"))
    try:
        import schema14_main
    finally:
        sys.path.pop(0)
    return schema14_main


def archive_size(train, manifest, version):
    """Match the production contracts, including the first short block and lazy Adam state."""
    if manifest == MANIFEST and version % 16 == 0:
        return 506
    main = contracts()
    if manifest in main.CURSED:
        sequence = main.sequence_start(train, manifest, version)
        start = main.curse_start(train, manifest, version, sequence)
        if manifest == main.EVENT_MANIFEST:
            start = main.event_start(train, manifest, version, start)
        if version % 16 == 0 or version == start + 4:
            return 566  # Existing AUX-02 Adam state, including the migration boundary.
    if manifest == main.SEQUENCE_MANIFEST:
        receipt = json.loads((train / "sequence-start.json").read_bytes())
        start = receipt["version"]
        if (type(start) is int and start > 28832 and start % 16 == 0
                and receipt["manifest"] == manifest and version >= start
                and (version % 16 == 0 or version == start + 4)):
            # Three new heads with four tensors each, in raw and EMA. Adam
            # allocates a step and two moments per tensor on first use.
            return 530 if version == start else 566
    raise ValueError("Unexpected recovery contract or boundary")


def reserve(base, tag, now):
    if not re.fullmatch(r"\d{8}-\d{6}", tag):
        raise ValueError("Invalid tag")
    stem = base.parent / ("s14-main-" + tag)
    kind = classify(stem.with_suffix(".err").read_text(encoding="utf-8-sig"))
    if not kind:
        raise ValueError("Unrecognized engine failure")
    log = stem.with_suffix(".log").read_text().splitlines()
    segment, log = active_segment(log, (base / "segments.jsonl").read_text().splitlines())
    train = base / "train"
    latest = json.loads((train / "latest.json").read_text())
    version = latest["version"]
    protocol = json.loads((train / "protocol.json").read_text())
    if (type(version) is not int or version <= 0
            or any(train.glob("tmp*")) or (train / "latest.tmp").exists()
            or any(int(p.stem[1:]) > version for p in train.glob("v*.pt"))
            or protocol["manifest"] != latest["manifest"] or protocol["schema"] != 14
            or version < segment["generation"] or version != segment["generation"] and f"saved {version}" not in log):
        raise ValueError("Unverified publication or segment")
    progress = max([segment["generation"]] + [int(s.split()[1]) for s in log if s.startswith("update ")])
    if progress < version or progress - version >= 64:
        raise ValueError("Unexpected unpublished suffix")
    expected_size = archive_size(train, latest["manifest"], version)
    with zipfile.ZipFile(train / f"v{version}.pt") as checkpoint:
        if (len(checkpoint.namelist()) != expected_size or not checkpoint.getinfo("archive/data.pkl").file_size
                or "archive/data/0" not in checkpoint.NameToInfo or checkpoint.testzip() is not None):
            raise ValueError("Invalid checkpoint")
    directory = base / "engine-recoveries"
    directory.mkdir(exist_ok=True)
    if sum(p.stat().st_mtime >= now - 3600 for p in directory.glob("v*.json")) >= 2:
        raise ValueError("Hourly engine retry limit")
    if (base / "STOP").exists() or (base.parent / "s14-cpu.lock").exists():
        raise ValueError("Paused or locked")
    with (directory / f"v{version}.json").open("x") as out:
        json.dump(dict(tag=tag, reason=kind, version=version, progress=progress, time=now), out)
    return version


if __name__ == "__main__":
    print(reserve(Path("artifacts/public-ppo-schema14-v114-main"), sys.argv[1], time.time()))
