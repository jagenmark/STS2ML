"""EI-01 frozen policy replay. Read local archives only, never create a game host."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
PPO = ROOT / "experiments/silent_online/public_ppo"
ART = ROOT / "artifacts"
sys.path.insert(0, str(PPO))


def offline():
    if os.name == "nt":
        import ctypes
        if not ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40):
            raise ctypes.WinError()
    else:
        os.nice(10)
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ.update(PUBLIC_MODEL_SCHEMA="13", PUBLIC_COMMIT_SMITH="1", PUBLIC_SCHEMA13_FASTWIRE="0",
                      PUBLIC_SCHEMA13_INFERENCE="native",
                      PUBLIC_SCHEMA13_DLL=str(ART / "public-ppo-schema13-fp32/schema13_tokens7.dll"),
                      PUBLIC_PATCH_RUNTIME=str(ART / "pimc-restore-fast18b-cards"))


def no_workers(event, args):
    if event in ("subprocess.Popen", "os.system", "os.spawn", "socket.connect"):
        raise RuntimeError("The offline replay cannot launch a worker or connect to a service")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    offline()


import numpy as np  # noqa: E402

import expert_queue_replay as old  # noqa: E402
from expert_bridge import select, student_gate, variation  # noqa: E402
from expert_bridge_teacher import harm  # noqa: E402
from expert_learning import REFRESH, eligible_version  # noqa: E402
from expert_stream import decode_target, owner_digest, read_slot  # noqa: E402
from policy_pilot import digest, read  # noqa: E402
from ei_shadow_queue import (  # noqa: E402
    CAP, ORDERS, RESERVE, TICKS, Call, Snapshots, compare, require, schedule,
)


PINS = {
    "release": "e550064e4d3886bebeb9f45298cfa889f95b9e1f37784c8e173349a0f2f35d3d",
    "previous": "cd9e161bd92aba1d341244df457b04804bc34571941805e92f7312bc277d2470",
    "two_updates": "15a2384b77afbe1616f2f5c9d011d5e2e5c3575c21acf61464b878917bd413a0",
    "sixteen_updates": "df617e825b219fba074c82442cd2474ecf2089f25b73391a12b0904575f06a8f",
    "paired_manifest": "35583cf5dc16645379a94e7eac4cde52d7ae340008260923f6a3a452f0515d69",
    "paired_receipts": "6085fed7b34bb027a465aed246363a4c417a0cf310bcb2e0caf483ced0bb7f30",
}


def pinned(path, expected):
    require(digest(path) == expected, f"Changed file: {path.name}")
    return read(path)


def first_release(clock):
    """Include the release of the first prefetched generation in the clock audit."""
    path, = old.MAIN.glob("metrics-21293-*.jsonl")
    line = path.read_bytes().splitlines()[-len(clock)-1]
    require(sha256(line).hexdigest() == PINS["release"], "Changed initial release")
    previous = json.loads(line)
    require(previous["version"] == clock[0]["behavior_version"]
            and previous["learner_end"] <= clock[0]["learner_start"], "Wrong release sequence")
    return previous["learner_end"]


def service(t, choices):
    ticks = t["cpu_s"] * TICKS
    require(0 <= ticks <= RESERVE and ticks == int(ticks) and t["cpu_s"] == t["host_s"] + t["python_s"]
            and abs(t["t1"] - t["t0"] - t["time"]) < 1e-6 and 0 < t["time"] < 60,
            "Bad archived clock or CPU cost")
    gate = t["gate"]
    require(gate in ("ineligible", "screen", "weak", "reversed", "confirmed"), "Unknown proposal result")
    trees = 0 if gate == "ineligible" else 2 * min(4, choices) + (0 if gate == "screen" else 8)
    require(t["jobs"] == trees, "Changed tree count")
    return Call(t["time"], int(ticks), trees, t["action"] if gate == "confirmed" else None)


def requests(inputs):
    """Reuse the original public reconstruction and audit both service repetitions."""
    require(digest(old.TRACE) == old.PINS["trace"], "Unknown teacher trace")
    times = sorted((t for t in map(json.loads, old.TRACE.read_bytes().splitlines()) if t["arm"] == "T"),
                   key=lambda t: (t["repeat"], t["i"]))
    files = sorted(inputs, key=lambda x: sha256(x.encode()).digest())[:280]
    require(len(times) == 560 and len(files) == 280, "Incomplete trace")
    jobs, rows, calls = [], [], ([], [])
    for i, name in enumerate(files):
        path = old.BASE / "inputs2" / name
        require(digest(path) == inputs[name], "Unknown offer")
        job = read_slot(path)
        a, b = times[i], times[280+i]
        require(a["repeat"] == 0 and b["repeat"] == 1 and a["i"] == b["i"] == i
                and all(a[k] == b[k] for k in ("request", "owner", "digest", "gate", "action", "jobs"))
                and a["request"] == job["digest"] and a["owner"] == owner_digest(job),
                "Unpaired timing or owner")
        row = old.public_row(job)
        rows.append(row)
        jobs.append((job["digest"], job["row_digest"], a["owner"], job["generation"]))
        for out, event in zip(calls, (a, b), strict=True):
            out.append(service(event, len(row[1])))
    roots, wires, owners, sources = zip(*jobs)
    require(len(set(roots)) == len(set(wires)) == 280, "Duplicate root or wire")
    require(all(v < 21618 - old.MAX_LABEL_AGE for v in sources), "Changed source range")
    return rows, calls, dict(roots=len(rows), games=len(set(owners)), original_eligible=0,
                             source_range=[min(sources), max(sources)])


def snapshots(rows, previous, *, rotate):
    if rotate:
        folder = old.LAB / "v17664-followup/control"
        updates = pinned(folder / "training.json", PINS["sixteen_updates"])
        require([u["gen"] for u in updates] == list(range(16)), "Non-consecutive pilot")
        hashes = {str(u["gen"] + 1): u["sha256"] for u in updates}
        start = 2
    else:
        folder = ART / "throughput-v21293/lab26a/A1/train"
        path, = folder.glob("metrics-21618-*.jsonl")
        require(digest(path) == PINS["two_updates"], "Wrong private trial")
        updates = list(map(json.loads, path.read_bytes().splitlines()))
        require([u["version"] for u in updates] == [21618, 21619] and all(
            u["behavior_version"] == u["version"] - 1
            and u["behavior_sha"] == previous["weights"][str(u["behavior_version"])] for u in updates),
            "Incompatible lagged controls")
        hashes = {**previous["weights"], **{str(u["version"] + 1): u["sha"] for u in updates}}
        start = 21618
    raw, ema = {}, {}
    for key, sha in hashes.items():
        v = int(key)
        path = folder / f"v{v:03}.npz"
        raw[v] = list(old.predictions(path, sha, "raw", rows))
        if v >= start and (v - start) % REFRESH == 0:
            ema[v] = [p for _, p in old.predictions(path, sha, "ema", rows)]
    return Snapshots(raw, ema, hashes, start, not rotate)


def drift(models):
    result = {}
    for v in sorted(models.raw):
        if v < models.start:
            continue
        deltas = [variation(a[1], b[1]) for a, b in zip(models.raw[v-1], models.raw[v], strict=True)]
        changed = sum(a[1].argmax() != b[1].argmax() for a, b in zip(models.raw[v-1], models.raw[v], strict=True))
        result[v] = dict(raw_top_changes=int(changed), mean_raw_tv=sum(deltas) / len(deltas),
                         teacher=models.teacher(v))
    return result


def census(models, calls, previous):
    """Bypass scheduling to isolate policy drift. Lock the original student choice."""
    routes, reasons = Counter(), Counter()
    checks = {"21619": Counter(), "21620": Counter()}
    for i, call in enumerate(calls):
        teacher = models.ema[21618][i]
        route = select(models.raw[21617][i][1], teacher)
        routes[route] += 1
        if call.winner is None:
            continue
        require(0 <= call.winner < len(teacher) and call.winner != teacher.argmax()
                and teacher[call.winner] > 0, "Inconsistent teacher action")
        reason, top, _ = student_gate(*models.raw[21618][i], teacher, call.winner)
        reasons[reason] += 1
        if reason == "ready":
            for key, results in checks.items():
                status, _, _ = student_gate(*models.raw[int(key)][i], teacher, call.winner, top)
                results[status] += 1
    require(routes == previous["panel"]["route"] and reasons == previous["panel"]["confirmed_policy_gates"],
            "Previous frozen panel did not reproduce")
    return dict(all_routes=dict(routes), first=dict(reasons), locked=checks)


def fight_veto(pairs, checked_arm):
    """Historical diagnostic only. This does not substitute for the bridge's separate deep review."""
    require(len(pairs) == 16, "Missing fight repeat")
    for pair in pairs:
        for arm in ("proposed", "original", "current"):
            o = pair[arm]
            require(o["complete"] is True and not o.get("censored", False)
                    and type(o["dead"]) is bool and type(o["hp"]) is int and o["hp"] >= 0
                    and o["dead"] == (o["hp"] == 0) and type(o["used"]) is int and o["used"] >= 0,
                    "Unresolved historical fight")
    for arm in dict.fromkeys(("original", checked_arm)):
        cases = [(p["proposed"], p[arm]) for p in pairs]
        losses = sum(a["dead"] and not b["dead"] for a, b in cases)
        hp = sum(a["hp"] - b["hp"] for a, b in cases)
        potions = sum(a["used"] - b["used"] for a, b in cases)
        if reason := harm(losses, hp, potions):
            return reason
        if arm == checked_arm and hp == potions == 0 and not any(b["dead"] and not a["dead"] for a, b in cases):
            return "no_benefit"
    return "no_veto_seen"


def historical(previous):
    """An independent audit of authentic targets. No panel outcome enters the simulation."""
    base = old.BASE
    folder = base / "current-17941"
    meta = pinned(folder / "manifest.json", PINS["paired_manifest"])
    manifest = pinned(base / "tested-map/manifest.json", old.PINS["inputs"])
    source = pinned(base / "outcomes16/manifest.json", old.PINS["targets"])
    identities = previous["historical"]["weights"]
    require(meta["sources"] == source["sources"] and meta["manifest"] == old.PINS["inputs"]
            and meta["worlds"] == 16 and meta["first"] == 26 and meta["reassessment"] == dict(
                original=old.PINS["targets"], continuation_sha=identities["17941"], policy="ema", compare_current=True),
            "Unmatched paired outcomes")
    paths = sorted(folder.glob("result-*.json"))
    require(len(paths) == len(meta["sources"]) == 24 and sha256(b"".join(
        bytes.fromhex(digest(p)) for p in paths)).hexdigest() == PINS["paired_receipts"], "Changed fight data")
    all_rows = []
    for path in paths:
        index = int(path.stem.split("-")[1])
        a, b = meta["sources"][str(index)]
        record = pinned(base / "tested-map" / path.name, a)
        target_file = base / "tested-map" / f"target-{index:04}.z"
        job_file = base / "inputs2" / record["source"]
        require(digest(target_file) == b and digest(job_file) == manifest["inputs"][job_file.name],
                "Unknown target or question")
        target, job, receipt = read_slot(target_file), read_slot(job_file), read(path)
        row, teacher, pair, _ = decode_target(target)
        require(receipt["owner"] == owner_digest(job)
                and record["digest"] == receipt["digest"] == job["digest"] == target["digest"]
                and record["generation"] == job["generation"] == target["generation"]
                and target["row_digest"] == job["row_digest"] and target["teacher"] == 17920
                and target["teacher_sha"] == identities["17920"]
                and pair == (record["winner"], record["baseline"]), "Unbound historical pair")
        all_rows.append((row, target, teacher, pair, receipt))
    rows = [r[0] for r in all_rows]

    def predictions(version, mode):
        return old.predictions(old.LAB / f"feedback-v18560/checkpoints/v{version}.npz", identities[str(version)], mode, rows)

    counts, vetoes = Counter(), Counter()
    for item, initial, later, origin, current in zip(all_rows, predictions(17920, "raw"), predictions(17941, "raw"),
                                                    predictions(17920, "ema"), predictions(17941, "ema"), strict=True):
        _, target, teacher, (winner, original), receipt = item
        require(np.array_equal(teacher, origin[1]) and current[1].argmax() == receipt["current"],
                "Historical EMA or evaluation move mismatch")
        if eligible_version(target, identities, 17941) != "ready":
            counts["ineligible"] += 1
            continue
        counts["eligible"] += 1
        reason, top, _ = student_gate(*initial, teacher, winner)
        if reason != "ready":
            counts["initial_" + reason] += 1
            continue
        counts["ready"] += 1
        status, _, _ = student_gate(*later, teacher, winner, top)
        counts["later_" + status] += 1
        if status != "ready":
            continue
        if top not in (original, receipt["current"]):
            counts["missing_comparator"] += 1
            continue
        vetoes[fight_veto(receipt["pairs"], "original" if top == original else "current")] += 1
    require((counts["eligible"], counts["ready"], counts["later_ready"]) == (5, 4, 3),
            "Historical recheck count changed")
    return dict(policy=dict(counts), historical_fight_screen=dict(vetoes), verified_usable=None)


def run():
    from policy_options import ACTIVE

    previous = pinned(ROOT / "docs/evidence/expert-queue-v21618.json", PINS["previous"])
    require(ACTIVE == {"commit_smith": True} and digest(Path(os.environ["PUBLIC_SCHEMA13_DLL"])) == previous["actor"]
            and (ART / "public-ppo-source-9fa35b1986a8e689bbd4b1040bb30c621738a9be/src").is_dir(),
            "Use the existing actor and certified source")
    clock = old.clocks(21293, 35, "clock")
    manifest = pinned(old.BASE / "tested-map/manifest.json", old.PINS["inputs"])
    rows, calls, panel = requests(manifest["inputs"])
    current = snapshots(rows, previous, rotate=False)
    longer = snapshots(rows, previous, rotate=True)
    require(current.hashes["21618"] == clock[-1]["sha"], "Wrong teacher")
    report = dict(protocol="EI-01/offline-shadow-v1", pins={**PINS, **old.PINS}, actor=previous["actor"],
                  panel=panel, orders=ORDERS, cpu_cap_s=CAP/TICKS, reserve_s=RESERVE/TICKS,
                  weights=current.hashes, drift=drift(current), policy_checks=census(current, calls[0], previous),
                  historical=historical(previous))
    release = first_release(clock)
    regular = schedule(clock, old.timeline, current.start, 3, False, release)
    frequent = schedule(clock, old.timeline, current.start, 3, True, release)
    report["regular"] = compare(regular, current, calls[0])
    report["frequent"] = compare(frequent, current, calls[0])
    report["impaired"] = compare(frequent, current, calls[0], impaired=True)
    report["screen_passed"] = report["frequent"]["screen"] and report["impaired"]["screen"]
    report["repeat_timing"] = compare(frequent, current, calls[1])
    proxy = [Call(c.seconds, c.ticks, c.trees, None) for c in calls[0]]
    report["routing_only"] = dict(weights=longer.hashes, drift=drift(longer))
    for mode in ("regular", "frequent"):
        long_blocks = schedule(clock, old.timeline, longer.start, 15, mode == "frequent", release)
        report["routing_only"][mode] = compare(long_blocks, longer, proxy)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    path = cli.parse_args().output.resolve()
    require(not path.exists() and not path.is_relative_to(ROOT) and shutil.disk_usage(path.parent).free > 23.3 * 2**30,
            "Use a fresh private output outside the checkout with enough free space")
    sys.addaudithook(no_workers)
    report = run()
    encoded = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    require(shutil.disk_usage(path.parent).free - len(encoded) > 23.3 * 2**30, "Low free space")
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(encoded + "\n")
    print("Queue screening criterion met:", report["screen_passed"])
