"""Standalone CPU teacher for frozen Schema 13 combat questions on Windows.

Stage a private host, check the original teacher panel or label another batch.
Import the actual search modules only after isolating their process settings.
"""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "experiments/silent_online/public_ppo"
ART = ROOT / "artifacts"
BASE = ART / "pimc-restore-fast18b-cards"
LAB = ART / "throughput-v21293"
RUNTIME = ART / "pimc-teacher-fast18b-reuse"
HOST = "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
ACTOR = "schema13_actor.dll"
BASE_SHA = "c2af2b3ee8f9b57be1236f5acf1174e323ca8f94e15ffe35463b22d514d52245"
HOST_SHA = "c52c3de9627201dafd9ed3dc5a2871776bbaf2edd07b91e78ca68b38d34df324"
ACTOR_SHA = "06b314401af83af6737caa53da5657147b90505791711079dcbdc7f7901c51d6"
MANIFEST_SHA = "85fb9e36211a47dd3ffc10d9f38eb4d079be918fadcbef7cb9d09ce8e569393c"
PINS = dict(manifest=MANIFEST_SHA, host=HOST_SHA, actor=ACTOR_SHA)
PANEL = ART / "schema13-pilots/feedback-v17920/inputs2"
MODEL = ART / "public-ppo-schema13-v114-main/train/v21618.npz"
MODEL_SHA = "cfb843d35f6e885d22aca468c9f201602e491cb0cad0492e03b47b638dd6c51d"
REFERENCE = LAB / "teach32a.jsonl"
REFERENCE_SHA = "9d1555cbaaa195472e985ff59be51ac5ba7e0ceb6a3d1cc52097ae7c25b16f3b"
FIELDS = ("digest", "request", "owner", "jobs", "steps", "action", "gate")
ENV = dict(PUBLIC_PATCH_RUNTIME=str(RUNTIME), PUBLIC_COMMIT_SMITH="1", PUBLIC_SCHEMA13_FASTWIRE="1",
           PUBLIC_SCHEMA13_DIRECT_PIPE="1", PUBLIC_SCHEMA13_ROW_REFS="1", PUBLIC_PIMC_BODY_CACHE="1",
           OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", DOTNET_ReadyToRun="1",
           STS2_PIMC_TURN_SNAPSHOT="0")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    require(digest(path) == expected, f"SHA-256 mismatch for {path}")


def reserve(gib):
    require(gib >= 10 and shutil.disk_usage(ART).free >= (gib + .10) * 2**30,
            "Insufficient disk reserve or staging headroom")


def links():
    assets = RUNTIME / "client/artifacts"
    return {assets / "upstreams/sts2-cli/lib": RUNTIME / "lib", assets / "tools/dotnet": ART / "tools/dotnet"}


def verify_runtime():
    require(RUNTIME.resolve(strict=True) == RUNTIME, "Expected a private runtime directory")
    path = RUNTIME / "runtime.json"
    verify(path, MANIFEST_SHA)
    files = json.loads(path.read_bytes())["files"]
    require(files[HOST] == HOST_SHA and files[ACTOR] == ACTOR_SHA, "Unexpected teacher binaries")
    for name, sha in files.items():
        member = RUNTIME / name
        require(member.resolve(strict=True) == member and member.stat().st_nlink == 1,
                f"Expected an independent copy of {name}")
        verify(member, sha)
    for link, target in links().items():
        require(link.is_junction() and link.samefile(target), f"Wrong asset binding for {link}")


def stage():
    """Copy only manifest members. Leave the base, its junctions and the training DLL untouched."""
    import _winapi

    verify(BASE / "runtime.json", BASE_SHA)
    verify(LAB / "search-panels1.dll", ACTOR_SHA)
    manifest = json.loads((BASE / "runtime.json").read_bytes())
    manifest["teacher_profile"] = "fast18b-reuse-v1"
    manifest["files"][ACTOR] = ACTOR_SHA
    payload = (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    require(hashlib.sha256(payload).hexdigest() == MANIFEST_SHA, "Unexpected package manifest")
    RUNTIME.mkdir()
    for name, sha in manifest["files"].items():
        src = LAB / "search-panels1.dll" if name == ACTOR else BASE / name
        dest = RUNTIME / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        verify(dest, sha)
    for link, target in links().items():
        link.parent.mkdir(parents=True, exist_ok=True)
        _winapi.CreateJunction(str(target.resolve(strict=True)), str(link))
    (RUNTIME / "runtime.json").write_bytes(payload)
    verify_runtime()
    print(f"Verified {len(manifest['files'])} files in {RUNTIME}")


def configure():
    # The normal Session.advance clears PUBLIC_* in its child. This process
    # owns its settings and never attaches to a service or to a PPO run.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(CODE))
    for key in list(os.environ):
        if key.startswith(("PUBLIC_", "SILENT_", "STS2_")):
            del os.environ[key]
    os.environ.update(ENV)


def reference():
    verify(REFERENCE, REFERENCE_SHA)
    entries = {}
    seen = set()
    for row in map(json.loads, REFERENCE.read_bytes().splitlines()):
        i = row["i"]
        seen.add((row["arm"], i, row["repeat"]))
        proof = {k: row[k] for k in FIELDS}
        require(entries.setdefault(i, proof) == proof, f"Conflicting reference at {i}")
    require(seen == {(a, i, r) for a in "DOPT" for i in range(96) for r in range(2)}, "Incomplete reference")
    return entries


def memo_counts(dll):
    import schema13_native

    workspace = getattr(schema13_native._local, "workspace", None)
    if workspace is None:
        return 0, 0
    require(workspace.dll is dll and workspace.weights is not None, "Unexpected inference workspace")
    return dll.schema13_memo_probes(workspace.handle), dll.schema13_memo_hits(workspace.handle)


def bindings(worker):
    """Check the warmed session, including the process maps and the live row decoder."""
    import psutil
    from response_pipe import ResponsePipe
    from response_wire import RowDecoder
    from pimc_bodies import PublicBodies
    import rollout
    import root_signals
    import schema12_features

    lane, = worker.search_lanes()
    session = lane.game._game
    proc = session.process
    dll = worker.inference.dll
    require(worker.inference.batch_size == 1 and worker.budget.lanes == 1, "Wrong lane or batch count")
    require(Path(dll._name).samefile(RUNTIME / ACTOR) and rollout.host.samefile(RUNTIME / HOST),
            "Wrong actor or host")
    for process, path in [(psutil.Process(), RUNTIME / ACTOR), (psutil.Process(proc.pid), RUNTIME / HOST)]:
        mapped = [Path(m.path) for m in process.memory_maps() if Path(m.path).name == path.name]
        require(len(mapped) == 1 and mapped[0].samefile(path), f"Expected exactly one mapped {path}")
    require(isinstance(proc.stdout, ResponsePipe) and session.inline_save, "Missing direct reader or inline save")
    require(isinstance(lane.bodies, PublicBodies), "Missing public frame cache")
    require(hasattr(dll, "schema13_memo_hits") and hasattr(dll, "schema13_memo_probes"), "Missing native cache")
    require(schema12_features._record.__module__ == "_schema12_wire_v4"
            and root_signals._role_board.__module__ == "_root_roles_v3", "Missing compiled encoders")
    request = getattr(session, "_row_request", None)
    rows = request.__globals__["json"].rows if request else None
    require(RowDecoder is not None and isinstance(rows, RowDecoder) and rows.serial > 0, "Inactive public row stream")
    return rows, lane.bodies


def loaded_modules():
    """Include the implementations behind the budget and protocol in each receipt."""
    names = ("expert_search", "expert_stream", "expert_service", "pimc_v2", "pimc_bodies", "schema13_native",
             "rollout", "response_pipe", "response_wire", "_root_roles_v3", "_schema12_wire_v4",
             "_response_canonical_v2")
    paths = [Path(sys.modules[name].__file__).resolve(strict=True) for name in names]
    require(all(p.parent == CODE for p in paths), "Unexpected teacher module location")
    return {p.name: digest(p) for p in paths}


def check_call(search, worker, job, teacher, sha, expected):
    """Instrument just the replay check in this process, leaving the normal labeling path alone."""
    from unittest.mock import patch
    from expert_stream import owner_digest

    blocks = []
    drive = search.pimc.drive

    def record(lanes, jobs, *args, **kwargs):
        scores = drive(lanes, jobs, *args, **kwargs)
        require(len(jobs) == len(scores), "Incomplete scores")
        blocks.append((jobs, scores))
        return scores

    with patch.object(search.pimc, "drive", record):
        stats, target = search.teach(worker, job, teacher, sha, prune=True)
    data = json.dumps([stats, target, blocks], sort_keys=True, allow_nan=False, default=lambda x: x.item())
    proof = dict(digest=hashlib.sha256(data.encode()).hexdigest(), request=job["digest"], owner=owner_digest(job),
                 jobs=sum(len(jobs) for jobs, _ in blocks), steps=len(worker.profile.samples["engine_ms"]),
                 action=stats.get("winner", -1), gate=stats["reason"])
    changed = [key for key in FIELDS if proof[key] != expected[key]]
    require(not changed, f"Teacher mismatch at {job['digest']} in {changed}")
    return stats, target


def configure_teacher(folder, checkpoint):
    import expert_service
    import expert_search as search
    from policy_options import ACTIVE

    identity = search.setup(checkpoint, RUNTIME)
    config = expert_service.protocol(folder, "shadow", schema=13, gamma=1., save_backed=True,
                                     act_list="seeded", options=ACTIVE, runtime=RUNTIME)
    require(ACTIVE == {"commit_smith": True} and config["pins"] == PINS, "Wrong protocol or service pins")
    require(identity["runtime"] == MANIFEST_SHA and identity["actor"] == ACTOR_SHA, "Wrong search bindings")
    require(config["prune"] and search.DEFAULT_PROPOSAL == "4x2"
            and config["budget"]["halving_schedule"] == [[4, 2], [2, 4]]
            and config["budget"]["rollout_turns"] == 2, "Wrong proposal budget")
    return search, dict(identity=identity, protocol=config, settings=ENV, launcher=digest(Path(__file__)))


def run(args):
    verify_runtime()
    configure()
    from decision_panel import ready
    from expert_stream import decode_target, publish, read_slot
    from policy_pilot import write

    audit = args.command == "check"
    checkpoint = args.checkpoint.resolve(strict=True)
    require(re.fullmatch(r"v[0-9]+\.npz", checkpoint.name), "Use a numbered checkpoint")
    teacher = int(checkpoint.stem[1:])
    sha = digest(checkpoint)
    if audit:
        require(sha == MODEL_SHA, "Wrong teacher checkpoint for the audit")
        expected = reference()
    files = sorted(args.inputs.glob("root-*.z"), key=lambda f: hashlib.sha256(f.name.encode()).digest())
    files = files[:args.limit]
    require(files and (not audit or len(files) == len(expected)), "Missing teacher inputs")
    folder = output_path(args.tag)
    search, manifest = configure_teacher(folder, checkpoint)
    manifest.update(teacher=teacher, sha=sha, inputs={f.name: digest(f) for f in files},
                    reference=REFERENCE_SHA if audit else None)
    require(ready(folder, 6), "Insufficient headroom or local stop")
    folder.mkdir()
    counts = Counter()
    steps = jobs = 0
    with TemporaryDirectory(dir=folder) as work, closing(
        search.pimc.Worker(checkpoint, search.budget(), Path(work), "below_normal")
    ) as worker:
        rows, bodies = bindings(worker)
        manifest["modules"] = loaded_modules()
        write(folder / "manifest.json", manifest)
        initial = rows.serial
        with (folder / "results.jsonl").open("x", encoding="utf-8") as results:
            for i, file in enumerate(files):
                reserve(args.reserve_gib)
                require(ready(folder, 6), "Insufficient headroom or local stop")
                verify(file, manifest["inputs"][file.name])
                job = read_slot(file)
                worker.profile.samples.clear()
                if audit:
                    stats, target = check_call(search, worker, job, teacher, sha, expected[i])
                else:
                    stats, target = search.teach(worker, job, teacher, sha, prune=True)
                require(stats.get("trees", 0) == len(worker.profile.samples["restore_ms"]), "Restore mismatch")
                require((target is not None) == (stats["reason"] == "confirmed"), "Inconsistent target")
                if target is not None:
                    dest = folder / f"target-{i:04d}.z"
                    publish(dest, target)
                    saved = read_slot(dest)
                    require(saved == target, "Target changed during publication")
                    decode_target(saved)
                results.write(json.dumps(dict(stats, source=file.name), allow_nan=False) + "\n")
                counts[stats["reason"]] += 1
                steps += len(worker.profile.samples["engine_ms"])
                jobs += stats.get("trees", 0)
        dll = worker.inference.dll
        root = memo_counts(dll)
        lane = worker.executor.submit(memo_counts, dll).result()
        probes, hits = map(sum, zip(root, lane))
        if audit:
            require(hits > 0 and bodies.hits > 0 and rows.serial > initial, "Inactive reuse on the audit panel")
        report = dict(calls=len(files), gates=counts, steps=steps, restores=jobs, reader="ResponsePipe",
                      row_start=initial, row_end=rows.serial, body_hits=bodies.hits, body_misses=bodies.misses,
                      memo_probes=probes, memo_hits=hits, matched=len(expected) if audit else None)
    verify_runtime()
    verify(checkpoint, sha)
    require(loaded_modules() == manifest["modules"], "Teacher code changed during labeling")
    report.update(manifest=digest(folder / "manifest.json"), results=digest(folder / "results.jsonl"))
    write(folder / "complete.json", report)
    print(folder)
    print(json.dumps(report, sort_keys=True))


def output_path(tag):
    require(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", tag), "Use a short lowercase run name")
    return ART / f"pimc-teacher-run-{tag}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserve-gib", type=float, default=10, help="Free disk floor, at least 10 GiB")
    modes = parser.add_subparsers(dest="command", required=True)
    modes.add_parser("stage", help="Create a fresh, pinned copy of the isolated host and actor")
    check = modes.add_parser("check", help="Replay and verify the original 96 teacher questions")
    check.add_argument("tag")
    check.set_defaults(checkpoint=MODEL, inputs=PANEL, limit=96)
    label = modes.add_parser("run", help="Label archived root-*.z questions in a new private directory")
    label.add_argument("tag")
    label.add_argument("inputs", type=Path)
    label.add_argument("checkpoint", type=Path)
    label.add_argument("--limit", type=int)
    args = parser.parse_args()
    require(os.name == "nt" and sys.version_info[:2] == (3, 14) and sys.maxsize > 2**32,
            "Use 64-bit Windows CPython 3.14")
    reserve(args.reserve_gib)
    if args.command == "stage":
        stage()
    else:
        require(args.limit is None or args.limit > 0, "Use a positive question limit")
        run(args)


if __name__ == "__main__":
    main()
