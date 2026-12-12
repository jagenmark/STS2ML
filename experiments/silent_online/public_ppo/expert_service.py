"""One optional, low-priority PIMC teacher owned by a private PPO segment."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zlib

from decision_panel import memory_pressure
from expert_learning import DRIFT_LIMIT, LOG_ODDS_STEP, MARGIN_SCALE, MAX_PER_UPDATE, REFRESH, USES
from expert_search import DEFAULT_PROPOSAL, PROPOSALS, budget, compatible_options, setup, teach
from expert_stream import FORMAT, MAX_LABEL_AGE, MAX_LABELS, MAX_QUEUE_AGE, UnsupportedCounter, publish, read_slot
import pimc_v2 as pimc
from policy_pilot import MAIN, digest, read, write


def replace_marker(path, data):
    """Absorb transient Windows read locks without sleeping on the PPO path."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    for attempt in range(3):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 2:
                raise


class StatusWriter:
    """Publish immutable snapshots. A Windows reader may delay retirement, never publication."""

    def __init__(self, folder):
        self.folder = folder
        self.sequence = 0
        self.published = []

    def publish(self, status):
        dest = self.folder / f"stats-{self.sequence:010d}.json"
        replace_marker(dest, dict(status, status_sequence=self.sequence))
        self.sequence += 1
        self.published.append(dest)
        # Retain two complete snapshots. Retry a pinned file on the next report.
        for old in self.published[:-2]:
            try:
                old.unlink(missing_ok=True)
            except OSError:
                continue
            self.published.remove(old)


def latest_status(folder, previous=None):
    latest = previous or {}
    try:
        paths = sorted(folder.glob("stats-??????????.json"), reverse=True)
    except OSError:
        return latest
    for path in paths:
        try:
            sequence = int(path.stem[6:])
            if sequence <= latest.get("status_sequence", -1):
                break
            snapshot = read(path)
        except (ValueError, OSError):
            continue
        if isinstance(snapshot, dict) and snapshot.get("status_sequence") == sequence:
            return snapshot
    return latest


def protocol(folder, mode, *, schema, gamma, save_backed, act_list, options, runtime=None, proposal=None):
    if mode not in ("train", "shadow") or folder.resolve().is_relative_to(MAIN.parent):
        raise ValueError("Choose shadow or train in a private PPO run")
    # commit_smith affects only card_select after choosing SMITH at a rest site.
    # The teacher starts in combat and stops at combat exit. PPO pins the menu
    # separately in the parent protocol, including during feedback migration.
    if (schema != 13 or gamma != 1. or not save_backed or act_list != "seeded"
            or not compatible_options(options)):
        raise ValueError("Use seeded Schema 13, gamma 1, save-backed encounters and standard inputs")
    if proposal is None:
        proposal = os.getenv("PUBLIC_PIMC_TEACHER_PROPOSAL", DEFAULT_PROPOSAL)
    if proposal not in PROPOSALS:
        raise ValueError("Unknown teacher proposal")
    runtime = runtime or Path(os.getenv("PUBLIC_PIMC_RUNTIME", pimc.RUNTIME))
    config = runtime / "runtime.json"
    if read(config).get("pimc_map_odds") != 1:
        raise ValueError("Use the verified -RestoreMapOdds PIMC host")
    from settings import runtime_host
    pins = dict(manifest=digest(config), host=digest(runtime_host(runtime)),
                actor=digest(runtime / "schema13_actor.dll"))
    return dict(mode=mode, format=FORMAT, runtime=str(runtime.resolve()), pins=pins,
                budget=json.loads(json.dumps(asdict(budget()))), max_age=MAX_LABEL_AGE,
                max_pending=MAX_QUEUE_AGE, slots=MAX_LABELS, refresh=REFRESH, uses=USES,
                batch_limit=MAX_PER_UPDATE, max_tv=DRIFT_LIMIT, step=LOG_ODDS_STEP, scale=MARGIN_SCALE,
                prune=True, isolated_pair_forward=1,
                **({"proposal": proposal} if proposal != DEFAULT_PROPOSAL else {}))


def enable_at_boundary(previous, expected, resume):
    """Opt in once on an isolated copy, preserving both PPO and the running games."""
    origin = os.getenv("PUBLIC_PIMC_FEEDBACK_FROM")
    if origin is None or previous == expected:
        return False
    config = expected.get("pimc_feedback")
    if (not resume or str(resume) != origin or not config or previous.get("schema") != 13
            or "pimc_feedback" in previous or expected != {**previous, "pimc_feedback": config}):
        raise ValueError("PUBLIC_PIMC_FEEDBACK_FROM only adds feedback at the specified Schema 13 boundary")
    return True


class Session:
    """Never wait for search on the PPO critical path. No durable training inputs."""

    def __init__(self, folder, config, resume):
        self.folder = folder.resolve()
        self.config = config
        self.resume = resume
        self.versions = {}
        self.current = None
        self.proc = None
        self.errors = 0
        self.failures = Counter()
        self.last_status = {}

    def __enter__(self):
        if self.folder.is_relative_to(MAIN.parent):
            raise ValueError("Feedback is an isolated experiment")
        self.tmp = tempfile.TemporaryDirectory(prefix="feedback-", dir=self.folder)
        self.path = Path(self.tmp.name)
        return self

    def advance(self, gen, checkpoint, sha):
        # The PPO writer atomically replaces immutable files. A temporary
        # same-volume hard link survives pruning without copying 25 MB per poll.
        try:
            if self.current is None or gen - self.current >= REFRESH:
                target = self.path / f"v{gen:03d}.npz"
                os.link(checkpoint, target)
                self.current = gen
                self.versions[str(gen)] = sha
                self.versions = {k: v for k, v in self.versions.items() if int(k) >= gen - MAX_LABEL_AGE}
                for old in self.path.glob("v*.npz"):
                    if int(old.stem[1:]) < gen - REFRESH:
                        try:
                            old.unlink()
                        except OSError:
                            pass  # A worker may still be opening its previous link.
            replace_marker(self.path / "weights.json", dict(generation=gen, teacher=self.current,
                                                            versions=self.versions))
            if self.proc is None:
                write(self.path / "config.json", self.config)
                env = {k: v for k, v in os.environ.items() if not k.startswith(("PUBLIC_", "SILENT_", "STS2_"))}
                with (self.folder / f"feedback-{self.resume}.log").open("a") as log:
                    self.proc = subprocess.Popen(
                        [sys.executable, "-B", "-u", __file__, str(self.path), str(os.getpid())],
                        env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                      | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        except OSError as error:
            self.errors += 1
            code = getattr(error, "winerror", None) or error.errno
            self.failures[f"{Path(error.filename or 'unknown').name}/{code}"] += 1

    def telemetry(self):
        self.last_status = latest_status(self.path, self.last_status)
        return dict(self.last_status, alive=self.proc is not None and self.proc.poll() is None, io_errors=self.errors,
                    **({"io_failures": dict(self.failures)} if self.failures else {}))

    def __exit__(self, *_):
        try:
            (self.path / "STOP").touch()
            if self.proc is not None:
                try:
                    self.proc.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()  # A hung private CPU teacher, never a training process.
                    self.proc.wait(timeout=15)
            write(self.folder / f"feedback-{self.resume}.json", self.telemetry())
        finally:
            self.tmp.cleanup()


class Offers:
    """Read each actor's latest complete proposal at most once, newest first."""

    def __init__(self):
        self.seen = {}
        self.pending = {}
        self.counts = Counter()

    def next(self, folder, generation):
        for path in folder.glob("offer-*.z"):
            try:
                stat = path.stat()
                token = stat.st_ino, stat.st_mtime_ns, stat.st_size
                if self.seen.get(path) == token:
                    continue
                job = read_slot(path)
                self.seen[path] = token
                if type(job["generation"]) is not int:
                    raise ValueError("Invalid generation")
                if path in self.pending:
                    self.counts["superseded"] += 1
                self.pending[path] = job
                self.counts["received"] += 1
            except (OSError, KeyError, TypeError, ValueError, zlib.error):
                self.counts["invalid"] += 1
        for path, job in list(self.pending.items()):
            if generation - job["generation"] > MAX_QUEUE_AGE:
                self.counts["expired"] += 1
                del self.pending[path]
        candidates = [p for p, job in self.pending.items() if job["generation"] <= generation]
        if not candidates:
            return None
        key = max(candidates, key=lambda p: (self.pending[p]["generation"], self.pending[p]["digest"]))
        return self.pending.pop(key)


def serve(folder, parent):
    import psutil
    from pimc_eval import lower_priority

    lower_priority()
    cfg = read(folder / "config.json")
    runtime = Path(cfg["runtime"])
    settled = read(runtime / "runtime.json").get("settled_combat") == 1
    # protocol() resolves the host through settings, which pins the runtime on import.
    os.environ["PUBLIC_PATCH_RUNTIME"] = str(runtime)
    proposal = cfg.get("proposal", DEFAULT_PROPOSAL)
    if cfg != protocol(folder, cfg["mode"], schema=13, gamma=1., save_backed=True,
                       act_list="seeded", options={}, runtime=runtime, proposal=proposal):
        raise ValueError("Teacher protocol changed")
    offers = Offers()
    counts = offers.counts
    teacher = worker = g = None
    paused = False
    recovering = False
    writer = StatusWriter(folder)

    def report():
        try:
            writer.publish(dict(teacher=teacher, generation=g, memory_paused=paused, **counts))
        except OSError as error:
            counts["stats_failures"] += 1
            counts[f"stats_error_{getattr(error, 'winerror', None) or error.errno}"] += 1

    with ExitStack() as stack:
        work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        while not (folder / "STOP").exists() and psutil.pid_exists(parent):
            if reason := memory_pressure(6):
                recovering = False
                if not paused:
                    paused = True
                    counts["memory_pauses"] += 1
                    counts[f"memory_pauses_{reason}"] += 1
                    report()
                    if worker:
                        worker.close_lanes()
                time.sleep(2.)
                continue
            if paused:
                # Require two consecutive good readings before reopening lanes.
                if not recovering:
                    recovering = True
                    time.sleep(2.)
                    continue
                paused = False
                report()
            try:
                marker = read(folder / "weights.json")
                g, version = marker["generation"], marker["teacher"]
                sha = marker["versions"][str(version)]
                if teacher != version:
                    path = folder / f"v{version:03d}.npz"
                    if digest(path) != sha:
                        raise ValueError("Teacher checksum changed")
                    if worker is None:
                        setup(path, runtime)
                        worker = pimc.Worker(path, budget(), work, "below_normal")
                        stack.callback(worker.close)
                        worker.start_lanes()
                    else:
                        from ppo_actor import evaluation_weights
                        worker.inference = pimc.Inference(evaluation_weights(path, "ema"),
                                                          worker.budget.batch_size, worker.profile)
                    teacher = version
                    counts["refresh"] += 1
                    report()
            except OSError:
                time.sleep(.1)
                continue
            job = offers.next(folder, g)
            if job is None:
                time.sleep(.1)
                continue
            # Older hosts can report a transient death before the relic heals.
            if not settled and any(r["id"] == "RELIC.LIZARD_TAIL" for r in job["observation"]["player"]["relics"]):
                counts["unverified_revival"] += 1
                report()
                continue
            from rollout import native
            started = time.monotonic()
            try:
                result, target = teach(worker, job, teacher, sha, prune=cfg["prune"], proposal=proposal)
                counts["trees"] += result.get("trees", 0)
                if target is not None:
                    index = counts["confirmed"] % MAX_LABELS
                    publish(folder / f"target-{index:02d}.z", target)
                counts[result["reason"]] += 1
            except UnsupportedCounter:
                counts["unsupported_counter"] += 1
            except (IndexError, KeyError, OSError, TypeError, ValueError, native.NativeError, TimeoutError,
                    zlib.error) as error:
                counts["failed"] += 1
                if counts["failed"] <= 3:
                    print("Rejected offer", type(error).__name__, str(error)[:200], flush=True)
                worker.close_lanes()
            worker.profile.samples.clear()
            counts["service_ms"] += round(1000 * (time.monotonic() - started))
            report()
        report()


if __name__ == "__main__":
    serve(Path(sys.argv[1]), int(sys.argv[2]))
