"""Exercise actual PPO pipes, shared shards, overlap and recovery on CPU with four lanes."""

import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from unittest.mock import patch

from policy_pilot import ART, MAIN, configure, digest, environment, read, write


# Also runs in Windows-spawned actor processes. Restrict changes to this harness.
if __name__ == "__mp_main__":
    configure()


def segments(folder, checkpoint, lengths):
    from decision_panel import ready
    configure()
    import ppo_timed
    if ppo_timed.LANES != 4 or ppo_timed.EVAL_SEEDS != 0:
        raise RuntimeError("Not a four-lane CPU integration test")
    if folder.exists() or folder.is_relative_to(MAIN.parent):
        raise ValueError("A new private run directory is required")
    split, total = lengths[0], sum(lengths)
    # Start the CPU learner via this same shim to configure the four-lane
    # topology before importing the standard ppo_timed learner entry point.
    with patch.object(ppo_timed, "__file__", __file__):
        for start, end in ((0, split), (split, total)):
            if not ready(folder, 6):
                raise RuntimeError("Insufficient headroom or STOP requested")
            os.environ["PUBLIC_GENERATIONS"] = str(end)
            if start:
                # Resume must not silently turn a trained policy into an
                # unlabelled control. Reject this before spawning children.
                with patch.dict(os.environ, PUBLIC_PIMC_FEEDBACK="shadow"):
                    try:
                        ppo_timed.run(folder, resume=start, learner_device="cpu", rollout_mode="overlap")
                    except ValueError as exc:
                        if "Incompatible checkpoint protocol" not in str(exc):
                            raise
                    else:
                        raise RuntimeError("Unpinned feedback mode on resume")
            ppo_timed.run(folder, resume=start, learner_device="cpu", rollout_mode="overlap",
                          warm_start_ema=checkpoint if not start else None, act1_elite_bonus=0.,
                          boundary_stop=lambda: (folder / "STOP").exists(), log_suffix="-test")
            if not (folder / f"boundary-{end}.json").exists():
                raise RuntimeError("Integration run stopped before the checkpoint")
    logs = [json.loads(line) for start in (0, split) for line in
            (folder / f"metrics-{start}-test.jsonl").read_text().splitlines()]
    assert len(logs) == total
    for i, r in enumerate(logs):
        assert r["version"] == i and r["behavior_version"] == max(0, i - 1)
        assert r["optimizer_steps"] == 8 and r["unique"] == 512 and r["gamma"] == 1.
        assert r["ema_steps"] == 8 * (i + 1)
        assert r["expert_service"]["alive"] and r["expert_service"]["io_errors"] == 0
        assert r["expert_inbox"].get("invalid", 0) == 0
        assert r["shared_shards"] == 1 and not r["segment_restore_resets"]
        if i >= split:
            assert r["expert_inbox"]["max_age"] <= i - split
    assert not list(folder.glob("feedback-*/"))
    for start in (0, split):
        state = read(folder / f"feedback-{start}.json")
        assert not state["alive"] and state["received"] > 0 and not state.get("failed")
    assert logs[split]["behavior_sha"] == logs[split - 2]["sha"]
    assert read(folder / "warm-start.json")["source_sha256"] == digest(checkpoint)
    assert all((folder / f"opt-{step}.pt").is_file() for step in (split, total))
    report = dict(segments=lengths, decisions=sum(r["unique"] for r in logs),
                  updates=sum(r["optimizer_steps"] for r in logs), rows=sum(r["expert_rows"] for r in logs),
                  accepted=sum(r["expert_inbox"].get("accepted", 0) for r in logs),
                  active_updates=[r["version"] for r in logs if r.get("expert_pair_error", 0) > 0],
                  max_age=max(r["expert_inbox"]["max_age"] for r in logs),
                  offers=sum(r["expert_offers"].count("offered") for r in logs),
                  prefight=sum(r["prefight_rows"] for r in logs),
                  source=digest(checkpoint), rejected_mode_switch=True, ema_steps=logs[-1]["ema_steps"],
                  teacher=[read(folder / f"feedback-{step}.json") for step in (0, split)],
                  lag=[r["behavior_version"] for r in logs],
                  shared=[r["shared_shards"] for r in logs])
    write(folder / "verification.json", report)
    print(report, flush=True)


def replay_session(fixture, version, records):
    """Inject one archived *question* before the test, never a precomputed answer."""
    from expert_service import Session
    from expert_stream import publish, read_slot
    job = read_slot(fixture)
    if job["generation"] != version:
        raise ValueError("The archived input must come from the warm-start checkpoint")

    class Rehearsal(Session):
        def advance(self, gen, checkpoint, sha):
            if gen != self.resume:
                return super().advance(gen, checkpoint, sha)
            # Re-offer this public decision on the private clock. The worker
            # must reconstruct the game, recompute its policy and search it.
            publish(self.path / "offer-fixture.z", dict(job, generation=gen))
            super().advance(gen, checkpoint, sha)
            deadline = time.monotonic() + 180
            label = self.path / "target-00.z"
            # The deterministic fixture waits only before the test actors are
            # started. The real supervisor never waits for the teacher.
            while not label.exists():
                status = self.telemetry()
                if (not status["alive"] or time.monotonic() >= deadline
                        or any(status.get(k) for k in ("failed", "ineligible", "weak", "reversed", "screen"))):
                    raise RuntimeError(f"No confirmed control fixture: {status}")
                time.sleep(.2)
            data = read_slot(label)
            if (data["row_digest"] != job["row_digest"] or data["teacher"] != gen
                    or data["teacher_sha"] != sha):
                raise ValueError("Unexpected control fixture provenance")
            records[self.config["mode"]] = dict(input=digest(fixture), teacher=sha, label=digest(label),
                                                winner=data["evidence"]["winner"], baseline=data["evidence"]["baseline"])

    return Rehearsal


def shadow_control(folder, checkpoint, lengths, fixture):
    """Branch at an ordinary checkpoint and prove that collection alone is inert."""
    from decision_panel import ready
    configure()
    import ppo_timed
    import expert_service
    from ppo_long import copy_boundary

    if folder.is_relative_to(MAIN.parent) or ppo_timed.LANES != 4 or ppo_timed.EVAL_SEEDS != 0:
        raise ValueError("Use a private CPU pilot with four lanes")
    folder.mkdir(parents=True, exist_ok=False)
    control, shadow = folder / "control", folder / "shadow"
    trained = folder / "train"
    labels = {}
    session = (replay_session(fixture, int(checkpoint.stem[1:]), labels) if fixture
               else expert_service.Session)
    split, total = lengths[0], sum(lengths)

    def run(path, start, end):
        if not ready(folder, 6):
            raise RuntimeError("Insufficient headroom or STOP requested")
        os.environ["PUBLIC_GENERATIONS"] = str(end)
        ppo_timed.run(path, resume=start, learner_device="cpu", rollout_mode="overlap",
                      warm_start_ema=checkpoint if not start else None, act1_elite_bonus=0.,
                      boundary_stop=lambda: (folder / "STOP").exists(), log_suffix="-test")
        if not (path / f"boundary-{end}.json").exists():
            raise RuntimeError("Stopped before the requested boundary")

    with patch.object(ppo_timed, "__file__", __file__):
        with patch.dict(os.environ, PUBLIC_PIMC_FEEDBACK=""):
            run(control, 0, split)
            copy_boundary(control, shadow, split)
            if fixture:
                copy_boundary(control, trained, split)
            run(control, split, total)
        with patch.object(expert_service, "Session", session):
            with patch.dict(os.environ, PUBLIC_PIMC_FEEDBACK="shadow", PUBLIC_PIMC_FEEDBACK_FROM=str(split)):
                run(shadow, split, total)
            if fixture:
                with patch.dict(os.environ, PUBLIC_PIMC_FEEDBACK="train", PUBLIC_PIMC_FEEDBACK_FROM=str(split)):
                    run(trained, split, total)

    def metrics(path):
        return [json.loads(line) for line in (path / f"metrics-{split}-test.jsonl").read_text().splitlines()]

    baseline, observed = metrics(control), metrics(shadow)
    assert len(baseline) == len(observed) == total - split
    for a, b in zip(baseline, observed, strict=True):
        assert b["expert_rows"] == 0 and b["expert_service"]["alive"]
        assert "expert_rows" not in a and "expert_service" not in a
        for field in ("version", "behavior_sha", "unique", "optimizer_steps", "minibatch_order_sha256",
                      "reward", "prefight_rows", "step_limits", "segment_restore_resets", "sha"):
            if a[field] != b[field]:
                raise ValueError(f"Shadow collection changed {field} in generation {a['version']}")
    baseline_protocol, shadow_protocol = [read(path / "protocol.json") for path in (control, shadow)]
    assert shadow_protocol.pop("pimc_feedback")["mode"] == "shadow"
    assert baseline_protocol == shadow_protocol
    assert digest(control / f"opt-{split}.pt") == digest(shadow / f"opt-{split}.pt")
    assert digest(control / f"boundary-{split}.json") == digest(shadow / f"boundary-{split}.json")
    service = read(shadow / f"feedback-{split}.json")
    assert service.get("received") and not service["io_errors"] and not service.get("failed")
    evidence = {}
    if fixture:
        trained_rows = metrics(trained)
        changed = trained_rows[0]
        assert labels["shadow"] == labels["train"]
        assert changed["expert_rows"] == observed[0]["expert_inbox"]["accepted"] == 1
        assert changed["expert_pair_error"] > 0 and changed["sha"] != observed[0]["sha"]
        for field in ("version", "behavior_sha", "unique", "optimizer_steps", "minibatch_order_sha256",
                      "reward", "prefight_rows", "step_limits", "segment_restore_resets"):
            assert changed[field] == observed[0][field]
        evidence = dict(archived_question=labels["train"], first_pair_loss=changed["expert_pair_error"],
                        first_trained_sha=changed["sha"], first_shadow_sha=observed[0]["sha"],
                        trained_rows=[r["expert_rows"] for r in trained_rows])
    write(folder / "verification.json", dict(
        source=digest(checkpoint), segments=lengths, service=service, **evidence,
        start_optimizer=digest(control / f"opt-{split}.pt"),
        start_boundary=digest(control / f"boundary-{split}.json"),
        identical_checkpoints=[dict(version=r["version"] + 1, sha=r["sha"]) for r in observed],
        accepted=sum(r["expert_inbox"].get("accepted", 0) for r in observed),
        matched_decisions=sum(r["unique"] for r in observed)))


def main():
    if sys.argv[1:2] == ["learner"]:
        if sys.argv[7] != "cpu":
            raise ValueError("This test never launches a GPU learner")
        configure()
        runpy.run_module("ppo_timed", run_name="__main__")
        return
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--version", type=int, default=17920)
    cli.add_argument("--checkpoints", type=Path, default=MAIN,
                     help="Directory with v<version>.npz, e.g. a retained private copy")
    cli.add_argument("--segments", nargs=2, type=int, default=[5, 4], metavar=("BEFORE", "AFTER"))
    cli.add_argument("--shadow-control", action="store_true", help="Compare an unmodified branch and shadow mode")
    cli.add_argument("--fixture", type=Path, help="Also re-search one archived question on shadow and training branches")
    cli.add_argument("--runtime", type=Path, default=ART / "public-ppo-schema13-v114-fast7")
    cli.add_argument("--search-runtime", type=Path, default=ART / "pimc-restore-fast7")
    cli.add_argument("--dll", type=Path, default=ART / "public-ppo-schema13-fp32/schema13_tokens4.dll")
    cli.add_argument("--run", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.fixture and not args.shadow_control:
        cli.error("--fixture requires --shadow-control")
    if min(args.segments) < 2:
        cli.error("Use two segments of at least two generations each")
    if args.run:
        args_run = args.folder.resolve(), args.checkpoints.resolve() / f"v{args.version}.npz", args.segments
        if args.shadow_control:
            shadow_control(*args_run, args.fixture)
        else:
            segments(*args_run)
        return
    if args.version < 11801:
        cli.error("Use a gamma-one checkpoint")
    env = environment("control", dict(train_seed=121220, first=0, seeds=0, horizon=128, minibatch=128))
    env.update(PUBLIC_PATCH_RUNTIME=str(args.runtime.resolve()), PUBLIC_SCHEMA13_DLL=str(args.dll.resolve()),
               PUBLIC_PIMC_RUNTIME=str(args.search_runtime.resolve()), PUBLIC_LR="0.00005",
               PUBLIC_PIMC_FEEDBACK="train", PUBLIC_REPLAY_FRACTION="0.12", PUBLIC_REPLAY_SAVE_BACKED="1")
    subprocess.run([sys.executable, "-B", "-u", __file__, *sys.argv[1:], "--run"], check=True, env=env,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                 | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))


if __name__ == "__main__":
    main()
