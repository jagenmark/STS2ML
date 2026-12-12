"""Rehearse private learning plans and log reconstruction without a game or learner."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

import learning_pair as pair
from test_combat_practice import panel


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(pair.practice, "BASE", tmp_path / "pairs")
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("No processes allowed"))


@pytest.mark.parametrize("mode", ["volume", "selection", "acc4", "acc8"])
@pytest.mark.parametrize("fast", [False, True])
def test_jobs(mode, fast, monkeypatch):
    import ppo_long
    parsed = []
    monkeypatch.setattr(ppo_long, "supervise", parsed.append)
    spec = pair.plan("fixture", mode, fast)
    for job in spec["jobs"]:
        monkeypatch.setattr(sys, "argv", job["argv"][3:])
        ppo_long.main()
        args = parsed[-1]
        assert args.generations == pair.END and args.resume_generation == pair.START
        assert args.resume_from == pair.perf.MAIN / "train"
        assert args.output == Path(spec["root"]) / job["arm"]
        assert args.private_gib == 16 and args.available_gib == 3 and not args.max_restarts
        assert job["env"]["PUBLIC_SCHEMA13_DLL"] == str(pair.FAST if fast else pair.perf.DLL)
        assert all((job["env"].get(k) == v) == fast for k, v in pair.perf.OPTIONS.items())
        assert ("COMBAT_PRACTICE_ALLOCATION" in job["env"]) != mode.startswith("acc")
        files = pair.private_files(job)
        timed = files["ppo_timed.py"]
        assert (b"reg07_factor=" in timed) == mode.startswith("acc")
        assert (b"TimedActor = practice_actor" in timed) != mode.startswith("acc")
    control, candidate = spec["jobs"]
    if mode.startswith("acc"):
        assert (control["factor"], candidate["factor"]) == (1, int(mode[-1]))
    else:
        assert candidate["reserved"] == [0, 8, 16]
        assert control["reserved"] == ([] if mode == "volume" else candidate["reserved"])
    assert not Path(spec["root"]).exists()


def write_rows(path, data):
    path.write_text("".join(json.dumps(r) + "\n" for r in data))


@pytest.mark.parametrize("mode", ["volume", "acc4", "acc8"])
def test_rebuild(mode, monkeypatch):
    spec = pair.plan("offline", mode, fast=True)
    spec["inputs"] = {"pins": {f"v{v}.npz": str(v) for v in (pair.START-1, pair.START)}}
    root = Path(spec["root"])
    root.mkdir(parents=True)
    spec["sources"] = {}
    monkeypatch.setattr(pair.perf, "boundary", lambda *a: {})
    monkeypatch.setattr(pair.practice, "validate_boundary", lambda *a: None)
    for job in spec["jobs"]:
        code = Path(job["argv"][3]).parent
        code.mkdir(exist_ok=True)
        spec["sources"][code.name] = {}
        factor = job.get("factor", 1)
        train = root / job["arm"] / "train"
        train.mkdir(parents=True)
        write_rows(train.parent / "segments.jsonl", [
            dict(event="supervisor", generation=pair.START, target=pair.END, commit_smith=True,
                 inference_library=str(pair.FAST), runtime=str(pair.perf.HOST)),
            dict(event="start"), dict(event="end", end_generation=pair.END, reason=None,
                                     emergency=False, returncode=0)])
        pair.perf.save(train / f"boundary-{pair.END}.json", {})
        write_rows(train / "episodes-x.jsonl", [dict(status="terminal")])
        lanes, metric = panel(job.get("reserved", []))
        if "factor" in job:
            metric.update(reg07_factor=factor, microbatches=48, ema_step_decay=.999**factor,
                          reg07_movement={"combat": {"rows": 2}}, loss_mean=.1, gradient_norm_max=1.)
        versions = range(pair.START, pair.END)
        hashes = {v: str(v) for v in range(pair.START-1, pair.END+1)}
        for v in (pair.END-1, pair.END):
            file = train / f"v{v}.npz"
            file.write_bytes(str(v).encode())
            hashes[v] = pair.perf.digest(file)
        data = [dict(metric, version=v, rollout_id=v, behavior_version=v-1, seconds=100+i*5,
                     behavior_sha=hashes[v-1], sha=hashes[v+1],
                     ema_steps=pair.START*48+(i+1)*(48//factor), epochs=2, optimizer_steps=48//factor,
                     minibatch_order_sha256=str(v), actor_panel_status=["reader"]*7+["publisher"],
                     learner_gather_plans=48, next_prefetch_ready=3) for i, v in enumerate(versions)]
        write_rows(train / "metrics-x.jsonl", data)
        for i in range(8):
            write_rows(train / f"combat_practice-{i}.jsonl",
                       [dict(rollout=v, lanes=lanes[3*i:3*i+3]) for v in versions])
    pair.perf.save(root / "manifest.json", spec)
    report = dict(pair.result(spec), plan_sha256=pair.stamp(spec))
    pair.perf.save(root / "report.json", report)
    assert report["strength"] == "unmeasured"
    if mode == "volume":
        assert report["exposure_gate"] == "pass"
    assert pair.replay("offline")[1] == report
    data[2]["minibatch_order_sha256"] = "changed"
    write_rows(train / "metrics-x.jsonl", data)
    with pytest.raises(ValueError, match="minibatch order"):
        pair.replay("offline")
    data[2]["minibatch_order_sha256"] = str(pair.START + 2)
    data[2]["behavior_sha"] = "wrong policy"
    write_rows(train / "metrics-x.jsonl", data)
    with pytest.raises(ValueError, match="weight chain"):
        pair.replay("offline")
    data[2]["behavior_sha"] = hashes[pair.START + 1]
    data[2]["replay_save_restore_failures"] = 1
    write_rows(train / "metrics-x.jsonl", data)
    with pytest.raises(ValueError, match="restore"):
        pair.replay("offline")


def test_held_inputs_and_selection(monkeypatch):
    monkeypatch.setattr(pair, "verify", lambda spec: None)
    monkeypatch.setattr(sys, "argv", ["learning_pair", "selection", "--name", "test", "--verify-inputs"])
    with pytest.raises(ValueError, match="volume pair"):
        pair.main()
    monkeypatch.setattr(sys, "argv", ["learning_pair", "volume", "--name", "test", "--execute", "bad"])
    with pytest.raises(ValueError, match="Changed plan"):
        pair.main()
    assert not pair.practice.BASE.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Uses the Windows launch lock")
def test_both_code_trees_exist_before_first_arm(monkeypatch):
    spec = pair.plan("stage", "acc4")
    spec["sources"] = {}
    for job in spec["jobs"]:
        assert job["env"]["PUBLIC_FULL_DIAGNOSTICS_THROUGH"] == str(pair.END)
        name = Path(job["argv"][3]).parent.name
        spec["sources"][name] = {k: pair.reg07.sha(v) for k, v in pair.private_files(job).items()}
    started = []

    def check(root, manifest, job):
        pair.verify_sources(manifest)
        started.append(job["arm"])

    monkeypatch.setattr(pair.practice, "idle", lambda: None)
    monkeypatch.setattr(pair, "run_arm", check)
    monkeypatch.setattr(pair, "result", lambda _: {"ok": True})
    assert pair.execute(spec)["ok"]
    assert started == ["control", "candidate"]


def test_value_summary_preserves_old_reports_and_rejects_mixed_rows():
    from reg07_report import summary
    old = dict(value_projection=.5, change=.1, retraced=.7, start_gap=.1,
               remaining=.05, actor_kl_before=.02, learner_kl=.01)
    new = dict(old, value_gap_rms=.4, value_step_rms=.3, value_remaining_rms=.25, value_return_rms=.2)
    assert "value_gap_rms" not in summary([old])
    assert summary([new])["value_return_rms"] == .2
    with pytest.raises(ValueError, match="Incomplete value"):
        summary([old, new])


def test_screen_holds_on_missing_or_stalled_observations():
    from reg07_report import screen

    def arm(factor, projection, motion):
        row = dict(value_projection=projection, change=motion, retraced=.7, start_gap=.1,
                   remaining=.05, actor_kl_before=.02, learner_kl=.01)
        return dict(movement={str(i): {"combat": dict(row)} for i in range(2, 8)},
                    factor=factor, decisions=6*24576, decisions_per_second=100, metrics_sha256="fixture")

    report = dict(phase="acc4", plan_sha256="fixture", relative_speed=.9,
                  control=arm(1, 1, .1), candidate=arm(4, -.75, .05))
    assert screen(report, 0, 8)["decision"] == "further_study"
    report["candidate"] = arm(4, -.78, .05)
    assert not screen(report, 0, 8)["checks"]["projection"]
    report["candidate"] = arm(4, .25, .049)
    assert not screen(report, 0, 8)["checks"]["motion"]
    report["candidate"]["movement"].pop("3")
    assert screen(report, 0, 8)["decision"] == "hold"
