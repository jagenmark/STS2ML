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
