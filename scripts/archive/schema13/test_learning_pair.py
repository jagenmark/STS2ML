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


def test_fresh_plan_and_private_injection(monkeypatch, capsys):
    import ppo_timed
    from combat_practice import PracticeManager
    monkeypatch.setattr(sys, "argv", ["learning_pair", "volume", "--name", "fresh", "--fast", "--start", "25192"])
    pair.main()
    printed = json.loads(capsys.readouterr().out)
    spec = printed["plan"]
    assert printed["sha256"] == pair.stamp(spec)
    assert [j["reserved"] for j in spec["jobs"]] == [[], [0, 8, 16]]
    for job in spec["jobs"]:
        argv, env = job["argv"], job["env"]
        assert argv[argv.index("--resume-generation") + 1] == "25192"
        assert argv[argv.index("--generations") + 1] == argv[argv.index("--checkpoint-every") + 1] == "25200"
        assert env["PUBLIC_DETERMINISTIC_GPU"] == "1" and env["PUBLIC_CRITIC_REFRESH"] == "local"
        assert env["PUBLIC_SCHEMA13_DLL"] == str(pair.FAST) and env["PUBLIC_PATCH_RUNTIME"] == str(pair.perf.HOST)
    timed = pair.private_files(job)["ppo_timed.py"]
    assert pair.reg07.sha(timed) == spec["private_timed_sha256"]
    namespace = {"__name__": "private_fixture"}
    exec(compile(timed, "private/ppo_timed.py", "exec"), namespace)
    assert namespace["ReplayManager"] is PracticeManager
    assert namespace["worker"].__globals__["TimedActor"].__name__ == "PracticeActor"
    assert namespace["learner"].__code__.co_code == ppo_timed.learner.__code__.co_code
    assert not pair.practice.BASE.exists()
    with pytest.raises(ValueError, match="--start"):
        pair.plan("bad", "selection", preserved=True, start=25192)
    archived = pair.plan("archive", "volume", fast=True, preserved=True)
    assert all(str(pair.PRESERVED) in j["argv"] and j["env"]["PUBLIC_CRITIC_REFRESH"] == "local"
               for j in archived["jobs"])


def test_pause_guards(tmp_path, monkeypatch):
    import psutil
    from unittest.mock import Mock
    marker = tmp_path / "STOP"
    monkeypatch.setattr(pair, "PAUSE", marker)
    monkeypatch.setattr(pair.perf, "BASE", tmp_path)
    monkeypatch.setattr(pair.perf, "ART", tmp_path)
    monkeypatch.setattr(psutil, "process_iter", lambda _: [])
    spec = dict(start=25192)
    assert not pair.paused(spec)
    note = "Manual pause requested for RL-01 by tester"
    for text in ("Manual pause requested", "unknown", note + " Overnight safety hold", note):
        marker.write_text(text)
        spec["pause_sha"] = pair.perf.digest(marker)
        assert pair.paused(spec) == (text == note)
    marker.write_text(note + "2")
    assert not pair.paused(spec)
    marker.write_text(note)
    for path in (tmp_path / "main01.lock", tmp_path / "batch-walltime-ab/gpu-reserved.json"):
        path.parent.mkdir(exist_ok=True)
        path.touch()
        assert not pair.paused(spec)
        path.unlink()
    proc = Mock(info={"name": "python.exe"})
    proc.cmdline.return_value = ["python", "ppo_long.py", str(pair.perf.MAIN)]
    monkeypatch.setattr(psutil, "process_iter", lambda _: [proc])
    assert not pair.paused(spec) and marker.read_text() == note


def test_fresh_publication(tmp_path, monkeypatch):
    perf = pair.perf
    monkeypatch.setattr(pair, "paused", lambda _: True)
    monkeypatch.setattr(perf, "MAIN", tmp_path)
    monkeypatch.setattr(perf, "HOST", tmp_path)
    monkeypatch.setattr(perf, "DLL", tmp_path / "schema13_tokens7.dll")
    monkeypatch.setattr(perf, "REPO", tmp_path)
    train = tmp_path / "train"
    train.mkdir()
    evidence = tmp_path / "docs/evidence"
    evidence.mkdir(parents=True)
    version = 25192
    spec = pair.plan("fresh", "volume", start=version)
    write_rows(tmp_path / "segments.jsonl", [dict(event="end", reason="user", emergency=False, returncode=0,
                                                end_generation=version)])
    host = tmp_path / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    host.parent.mkdir(parents=True)
    host.write_bytes(b"fixture")
    perf.DLL.write_bytes(b"fixture")
    runtime = tmp_path / "runtime.json"
    perf.save(runtime, dict(files=[host.relative_to(tmp_path).as_posix()]))
    protocol = train / "protocol.json"
    perf.save(protocol, dict(schema=13, commit_smith=True))
    pins = {p.name: perf.digest(p) for p in (host, runtime, protocol)}
    perf.save(evidence / "ppo-cost-v21618.json", dict(frozen=dict(source=pins)))
    perf.save(evidence / "shared-panels-v21618.json", dict(inputs={perf.DLL.name: perf.digest(perf.DLL)}))
    weights = {}
    for key, v in (("current", version), ("previous", version-1)):
        file = train / f"v{v}.npz"
        file.write_bytes(str(v).encode())
        weights[key] = dict(version=v, sha256=perf.digest(file))
    optimizer = train / f"opt-{version}.pt"
    optimizer.write_bytes(b"fixture")
    perf.save(train / f"boundary-{version}.json", dict(
        version=version, marks=[version], weights=weights, optimizer_sha256=perf.digest(optimizer),
        protocol_snapshot=perf.read(protocol), actors=[dict(lanes=[None, None])] * 12,
        seed_replay_state=dict(entries=[])))
    assert pair.inputs(spec)["pins"][optimizer.name] == perf.digest(optimizer)
    with pytest.raises(ValueError, match="latest"):
        pair.inputs(dict(spec, start=version-1))
    optimizer.write_bytes(b"changed")
    with pytest.raises(ValueError, match="optimizer SHA"):
        pair.inputs(spec)


def test_approved_fast_receipt(tmp_path, monkeypatch):
    perf = pair.perf
    monkeypatch.setattr(perf, "BASE", tmp_path)
    monkeypatch.setattr(perf, "REPO", tmp_path)
    monkeypatch.setattr(pair, "FAST", tmp_path / "fast.dll")
    pair.FAST.write_bytes(b"approved")
    trial = perf.output("refresh03")
    trial.mkdir()
    manifest = dict(dlls=dict(B=str(pair.FAST)), external={str(pair.FAST): perf.digest(pair.FAST)},
                    critic_refresh="local")
    report = dict(manifest=pair.stamp(manifest), decision="candidate_checks_passed")
    evidence = tmp_path / "docs/evidence"
    evidence.mkdir(parents=True)
    perf.save(evidence / "refresh03.json", report)
    perf.save(trial / "manifest.json", manifest)
    perf.save(trial / "report.json", report)
    monkeypatch.setattr(perf, "process", lambda root, plan: report if root == trial and plan == manifest else {})
    assert pair.fast_receipt(reconstruct=True) == perf.digest(pair.FAST)
    monkeypatch.setattr(perf, "process", lambda *_: {})
    with pytest.raises(ValueError, match="reconstruction"):
        pair.fast_receipt(reconstruct=True)
    pair.FAST.write_bytes(b"changed")
    with pytest.raises(ValueError, match="refresh03"):
        pair.fast_receipt()


@pytest.mark.parametrize("mode", ["volume", "selection", "acc4", "acc8"])
def test_rebuild(mode, monkeypatch):
    fresh = mode in ("volume", "selection")
    spec = pair.plan("offline", mode, fast=True, start=25192 if fresh else None)
    start = spec["start"]
    end = start + pair.practice.UPDATES
    spec["inputs"] = {"pins": {f"v{v}.npz": str(v) for v in (start-1, start)}}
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
            dict(event="supervisor", generation=start, target=end, commit_smith=True,
                 inference_library=str(pair.FAST), runtime=str(pair.perf.HOST)),
            dict(event="start"), dict(event="end", end_generation=end, reason=None,
                                     emergency=False, returncode=0)])
        pair.perf.save(train / f"boundary-{end}.json", {})
        write_rows(train / "episodes-x.jsonl", [dict(status="terminal")])
        lanes, metric = panel(job.get("reserved", []))
        if "factor" in job:
            metric.update(reg07_factor=factor, microbatches=48, ema_step_decay=.999**factor,
                          reg07_movement={"combat": {"rows": 2}}, loss_mean=.1, gradient_norm_max=1.)
        versions = range(start, end)
        hashes = {v: str(v) for v in range(start-1, end+1)}
        for v in (end-1, end):
            file = train / f"v{v}.npz"
            file.write_bytes(str(v).encode())
            hashes[v] = pair.perf.digest(file)
        data = [dict(metric, version=v, rollout_id=v, behavior_version=v-1, seconds=100+i*5,
                     behavior_sha=hashes[v-1], sha=hashes[v+1],
                     ema_steps=start*48+(i+1)*(48//factor), epochs=2, optimizer_steps=48//factor,
                     minibatch_order_sha256=str(v), actor_panel_status=["reader"]*7+["publisher"],
                     learner_gather_plans=48, next_prefetch_ready=3) for i, v in enumerate(versions)]
        if fresh:
            for i, row in enumerate(data):
                row.update(nonterminal_cuts=100 if i < 2 else 30,
                           critic_refresh=dict(mode="local", anchors=1 if i < 2 else 1000, successors=0,
                                               value_rms=3 if i % 2 else 4, continuation_rms=.25))
            for field, value in (("mode", "behavior"), ("anchors", 0), ("successors", 1),
                                 ("optimizer_steps", 12), ("learner_gather_plans", 47)):
                target = data[0] if field in data[0] else data[0]["critic_refresh"]
                original = target[field]
                target[field] = value
                with pytest.raises(ValueError):
                    pair.audit_metrics(data, job, True, start)
                target[field] = original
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
    if fresh:
        for arm in ("control", "candidate"):
            assert report[arm]["critic_refresh"] == dict(
                anchors=6000, nonterminal_cuts=180, value_rms=12.5**.5, continuation_rms=.25)
    assert pair.replay("offline")[1] == report
    data[2]["minibatch_order_sha256"] = "changed"
    write_rows(train / "metrics-x.jsonl", data)
    with pytest.raises(ValueError, match="minibatch order"):
        pair.replay("offline")
    data[2]["minibatch_order_sha256"] = str(start + 2)
    data[2]["behavior_sha"] = "wrong policy"
    write_rows(train / "metrics-x.jsonl", data)
    with pytest.raises(ValueError, match="weight chain"):
        pair.replay("offline")
    data[2]["behavior_sha"] = hashes[start + 1]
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


def test_selection_requires_matching_pass(monkeypatch, capsys):
    prior = pair.plan("first", "volume", fast=True, start=25192)
    prior["sources"] = {"code": {}}
    report = {"exposure_gate": "hold"}
    monkeypatch.setattr(pair, "verify", lambda spec: spec.update(sources=prior["sources"]))
    monkeypatch.setattr(pair, "replay", lambda _: (prior, report))
    monkeypatch.setattr(sys, "argv", ["learning_pair", "selection", "--name", "second", "--start", "25200",
                                      "--volume-run", "first", "--fast", "--verify-inputs"])
    with pytest.raises(ValueError, match="Repeat volume"):
        pair.main()
    report["exposure_gate"] = "pass"
    pair.main()
    spec = json.loads(capsys.readouterr().out)["plan"]
    assert spec["volume_run"] == "first"
    assert [j["allocation"]["selection"] for j in spec["jobs"]] == ["uniform", "uncertainty"]
    assert all(j["reserved"] == [0, 8, 16] for j in spec["jobs"])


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


def test_targets_main_ignores_private_resume_from():
    main = str(pair.perf.MAIN)
    assert pair._targets_main(["python.exe", "-B", "experiments/silent_online/public_ppo/ppo_long.py", main, "--continue"])
    assert pair._targets_main(["python.exe", "-B", "ppo_long.py", "_segment", main + "\\train", "25395"])
    assert not pair._targets_main([
        "python.exe", "-B", "combat_practice_runs\\pair-v\\code\\ppo_long.py",
        "combat_practice_runs\\pair-v\\control", "--resume-from", main + "\\train",
    ])
    assert not pair._targets_main([
        "python.exe", "-B", "combat_practice_runs\\pair-v\\code\\ppo_long.py",
        "_segment", "combat_practice_runs\\pair-v\\control\\train", "25395",
    ])
    assert not pair._targets_main(["python.exe", "-c", f"print('ppo_long.py {main}')"])
