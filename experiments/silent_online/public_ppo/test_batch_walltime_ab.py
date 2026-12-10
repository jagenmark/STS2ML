import json
from pathlib import Path
import pytest
import batch_walltime_ab as ab


def test_preparation_does_not_change_live_command():
    cmd = [
        "python",
        "ppo_long.py",
        str(ab.MAIN),
        "--continue",
        "--half-speed",
        "--seconds",
        "86400",
        "--gamma",
        "1.0",
        "--replay-min-act",
        "1",
    ]
    for first in (True, False):
        args = ab.train_command(cmd, Path("arm"), Path("frozen"), 20, 3590, first)
        assert args[2] == "arm" and "--half-speed" not in args
        assert args[args.index("--seconds") + 1] == "3590"
        assert ("--resume-from" in args) == first
        assert ("--continue" in args) != first
        assert args[-4:] == cmd[-4:]
    assert cmd[2:5] == [str(ab.MAIN), "--continue", "--half-speed"]


def test_disjoint_wall_budget_and_same_checkpoint(tmp_path, monkeypatch):
    (tmp_path / "large/train").mkdir(parents=True)
    (tmp_path / "large/train/protocol.json").write_text('{"horizon":1024,"minibatch":1024}')
    clock = [0]
    ends = iter([8, 16])
    calls = []
    cmd = ["python", "ppo_long.py", str(ab.MAIN), "--continue", "--half-speed", "--seconds", "86400"]
    monkeypatch.setattr(ab.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(ab, "idle", lambda: None)

    def fake_train(args, arm, env, out):
        calls.append((args, env))
        clock[0] += int(args[args.index("--seconds") + 1]) + 13
        version = next(ends)
        (arm / "train" / f"v{version}.npz").write_bytes(b"test")
        (arm / "train" / f"boundary-{version}.json").write_text("{}")
        with (arm / "segments.jsonl").open("a") as f:
            print(json.dumps(dict(event="end", end_generation=version)), file=f)

    monkeypatch.setattr(ab, "timed_process", fake_train)
    monkeypatch.setattr(ab, "measured_work", lambda *args: {})
    result = ab.train_arm(tmp_path, "large", cmd, {}, 5)
    assert [p["wall_seconds"] for p in result] == [3613, 7213]
    assert [int(c[c.index("--seconds") + 1]) for c, _ in calls] == [3600, 3587]
    assert all(env["PUBLIC_MINIBATCH"] == env["PUBLIC_HORIZON"] == "1024" for _, env in calls)


def test_paired_summary_counts():
    a = {s: dict(win=v, a1=True, a2=True, floor=44) for s, v in zip("abc", (1, 0, 0))}
    b = {s: dict(a[s], win=int(s != "a")) for s in a}
    r = ab.compare(a, b)["win"]
    assert (r["improved"], r["worsened"]) == (2, 1)
    assert r["delta"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        ab.compare(a, {"x": b["a"]})


def test_panel_keeps_all_seed_ids_and_resumes(tmp_path, monkeypatch):
    import pipeline_state

    checkpoint = tmp_path / "ck"
    checkpoint.write_bytes(b"checkpoint")
    output = tmp_path / "rows.json"

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def map(self, fn, tasks):
            for owner, ids, path in tasks:
                assert all(i % pipeline_state.LANES // pipeline_state.actor_lanes(13) == owner for i in ids)
                yield [dict(seed=f"TIME1129_EVAL_{i:07d}", status="terminal") for i in ids]

    monkeypatch.setattr(ab, "ProcessPoolExecutor", Pool)
    assert len(ab.panel(checkpoint, output)) == 576
    monkeypatch.setattr(ab, "ProcessPoolExecutor", lambda **kw: pytest.fail("unexpected second eval"))
    assert len(ab.panel(checkpoint, output)) == 576
    checkpoint.write_bytes(b"other")
    with pytest.raises(RuntimeError, match="identity"):
        ab.panel(checkpoint, output)


def test_main_restored_after_failed_arm(tmp_path, monkeypatch):
    from types import SimpleNamespace

    main = tmp_path / "main"
    train = main / "train"
    run = tmp_path / "batch" / "session"
    train.mkdir(parents=True)
    run.mkdir(parents=True)
    (train / "boundary-12.json").write_text("{}")
    reservation = run.parent / "gpu-reserved.json"
    monkeypatch.setattr(ab, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(ab, "MAIN", main)
    monkeypatch.setattr(ab, "RESERVATION", reservation)
    monkeypatch.setattr(ab, "idle", lambda: None)
    restarted = []
    cmd = ["python", "ppo_long.py", str(main), "--continue", "--half-speed"]
    env = {"PUBLIC_HORIZON": "512"}

    def launch(actual, **kwargs):
        assert actual == cmd and kwargs["env"] == env
        assert reservation.exists() and not (main / "STOP").exists()
        out = train / "metrics-12-test.jsonl"
        out.write_text('{"version":12}\n')
        import os

        os.utime(out, (ab.time.time() + 1, ab.time.time() + 1))
        restarted.append(True)
        return SimpleNamespace(pid=123, poll=lambda: None)

    monkeypatch.setattr(ab.subprocess, "Popen", launch)
    original = SimpleNamespace(wait=lambda timeout: 0, is_running=lambda: False)
    with pytest.raises(RuntimeError, match="simulated failure"):
        with ab.main_pause(run, original, cmd, env):
            assert (main / "STOP").exists() and reservation.exists()
            raise RuntimeError("simulated failure")
    assert restarted and not reservation.exists()
    assert (main / "supervisor.pid").read_text() == "123"
