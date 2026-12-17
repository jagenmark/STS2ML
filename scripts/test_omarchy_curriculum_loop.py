"""Offline fixtures only. No host, Torch or network."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import time

import pytest

import omarchy_curriculum_loop as loop


def opening(i, alive=False):
    return dict(encounter="INFESTED_PRISM", index=i, act_floor=4,
                start=dict(prefix=[i], rng=i), greedy_alive=alive)


@pytest.fixture
def job(tmp_path):
    source = tmp_path / "export"
    (source / "ema-archive").mkdir(parents=True)
    (source / "openings").mkdir()
    args = SimpleNamespace(ignore_ac=False, dry_run=False, state=tmp_path / "state",
                           anchor=tmp_path / "anchor.json", runner=tmp_path / "runner",
                           k=5, min_delta=2000, push_to=None)
    args.runner.write_text("test")
    loop.save(args.anchor, [opening(1), opening(2)])
    calls = []

    def publish(v):
        weights = source / f"ema-archive/v{v}.pt"
        weights.write_bytes(str(v).encode())
        sha = hashlib.sha256(weights.read_bytes()).hexdigest()
        loop.save(weights.with_suffix(".json"), dict(checkpoint=f"v{v}", sha256=sha,
                  timestamp=time.time(), format="schema14-ema-v1"))
        loop.save(source / f"openings/v{v}-greedy.json",
                  dict(checkpoint=f"v{v}", policy="greedy", ema_sha256=sha,
                       openings=[opening(3), opening(4, True)]))

    def run(req):
        calls.append(req)
        i = req["start"]["rng"]
        alive = (req["method"] == "solver" and i != 3 or
                 req["method"] == "sampled" and i == 1 and req["rng"][2] == 2)
        return dict(verified=True, alive=alive, opening_sha256=req["opening_sha256"],
                    ema_sha256=req.get("ema_sha256"))

    def cycle(**kwargs):
        return loop.cycle(args, loop.Source(str(source)), kwargs.pop("run", run),
                          kwargs.pop("power", lambda: True), **kwargs)

    publish(900)
    return SimpleNamespace(**locals())


def test_ac_and_dry_run(job, tmp_path):
    assert not loop.on_ac(tmp_path)
    plug = tmp_path / "AC"
    plug.mkdir()
    (plug / "online").write_text("1\n")
    assert loop.on_ac(tmp_path)
    assert "battery" in job.cycle(power=lambda: False)
    job.args.ignore_ac = job.args.dry_run = True
    assert "Dry run v900" in job.cycle(power=lambda: False)
    assert not job.calls and not job.args.state.exists()


def test_tracks_cache_cadence(job, capsys):
    report = loop.read(Path(job.cycle()))
    assert "REVIEW ONLY" in capsys.readouterr().out
    a = report["anchor"]["INFESTED_PRISM"]
    b = report["fresh"]["INFESTED_PRISM"]
    assert (a["n"], a["trainable_gap"], a["solver_gap"], a["macro_gap"]) == (2, .5, 1, 0)
    assert a["flags"] == ["trainable_micro"] and a["learning_progress"] is None
    assert b["flags"] == ["macro_bottleneck"] and b["n"] == report["skipped_wins"] == 1
    assert len(job.calls) == 21
    assert [r["rng"] for r in job.calls if "rng" in r][:5] == [[16080, 1, n, 4] for n in range(1, 6)]
    job.publish(2899)
    assert "Skipped" in job.cycle() and len(job.calls) == 21
    job.publish(2900)
    second = loop.read(Path(job.cycle()))
    assert second["anchor"]["INFESTED_PRISM"]["learning_progress"] == 0
    assert [r["start"]["rng"] for r in job.calls if r["method"] == "solver"] == [1, 2, 3, 3]


def test_stagnation_and_weights():
    name = "INFESTED_PRISM"
    rows = {name: [(False, False, True)]}
    a = loop.summarize(rows)
    b = loop.summarize(rows, a)
    c = loop.summarize(rows, b)
    assert not b[name]["flags"]
    assert c[name]["flags"] == ["suspected_perfect_info_ceiling"]
    d = loop.summarize({name: [(True, True, True)]}, c)
    assert d[name]["learning_progress"] == 1 and d[name]["streak"] == 0
    for outcomes, elite in [((0, 1, 1), .15), ((0, 0, 0), .05), ((1, 1, 1), .1)]:
        mix = loop.propose(c if elite == .05 else {}, loop.summarize({name: [outcomes]}))
        assert mix["elite"] == elite and sum(mix.values()) == pytest.approx(1)
        assert mix["seed"] == pytest.approx(.3 - elite)


@pytest.mark.parametrize("failure", ["weights", "panel", "replay", "won", "duplicate"])
def test_fail_closed(job, failure):
    def bad(req):
        result = job.run(req)
        if failure == "replay":
            result["verified"] = False
        if failure == "won" and req["start"]["rng"] == 3:
            result["alive"] = True
        return result
    if failure == "weights":
        (job.source / "ema-archive/v900.pt").write_bytes(b"bad")
    if failure == "panel":
        loop.save(job.source / "openings/v900-greedy.json", dict(checkpoint="v1"))
    if failure == "duplicate":
        loop.save(job.args.anchor, [opening(1)] * 2)
    with pytest.raises(ValueError):
        job.cycle(run=bad)
    assert not (job.args.state / "state.json").exists()
    assert not list(job.args.state.glob("recommendation*"))


def test_partial_cache_and_identity(job):
    power = iter([True] * 3 + [False])
    with pytest.raises(InterruptedError):
        job.cycle(power=lambda: next(power))
    job.cycle()
    assert sum(r["method"] == "solver" for r in job.calls) == 3
    job.publish(3000)
    job.args.k = 2
    with pytest.raises(ValueError, match="protocol"):
        job.cycle()


def test_retry_upload(job):
    job.args.push_to = "helmer:review"
    def fail(*args):
        raise OSError
    with pytest.raises(OSError):
        job.cycle(push=fail)
    uploads = []
    assert "Skipped" in job.cycle(push=lambda path, dest: uploads.append(dest))
    assert uploads == ["helmer:review/recommendation-v900.json"] and len(job.calls) == 21


def test_safety_and_timer(tmp_path):
    with pytest.raises(ValueError):
        loop.safe(tmp_path / "artifacts" / "other")
    with pytest.raises(ValueError):
        loop.remote("helmer:C:/artifacts/live")
    assert "00/4:00:00" in loop.units() and "ConditionACPower=true" in loop.units()


def test_real_cli_adapter(job, capsys, monkeypatch):
    adapter = job.tmp_path / "fake.py"
    adapter.write_text("""
import json, sys
req = json.load(sys.stdin)
print(json.dumps(dict(verified=True, alive=req['method'] != 'greedy',
                      opening_sha256=req['opening_sha256'], ema_sha256=req.get('ema_sha256'))))
""")
    monkeypatch.setattr(loop.sys, "argv", ["loop", "--source", str(job.source), "--ignore-ac",
                                           "--state", str(job.args.state), "--anchor", str(job.args.anchor),
                                           "--runner", str(adapter), "--k", "1"])
    loop.main()
    assert "trainable_micro" in capsys.readouterr().out
    assert loop.read(job.args.state / "recommendation-v900.json")["proposed"]["elite"] == .15


def test_cache_corruption(job):
    job.cycle()
    path = next(job.args.state.glob("solver-*.json"))
    cache = loop.read(path)
    cache["results"].clear()
    loop.save(path, cache)
    job.publish(3000)
    with pytest.raises(ValueError, match="cache checksum"):
        job.cycle()


def test_remote_listing(monkeypatch):
    def listing(cmd, **kwargs):
        assert cmd == ["sftp", "-b", "-", "helmer"]
        assert kwargs["input"] == "ls -1 export/ema-archive/\n"
        return SimpleNamespace(stdout="export/ema-archive/v999.json\nv2000.json\nother.json\n")
    monkeypatch.setattr(loop.subprocess, "run", listing)
    assert loop.Source("helmer:export").latest() == 2000


def test_empty_export_and_all_wins(job):
    assert loop.Source(str(job.tmp_path)).latest() is None
    path = job.source / "openings/v900-greedy.json"
    panel = loop.read(path)
    panel["openings"] = [opening(5, True)]
    loop.save(path, panel)
    report = loop.read(Path(job.cycle()))
    assert report["fresh"] == {} and report["skipped_wins"] == 1
    assert len(job.calls) == 14


def test_display_names_and_two_bucket_limits(job):
    loop.save(job.args.anchor, [dict(opening(1), encounter="Infested Prism"),
                                dict(opening(2), encounter="Aeonglass")])
    report = loop.read(Path(job.cycle()))
    assert set(report["anchor"]) == {"INFESTED_PRISM", "MONSTER.AEONGLASS"}
    votes = {name: dict(flags=["trainable_micro"]) for name in report["anchor"]}
    assert loop.propose(votes, votes) == dict(target=.35, elite=.15, seed=.1, human=.2, explore=.2)
