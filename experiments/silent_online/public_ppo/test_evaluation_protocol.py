"""CPU-only evaluation contract. No host is launched."""

import json
import os
import sys
from types import SimpleNamespace

import pytest
import numpy as np

import cli
import pimc_fight_probe as probe
from evaluation_protocol import describe


@pytest.mark.parametrize("lanes", [2, 3, 4])
@pytest.mark.parametrize("n", [1, 13, 23, 24, 25, 192])
def test_unique_cli_seed_ownership(n, lanes):
    indices = [i for actor in range(cli.evaluation_actors(n, lanes))
               for lane in range(lanes) for i in range(lanes * actor + lane, n, 24)]
    rows = [dict(seed=f"TIME1129_EVAL_{i:07d}") for i in indices]
    cli.verify_panel(rows, n)
    with pytest.raises(RuntimeError):
        cli.verify_panel(rows + rows[:1], n)
    with pytest.raises(RuntimeError):
        cli.verify_panel(rows[1:], n)


def test_evaluation_metadata(tmp_path, monkeypatch):
    source = tmp_path / "v110.npz"
    source.write_bytes(b"frozen")
    monkeypatch.setenv("PUBLIC_NO_POSITION_PRIOR", "1")
    protocol = describe(source, 13, "ema", "seeded", 192, 3000)
    assert protocol["policy_options"]["no_position_prior"]
    assert protocol["weights"] == "ema"
    assert protocol["checkpoint_sha256"] == probe.sha(source)
    assert protocol["action_selection"] == "sample"
    assert protocol["max_episode"] == 3000


@pytest.mark.parametrize("extra,expected", [
    ([], ("ema", "seeded")), (["--eval-weights", "raw", "--act-list", "default"], ("raw", "default")),
])
def test_schema13_cli_defaults_and_explicit_modes(tmp_path, monkeypatch, extra, expected):
    checkpoint = tmp_path / "policy.npz"
    np.savez(checkpoint, schema=13, width=256, heads=8, layers=4, ema_steps=12)
    monkeypatch.setattr(sys, "argv", ["cli", str(tmp_path), "--evaluate", str(checkpoint), *extra])
    monkeypatch.setattr(os, "environ", {})
    seen = []
    monkeypatch.setattr(cli, "evaluate", lambda args: seen.append((args.eval_weights, os.environ["PUBLIC_ACT_LIST"])))
    cli.main()
    assert seen == [expected]


def fake_game(floor, phase, encounter, cleared=False):
    return SimpleNamespace(
        phase=phase, act3_boss1_cleared=cleared,
        progress=lambda: (3, floor, "Boss", False, False),
        _state=dict(player=dict(hp=30), encounter_id=encounter),
        _game=SimpleNamespace(_observation_digest=lambda: str(floor)),
    )


def test_latched_boss_selection_and_matches(monkeypatch):
    monkeypatch.setitem(sys.modules, "ppo_actor", SimpleNamespace(encounter_identity=lambda s: s["encounter_id"]))
    boss1 = probe.FightProbe(probe.parse_target("boss1"))
    boss2 = probe.FightProbe(probe.parse_target("3:Boss2:SECOND"))
    first = fake_game(15, "combat_play", "FIRST")
    assert boss1.enter(first)
    assert not boss2.enter(first)
    reward = fake_game(15, "card_reward", None, True)
    boss1.after(reward)
    assert not boss2.enter(reward)
    second = fake_game(16, "combat_play", "SECOND")
    assert boss2.enter(second)
    assert not boss1.enter(second)
    assert boss2.result["stage"] == "act3_boss2"
    assert boss2.result["floor"] == 16
    boss2.after(fake_game(16, "game_over", None))
    assert boss2.result["survived"] is False


def test_key_only_matches_at_opening(monkeypatch):
    monkeypatch.setitem(sys.modules, "ppo_actor", SimpleNamespace(encounter_identity=lambda s: s["encounter_id"]))
    target = probe.FightProbe(probe.parse_target("3:Monster:MONSTER.A+MONSTER.B"))
    game = fake_game(3, "combat_play", "MONSTER.C")
    game.progress = lambda: (3, 3, "Monster", False, False)
    assert not target.enter(game)
    game._state["encounter_id"] = "MONSTER.A+MONSTER.B"
    assert not target.enter(game)
    game.progress = lambda: (3, 4, "Monster", False, False)
    assert target.enter(game)
    for bad in ("3:Boss:XYZ", "2:Boss2:XYZ", "1:Elite:../", "3:Elite:"):
        with pytest.raises(ValueError):
            probe.parse_target(bad)


def paired():
    opening = dict(act=3, room="Boss", floor=16, encounter="B", digest="digest", hp_in=30,
                   stage="act3_boss2", survived=True, hp_out=5)
    arm = dict(seed="TIME1129_EVAL_0000007", status="terminal", probe=opening, win=True)
    return dict(group="boss2", index=7, baseline=arm, pimc=dict(arm, probe=dict(opening, hp_out=8)),
                searches=1, switches=1, roots=[dict(fight=[3, 16, "Boss"], boss_stage="act3_boss2")])


def test_pair_validation_and_summary(tmp_path):
    target = probe.GROUPS["boss2"]
    row = paired()
    assert probe.validate_pair(row, 7, target)
    with pytest.raises(ValueError):
        probe.validate_pair(row, 8, target)
    for key in ("stage", "digest", "encounter", "floor", "hp_in"):
        bad = paired()
        bad["pimc"]["probe"][key] = None
        with pytest.raises(ValueError):
            probe.validate_pair(bad, 7, target)
    bad = paired()
    bad["roots"][0]["fight"][1] = 15
    with pytest.raises(ValueError):
        probe.validate_pair(bad, 7, target)
    dest = tmp_path / "pairs"
    dest.mkdir()
    (dest / "boss2-0007.json").write_text(json.dumps(row))
    summary = probe.summarize(tmp_path, ["boss2"], 3)["boss2"]
    assert summary["panel_exhausted"]
    assert summary["mean_paired_hp_delta"] == 3
    assert summary["reached"] == summary["searched"] == 1


def test_probe_resume_pins_settings_and_stops_at_panel_limit(tmp_path, monkeypatch):
    source = tmp_path / "checkpoint.npz"
    source.write_bytes(b"frozen model")
    folder = tmp_path / "run"
    folder.mkdir()
    calls = []

    class Worker:
        profile = SimpleNamespace(summary=lambda: {})

        def __init__(self, *args, lane_processes):
            pass

        def pair(self, index, *, share):
            calls.append(index)
            arm = dict(seed=f"TIME1129_EVAL_{index:07d}", probe=None, status="terminal", win=False)
            return dict(baseline=arm, pimc=arm, roots=[]), None

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "ppo_actor", SimpleNamespace(MAX_EPISODE=3000))
    monkeypatch.setattr(probe.pimc, "configure_runtime", lambda path, runtime: (13, None))
    monkeypatch.setattr(probe.pimc, "RUNTIME", None)
    monkeypatch.setattr(probe, "source_hash", lambda: "pinned")
    monkeypatch.setattr(probe, "yield_reason", lambda: None)
    monkeypatch.setattr(probe, "Worker", Worker)
    args = dict(folder=folder, checkpoint=source, targets=["boss2"], count=1, seeds=2, seed_start=9, runtime=None, gamma=1.0)
    report = probe.run(**args)
    assert report["boss2"]["panel_exhausted"]
    assert probe.run(**args) == report
    assert calls == [9, 10]
    with pytest.raises(ValueError, match="identity"):
        probe.run(**args, greedy=True)
    source.write_bytes(b"new")
    with pytest.raises(ValueError, match="Checkpoint"):
        probe.run(**args)
