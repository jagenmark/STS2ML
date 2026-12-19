"""Optional ARCH-15 paired v0.114 host gate. Builds in pytest's private scratch."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from schema14_actions import visit_actions
from schema14_sequencing import encode, vocabulary
from schema14_tensor import collate_public


# Both builds receive the same test-only opening. The actual actions, power
# decrements, local expiration and target effects run through the game.
_SETUP = """
        if (Environment.GetEnvironmentVariable("SEQ_FIXTURE") == "stack")
        {
            Environment.SetEnvironmentVariable("SEQ_FIXTURE", null);
            ModelDb.Power<FreeSkillPower>().ToMutable(0).ApplyInternal(player.Creature!, 2, true);
            ModelDb.Power<BurstPower>().ToMutable(0).ApplyInternal(player.Creature!, 1, true);
            var foe = aliveEnemiesForTargeting[0];
            foe.GainBlockInternal(12);
            ModelDb.Power<ArtifactPower>().ToMutable(0).ApplyInternal(foe, 2, true);
            pcs!.Hand.Cards.Single(c => c.Id.Entry == "BURST").EnergyCost.SetThisTurn(0, false);
        }
"""


@pytest.fixture(scope="module")
def hosts(tmp_path_factory):
    if not os.getenv("S14_SEQUENCE_SRC"):
        pytest.skip("Optional private v0.114 host sources not configured")
    root = tmp_path_factory.mktemp("sequence")
    src = Path(os.environ["S14_SEQUENCE_SRC"])
    lib = Path(os.environ["S14_SEQUENCE_LIB"])
    assert hashlib.sha256((lib / "sts2.dll").read_bytes()).hexdigest() == (
        "179030d0ea0026883465f6ab9dd6c3f2393871a7e96592ea6d9ec0b505ed40f0")
    for folder in ("Sts2Headless", "GodotStubs"):
        shutil.copytree(src / folder, root / "src" / folder,
                        ignore=shutil.ignore_patterns("bin", "obj"))
    (root / "lib").mkdir()
    for dll in lib.glob("*.dll"):
        shutil.copyfile(dll, root / "lib" / dll.name)
    shutil.copytree(os.environ["S14_SEQUENCE_LOC"], root / "localization_eng")
    project = root / "src/Sts2Headless"
    simulator = project / "RunSimulator.cs"
    source = simulator.read_text(encoding="utf-8-sig")
    anchor = "        var hand = pcs?.Hand?.Cards?.Select((c, i) =>"
    assert source.count(anchor) == 1
    source = source.replace(anchor, _SETUP + anchor)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("STS2_", "PUBLIC_"))}
    env.update(STS2_LIB=str(root / "lib"), STS2_GAME_DIR=str(root), STS2_OBSERVATION_SCHEMA="12",
               APPDATA=str(root), LOCALAPPDATA=str(root), HOME=str(root))
    outputs = []
    for enabled in (False, True):
        if enabled:
            preview = Path(__file__).parent / "patch-v0114/OfflineSequencing.cs"
            shutil.copyfile(preview, project / preview.name)
            anchor = "AddPublicCardDetails(c, cardInfo);"
            assert source.count(anchor) == 1
            source = source.replace(anchor, anchor + "\n            AddSequencePreview(c, cardInfo, aliveEnemiesForTargeting);")
        simulator.write_text(source, encoding="utf-8")
        subprocess.run(["dotnet", "build", str(project), "-v:q", "-p:UseSharedCompilation=false"],
                       cwd=root, env=env, timeout=90, check=True)
        out = project / "bin" / ("preview" if enabled else "baseline") / "net9.0"
        shutil.copytree(project / "bin/Debug/net9.0", out)
        outputs.append(out / "Sts2Headless.dll")
    return root, env, outputs


def _trace(hosts, commands, fixture=""):
    root, env, outputs = hosts
    start = [dict(cmd="start_run", character="Silent", ascension=10, seed="SEQTEST"),
             dict(cmd="set_player", deck=["POUNCE", "BURST", "EXPOSE", "BACKFLIP", "PREPARED",
                                          "BLADE_DANCE", "WRAITH_FORM"]),
             dict(cmd="enter_room", type="combat")]
    inputs = "\n".join(map(json.dumps, start + commands)) + "\n"
    traces = []
    for dll in outputs:
        result = subprocess.run(["dotnet", str(dll)], cwd=root, env=dict(env, SEQ_FIXTURE=fixture),
                                input=inputs, capture_output=True, text=True, timeout=25, check=True)
        rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        assert [x["type"] for x in rows[:3]] == ["ready", "decision", "ok"]
        assert len(rows) == 4 + len(commands)
        assert all(x.get("decision") == "combat_play" for x in rows[3:]), rows[-1]
        traces.append(rows[3:])
    baseline, preview = traces
    clean = deepcopy(preview)
    for state in clean:
        for card in state["hand"]:
            card.pop("sequence", None)
    assert baseline == clean
    for state in preview:
        actions = []
        visit_actions(state, lambda kind, args, *refs, **kw: actions.append(
            SimpleNamespace(kind=kind, args=args)), potion_extension=True)
        public, menu = encode(state, actions)
        collate_public([(public, menu)], vocabulary()[0])
        hand = {row["id"]: row for row in public["records"] if row["role"] == "hand"}
        plays = {public["records"][ref[0]]["id"]: row
                 for row, ref in zip(menu["records"], menu["refs"]) if row["kind"] == "play_card"}
        yield state, hand, plays


def _play(index, **args):
    return dict(cmd="action", action="play_card", args=dict(card_index=index, **args))


def _amount(powers, name):
    return sum(p["amount"] for p in powers or () if p["id"] == "POWER." + name + "_POWER")


def test_pounce_burst_expose(hosts):
    start, free, repeat, end = _trace(hosts, [_play(3, target_index=0), _play(0), _play(4, target_index=0)])
    assert start[1]["CARD.POUNCE"]["grants_free_skill"] == 1
    burst = free[1]["CARD.BURST"]
    assert (burst["cost"], burst["cost_without_free"], burst["free_charges"]) == (0, 1, 1)
    assert burst["affordable_skill_followups"] == 4
    assert repeat[0]["energy"] == free[0]["energy"] == 1
    assert repeat[1]["CARD.BACKFLIP"]["cost"] == 1
    assert repeat[2]["CARD.EXPOSE"]["play_count"] == 2
    assert _amount(end[0]["enemies"][0]["powers"], "VULNERABLE") == 4
    assert not end[0]["player_powers"]


def test_zero_cost_consumes_and_replay_strips_artifact(hosts):
    start, end = _trace(hosts, [_play(6, target_index=0)], "stack")
    expose = start[1]["CARD.EXPOSE"]
    assert (expose["free_charges"], expose["cost_without_free"], expose["consumes_free"]) == (2, 0, 1)
    assert start[1]["CARD.BURST"]["cost_without_free"] == 0
    assert start[1]["CARD.BLADE_DANCE"]["cost_without_free"] == 1
    preview = start[2]["CARD.EXPOSE"]
    assert (preview["block_removed"], preview["artifact_removed"], preview["vulnerable_applied"]) == (12, 2, 4)
    enemy = end[0]["enemies"][0]
    assert enemy["block"] == _amount(enemy["powers"], "ARTIFACT") == 0
    assert _amount(enemy["powers"], "VULNERABLE") == 4
    assert not end[0]["player_powers"]


def test_burst_and_local_discount_expire_free_skill_survives(hosts):
    start, end = _trace(hosts, [dict(cmd="action", action="end_turn", args={})], "stack")
    assert start[1]["CARD.BURST"]["cost_without_free"] == 0
    assert end[0]["round"] == 2
    assert _amount(end[0]["player_powers"], "BURST") == 0
    assert _amount(end[0]["player_powers"], "FREE_SKILL") == 2
    assert end[1]["CARD.BURST"]["cost_without_free"] == 1


def test_replay_sidecar_and_frozen_panel(hosts):
    from schema14_collect import Collector
    from schema14_env import Lane
    from schema14_sequence_lane import SequenceLane

    pounce = _play(3, target_index=0)
    traces = [
        list(_trace(hosts, [pounce, _play(0), _play(4, target_index=0)])),
        list(_trace(hosts, [_play(6, target_index=0)], "stack")),
        list(_trace(hosts, [dict(cmd="action", action="end_turn", args={})], "stack"))[-1:],
        list(_trace(hosts, [pounce, _play(5, target_index=0)]))[-1:],
        list(_trace(hosts, [_play(4)]))[-1:],
    ]
    panel = [row[0] for trace in traces for row in trace]
    assert len({json.dumps(x, sort_keys=True) for x in panel}) == 9
    vocab, _ = vocabulary()
    for reply in panel:
        raw = deepcopy(reply)
        for card in raw["hand"]:
            card.pop("sequence", None)
        source = Lane(SimpleNamespace(reset=lambda seed: raw))
        lane = SequenceLane(SimpleNamespace(reset=lambda seed: reply))
        collector = Collector(lane, lane=0, seed=3, vocab=vocab, manifest="offline")
        collector._reset()
        frame = source.reset("S14_TRAIN_3_0_0")
        assert source.snapshot() == lane.snapshot()
        obs, _, _ = collector._observe()
        state = dict(frame.state, hand=reply["hand"])
        public, menu = encode(state, frame.actions)
        assert obs.public == dict(public, mode=1)
        assert obs.actions == menu
    if destination := os.getenv("S14_SEQUENCE_PANEL"):
        with Path(destination).open("x", encoding="utf8") as file:
            json.dump(panel, file, allow_nan=False)
