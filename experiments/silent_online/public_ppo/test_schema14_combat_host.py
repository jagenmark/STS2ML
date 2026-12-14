"""Combat host acceptance. Real serial engine probes require explicit opt-in."""
from copy import deepcopy
import os

import pytest

from schema14_env import (_Fast18b, _RUNTIME, _COMBAT_RUNTIME, _public,
                          legal_actions, Lane)
from schema14_enemy_audit import check_menu, paired_menu
from schema14_private import build_private_vocab
from schema14_vocab import build_public_vocab


def test_discard_requires_explicit_grant_and_binds_occupied_slot():
    state = paired_menu("MONSTER.TEST_SUBJECT")
    p = state["player"]
    p["potion_slots"] = [0, -1, 1]
    p["potions"].append(dict(id="POTION.FIRE_POTION", index=1, can_use=False, target_type="AnyEnemy"))
    old = legal_actions(state)
    assert all(a.kind != "discard_potion" for a in old)
    p["potions"][0]["can_discard"] = False
    p["potions"][1]["can_discard"] = True
    menu = legal_actions(state)
    assert menu[:-1] == old
    assert menu[-1].kind == "discard_potion" and menu[-1].args == {"potion_index": 1}
    check_menu(state, menu, build_public_vocab())


def test_discard_replay_and_incompatible_menus():
    from test_schema14_env import Host, fight
    start, after = fight(), fight()
    potion = dict(id="POTION.FIRE_POTION", index=0, can_use=False, can_discard=True)
    start["player"]["potions"] = [potion]
    lane = Lane(Host(start, after))
    action = lane.reset("DISCARD").actions[-1]
    assert action.kind == "discard_potion"
    frame = lane.step(action)
    snap = lane.snapshot()
    assert Lane(Host(start, after)).restore(snap) == frame
    legacy = deepcopy(start)
    del legacy["player"]["potions"][0]["can_discard"]
    with pytest.raises(ValueError, match="Divergent replay prefix"):
        Lane(Host(legacy, after)).restore(snap)


def trace(folder, encounter, candidate, *, discard=False):
    from schema14_main import guard
    guard()
    host = _Fast18b(folder, combat_v2=candidate)
    try:
        host.reset("S14_AUDIT_01")
        host.request(dict(cmd="set_player", deck=["STRIKE_SILENT"] * 12,
                          potions=["FIRE_POTION", "FIRE_POTION"]))
        frame = host.request(dict(cmd="enter_room", type="combat", encounter=encounter))
        steps = []
        if discard:
            steps = ["discard_potion", "use_potion"]
        elif encounter != "THE_ARCHITECT_EVENT_ENCOUNTER":
            steps = ["end_turn", "use_potion"]
            if encounter == "THE_OBSCURA_NORMAL":
                steps.append("play_card")
            steps.append("end_turn")
        results = []
        vocab = build_public_vocab()
        for kind in steps + [None]:
            guard()
            assert frame["decision"] == "combat_play"
            state = _public(frame)
            actions = legal_actions(state)
            if candidate:
                check_menu(state, actions, vocab)
            results.append((state, actions))
            if kind:
                a = next(a for a in actions if a.kind == kind and not a.args.get("target_index"))
                frame = host.step(a.command())
        return results
    finally:
        host.close()


live = pytest.mark.skipif(os.environ.get("S14_TEST_COMBAT_HOST") != "1", reason="Explicit private host test")


@live
@pytest.mark.parametrize("encounter,add", [("FOGMOG_NORMAL", "MONSTER.EYE_WITH_TEETH"),
                                          ("THE_OBSCURA_NORMAL", "MONSTER.PARAFRIGHT")])
def test_illusion(tmp_path, encounter, add):
    previous = trace(tmp_path, encounter, False)
    candidate = trace(tmp_path, encounter, True)
    dead = candidate[-2][0]["enemies"][0]
    assert dead["id"] == add and dead["hp"] == 0 and dead["is_reviving"]
    assert not dead["targetable"] and dead["index"] < 0 and dead["intents"] == [{"type": "Heal"}]
    revived = candidate[-1][0]["enemies"][0]
    assert revived["id"] == add and revived["hp"] == revived["max_hp"] > 0
    for (old, commands), (now, new) in zip(previous, candidate, strict=True):
        assert tuple(a for a in new if a.kind != "discard_potion") == commands
        stripped = deepcopy(now)
        stripped["enemies"] = [e for e in stripped["enemies"] if not e["is_reviving"]]
        for potion in stripped["player"]["potions"]:
            assert potion.pop("can_discard") is True
        assert stripped == old


@live
def test_architect(tmp_path):
    encounter = "THE_ARCHITECT_EVENT_ENCOUNTER"
    old = trace(tmp_path, encounter, False)[0][0]
    new = trace(tmp_path, encounter, True)[0][0]
    assert old["enemies"][0]["intents"] == [{"type": "Hidden"}]
    assert new["enemies"][0]["intents"] is None


@live
def test_full_belt(tmp_path):
    assert build_private_vocab(_COMBAT_RUNTIME, combat_v2=True) == build_private_vocab(_RUNTIME)
    start, after, used = trace(tmp_path, "FOGMOG_NORMAL", True, discard=True)
    assert [len(frame["player"]["potions"]) for frame, _ in (start, after, used)] == [2, 1, 0]
    assert after[0]["player"]["potion_slots"][:2] == [-1, 0]
    assert start[0]["enemies"] == after[0]["enemies"]
    assert used[0]["enemies"][0]["hp"] < after[0]["enemies"][0]["hp"]


def test_host_manifest_requires_matching_protocol(tmp_path):
    import json
    from schema14_main import MANIFEST, COMBAT_MANIFEST, published_contract
    for identity in (MANIFEST, COMBAT_MANIFEST):
        (tmp_path / "protocol.json").write_text(json.dumps(dict(schema=14, manifest=identity)))
        assert published_contract(tmp_path, dict(manifest=identity)) == identity
        for wrong in {MANIFEST, COMBAT_MANIFEST, "unknown"} - {identity}:
            with pytest.raises(ValueError):
                published_contract(tmp_path, dict(manifest=wrong))


def test_migration_rejects_reordered_choices_or_changed_hp():
    from dataclasses import replace
    from schema14_combat_migrate import verify_pair
    from schema14_env import Frame
    state = paired_menu("MONSTER.TEST_SUBJECT")
    before = Frame(state, legal_actions(state), 0.0, False, False, False, 2)
    candidate = deepcopy(state)
    candidate["player"]["potions"][0]["can_discard"] = True
    after = replace(before, state=candidate, actions=legal_actions(candidate))
    verify_pair(before, after)
    with pytest.raises(ValueError):
        verify_pair(before, replace(after, actions=after.actions[::-1]))
    candidate["player"]["hp"] -= 1
    with pytest.raises(ValueError):
        verify_pair(before, after)
