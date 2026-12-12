"""Light, offline ARCH-10 regression checks. Use the environment in docs/mechanic_audit.md."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

import mechanic_audit as audit
from mechanic_audit_fixtures import combat, enemy, pairs, power
from mechanic_audit_intents import encode_with_intents
import numeric
from schema10_features import ADDRESS
from schema12_effects import Effects
import schema13_features as schema


GOLD = json.loads(Path(__file__).with_name("mechanic_audit_report.json").read_bytes())
pytestmark = pytest.mark.skipif(numeric.SCHEMA != 13 or schema.ID_VERSION != 3,
                                reason="Select the v0.114 vocabulary and Schema 13 before importing the audit")


@pytest.fixture(scope="module")
def legal():
    if not audit.strategy_cases.SOURCE.is_dir():
        pytest.skip("ARCH-10 requires the certified Python helpers on this workstation")
    return audit.setup()


def signature(result):
    board, docs, prior, _ = result
    return board, tuple(docs), prior.tobytes()


def test_vocabulary_probes_each_id_separately():
    assert audit.vocabulary() == GOLD["id_only_records"]
    assert sum(audit.vocabulary().values()) == len(set(schema.MODEL_IDS.values())) == 1735
    with pytest.raises(ValueError, match="absent"):
        schema.record("hand", {"id": "CARD.UNKNOWN_MECHANIC_AUDIT"})


def test_controlled_pairs_match_the_report(legal):
    actual = audit.probes(legal)
    assert actual == GOLD["constructed_pairs"]
    assert {name for name, row in actual.items() if row["collision"]} == {
        "weak_rounding", "area_kill_owner", "unplayable_damage", "reviving_identity",
        "event_prose", "deck_enchantment", "upgrade_stat_identity",
    }
    assert actual["targeted_damage"]["changed_actions"] == [1, 2]
    assert actual["event_variable"]["action_channels"] == ["sketch"]
    assert "poison_lethal" in actual["poison_lethal"]["action_channels"]
    assert "delta_block" in actual["upgrade_delta"]["board_channels"]
    assert audit.enchantment_collisions() == GOLD["equal_deck_enchantment_records"]


def test_same_display_can_hide_a_difference_that_malaise_recovers(legal):
    for name in ("weak_rounding", "malaise_projection"):
        left, right = dict(pairs())[name]
        results = []
        projections = []
        for board in (left, right):
            actions = legal(board)
            assert board["enemies"][0]["intents"][0]["damage"] == 9
            assert int(board["enemies"][0]["intents"][0]["base_damage"] * .75) == 9
            results.append(numeric.encode(board, actions))
            projections.append(Effects(board).action("play_card", numeric.candidate_fields(board, actions[0])))
        if name == "weak_rounding":
            assert signature(results[0]) == signature(results[1])
        else:
            assert audit.differences(*results) == (False, [0])
            assert [out["incoming_damage"] for out in projections] == [9, 8]
            assert [out["player_hp_after"] for out in projections] == [47, 48]


def test_area_collision_changes_which_target_takes_lethal_damage(legal):
    victims, inputs = [], []
    for board in dict(pairs())["area_kill_owner"]:
        damage = board["hand"][1]["damage_by_target"]
        victims.append([r["target_index"] for r in damage
                        if r["damage"] >= board["enemies"][r["target_index"]]["hp"]])
        actions = legal(board)
        assert actions[1].args == {"card_index": 1}
        inputs.append(signature(numeric.encode(board, actions)))
    assert victims == [[0], [1]]
    assert inputs[0] == inputs[1]


def test_prototype_is_opt_in_and_keeps_all_baseline_bytes(legal):
    for _, pair in pairs():
        for board in pair:
            original = deepcopy(board)
            actions = legal(board)
            baseline = signature(numeric.encode(board, actions))
            off, disabled = encode_with_intents(board, actions)
            on, side = encode_with_intents(board, actions, enabled=True)
            assert board == original
            assert signature(off) == signature(on) == baseline and disabled is None
            rows = schema.decode(on[0])[3]
            assert side.shape == (len(rows), 2) and side.dtype == np.float32
            assert not side[rows["ids"][:, 0] != schema.ROLE_IDS["intent"]].any()


def test_nested_combat_skips_reviving_owners_and_distinguishes_zero_from_missing(legal):
    board = combat(enemies=[
        enemy(0, intents=[dict(type="Buff"), dict(type="Attack", damage=0, base_damage=0)]),
        enemy(-1, 0, is_reviving=True, intents=[dict(type="Attack", damage=7, base_damage=7)]),
        enemy(1, intents=[dict(type="Attack", damage=1), dict(type="Attack", damage=9, base_damage=13)]),
    ])
    prompt = deepcopy(dict(pairs())["enchant_prompt"][0])
    prompt["combat_state"] = board
    encoded, side = encode_with_intents(prompt, legal(prompt), enabled=True)
    mask = schema.decode(encoded[0])[3]["ids"][:, 0] == schema.ROLE_IDS["intent"]
    assert side[mask].tolist() == [[0, 0], [1, 0], [0, 0], [1, 13]]


@pytest.mark.parametrize("value", [True, float("inf"), "13", None])
def test_bad_public_base_fails_closed(legal, value):
    board = combat()
    actions = legal(board)
    board["enemies"][0]["intents"][0]["base_damage"] = value
    with pytest.raises(ValueError, match="base damage"):
        encode_with_intents(board, actions, enabled=True)


def test_private_and_invisible_information_stays_out(legal):
    board = combat()
    actions = legal(board)
    original, side = encode_with_intents(board, actions, enabled=True)
    board["player_powers"].append(dict(power("THORNS", 12), visible=False))
    observed, changed = encode_with_intents(board, actions, enabled=True)
    assert signature(original) == signature(observed)
    np.testing.assert_array_equal(side, changed)
    with pytest.raises(ValueError, match="Unreviewed"):
        encode_with_intents(dict(board, future_reward="private"), actions, enabled=True)


def test_unexpected_visible_owner_and_duplicate_enemy_fail(legal):
    board = dict(pairs())["targeted_damage"][0]
    actions = legal(board)
    rows = schema.decode(numeric.encode(board, actions)[0])[3]
    audit.check_public_ids(board, rows)
    board["enemies"].reverse()
    with pytest.raises(ValueError, match="enemy owner sequence"):
        audit.check_public_ids(board, rows)
    board["enemies"][0]["index"] = board["enemies"][1]["index"]
    with pytest.raises(ValueError, match="Ambiguous enemy indices"):
        encode_with_intents(board, [actions[-1]], enabled=True)


def test_public_powers_observed_without_claiming_an_unexported_timer(legal):
    sample = combat()
    a = legal(sample)
    sample["player_powers"] = [power("STRENGTH", 2)]
    first = numeric.encode(sample, a)
    sample["player_powers"][0]["display_amount"] = 3
    change = audit.compare(first, numeric.encode(sample, a))
    assert change["board_channels"] == ["display_amount"]
    assert not change["changed_actions"]


def test_binding_checker_rejects_readdressed_target_and_duplicate_cards(legal):
    board = dict(pairs())["targeted_damage"][0]
    board["enemies"][1]["id"] = board["enemies"][0]["id"]
    actions = legal(board)
    encoded = numeric.encode(board, actions)
    audit.check_bindings(board, actions, encoded)
    docs = encoded[1]
    card, _ = ADDRESS.unpack_from(docs[1])
    _, wrong = ADDRESS.unpack_from(docs[2])
    docs[1] = ADDRESS.pack(card, wrong) + docs[1][ADDRESS.size:]
    with pytest.raises(ValueError, match="index binding"):
        audit.check_bindings(board, actions, encoded)
    board["hand"].append(deepcopy(board["hand"][0]))
    with pytest.raises(ValueError, match="invalid entity binding"):
        numeric.encode(board, actions)


def test_wrong_archive_is_rejected_before_loading(tmp_path, monkeypatch):
    path = tmp_path / "mechanic_audit_wrong.pkl"
    path.write_bytes(b"not an archive")
    monkeypatch.setattr(audit, "ARCHIVE", path)
    with pytest.raises(ValueError, match="SHA-256"):
        next(audit.frames())


@pytest.mark.skipif(not audit.ARCHIVE.is_file(), reason="Local v16916 public trajectory required")
def test_complete_archived_trace_and_unknowns(legal):
    actual = audit.census()
    assert actual == GOLD["archive"]
    assert sum(actual["actions_checked"].values()) == 3099
    assert sum(actual["decisions_by_phase"].values()) == 500
    assert actual["multi_choice_combat"]["weak_pairs_separated"] == 5
    models = dict(audit.model_inventory(actual))
    assert set(models) == set(schema.MODEL_IDS)
    assert models["CARD.DEFEND_SILENT"]["candidate_rows"] > 0
    assert models["CARD.DEFEND_SILENT"]["dynamics"] == "sampled"
    assert models["MONSTER.UNKNOWN"]["dynamics"] == "unknown"
    assert not models["MONSTER.UNKNOWN"]["decisions"]
