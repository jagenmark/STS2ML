"""CPU regression tests for the independently selectable Schema 13 experiments."""

from types import SimpleNamespace

import numpy as np
import pytest

import rollout  # Load the pinned public deck feature kernels.
import numeric
import schema12_features as wire
import schema13_features as features
from policy_options import ACTIVE, OPTIONS, experiment_protocol
from schema10_features import ADDRESS, HEADER


@pytest.fixture(autouse=True)
def baseline(monkeypatch):
    for key in OPTIONS:
        monkeypatch.delenv("PUBLIC_" + key.upper(), raising=False)
        monkeypatch.delitem(ACTIVE, key, raising=False)


def action(kind, **args):
    return SimpleNamespace(kind=kind, args=args)


def encode(phase, actions, **fields):
    state = dict(decision=phase, player=dict(deck=[dict(id="CARD.NEUTRALIZE", type="Attack")],
                                            potions=[], potion_slots=[], relics=[]), **fields)
    return numeric.encode_fields(state, actions, schema=13)


def test_options_are_opt_in_and_checked(monkeypatch):
    assert experiment_protocol() == {}
    monkeypatch.setenv("PUBLIC_HAND_DAMAGE", "1")
    assert experiment_protocol() == {"hand_damage": True}
    monkeypatch.setenv("PUBLIC_MAP_CONTEXT", "true")
    with pytest.raises(ValueError, match="PUBLIC_MAP_CONTEXT"):
        experiment_protocol()
    monkeypatch.setenv("PUBLIC_MAP_CONTEXT", "0")
    monkeypatch.setenv("PUBLIC_ROUTE_OPTIONS", "1")
    with pytest.raises(ValueError, match="requires PUBLIC_MAP_CONTEXT"):
        experiment_protocol()


def test_reward_identity_and_history_survive_reindexing(monkeypatch):
    cards = [dict(id="CARD.NEUTRALIZE", type="Attack", index=0, cost=0),
             dict(id="CARD.SURVIVOR", type="Skill", index=1, cost=1)]
    actions = [action("select_card_reward", card_index=i) for i in range(2)] + [action("skip_card_reward")]
    _, default, prior, _ = encode("card_reward", actions, cards=cards)
    np.testing.assert_array_equal(prior, np.array([0, -.015, -.030], dtype=np.float32))
    monkeypatch.setitem(ACTIVE, "unordered_rewards", True)
    histories, outputs = [], []
    for reverse in (False, True):
        order = [dict(c, index=i) for i, c in enumerate(cards[::-1] if reverse else cards)]
        raw, docs, prior, _ = encode("card_reward", actions, cards=order)
        assert not prior.any()
        _, groups, _, board = features.decode(raw)
        offsets = np.cumsum([0, *groups])
        selected = {}
        for i in range(2):
            addr, _ = ADDRESS.unpack_from(docs[i])
            token = board[offsets[addr]]
            assert token["ids"][1] == features.MODEL_IDS[order[i]["id"]]
            assert token["fields"][wire.FIELD_INDEX["index"]] == 0
            selected[order[i]["id"]] = docs[i][ADDRESS.size:]
        outputs.append(selected)
        history = features.CommandHistory()
        history.observe(dict(decision="card_reward", cards=order), dict(
            action="select_card_reward", args={"card_index": int(reverse)}))
        histories.append(history.export())
    assert histories[0] == histories[1] and histories[0][0][1]["id"] == "CARD.NEUTRALIZE"
    assert outputs[0] == outputs[1]
    assert default[0][ADDRESS.size:] != outputs[0]["CARD.NEUTRALIZE"]
    assert [a.args.get("card_index") for a in actions] == [0, 1, None]


def test_priors_can_be_removed_separately(monkeypatch):
    # Use a minimal encoder stub to isolate the numerical priors.
    monkeypatch.setattr(features, "encode_board", lambda *args: (b"", []))
    acts = [action(k) for k in ("play_card", "use_potion", "end_turn")]
    def prior():
        return encode("combat_play", acts)[2]
    np.testing.assert_allclose(prior(), [1.2, -.165, -1.23])
    monkeypatch.setitem(ACTIVE, "no_type_prior", True)
    np.testing.assert_allclose(prior(), [0, -.015, -.030])
    monkeypatch.setitem(ACTIVE, "no_position_prior", True)
    assert not prior().any()
    monkeypatch.delitem(ACTIVE, "no_type_prior")
    np.testing.assert_allclose(prior(), [1.2, -.15, -1.2])


def test_combat_estimates_append_without_moving_references(monkeypatch):
    from test_end_turn_projection import state, enemy, attack, card, END, play
    from combat_observations import turn_token
    from end_turn_projection import Projection

    foe = dict(enemy(hp=6), id="MONSTER.AXEBOT")
    s = state([attack(can_play=True), card("DEFEND_SILENT", index=1, stats={"block": 5})], [foe])
    s["player"]["potion_slots"] = []
    acts = [play(0), play(index=1), END]
    raw, docs, priors, _ = numeric.encode_fields(s, acts, schema=13)
    _, groups, history, board = features.decode(raw)
    monkeypatch.setitem(ACTIVE, "hand_damage", True)
    monkeypatch.setitem(ACTIVE, "end_turn_projection", True)
    new, choices, other, _ = numeric.encode_fields(s, acts, schema=13)
    domain, count, _ = HEADER.unpack_from(new)
    assert domain == 1 and count == len(groups) + 2
    _, extended, log, tokens = features.decode(new)
    assert history.tobytes() == log.tobytes() and tokens[:len(board)].tobytes() == board.tobytes()
    assert sum(extended) == len(tokens)
    assert tokens[-2]["ids"][0] == features.ROLE_IDS["enemy_state"]
    assert tokens[-2]["fields"][wire.FIELD_INDEX["lethal"]] == pytest.approx(wire.base.transform(True))
    for old, added in zip(docs, choices, strict=True):
        assert added.startswith(old) and len(added) == len(old) + wire.RECORD.size
    assert turn_token(Projection(5, "unsupported")) != turn_token(Projection(5, "player_dead", final_hp=0))
    np.testing.assert_array_equal(priors, other)


def test_end_turn_fraction_preserves_grouping_and_immediate_preview(monkeypatch):
    from combat_observations import add_fraction
    from end_turn_projection import Projection
    from test_end_turn_projection import state, enemy, card, END, play

    s = state([card("DEFEND_SILENT", stats={"block": 5})], [dict(enemy(), id="MONSTER.AXEBOT")])
    s["player"]["potion_slots"] = []
    actions = [play(), END]
    original, docs, prior, _ = numeric.encode_fields(s, actions, schema=13)
    monkeypatch.setitem(ACTIVE, "turn_hp_fraction", True)
    raw, changed, new_prior, _ = numeric.encode_fields(s, actions, schema=13)
    assert raw == original
    np.testing.assert_array_equal(prior, new_prior)
    for doc, new, hp in zip(docs, changed, [35, 30], strict=True):
        assert len(new) == len(doc) and new[:ADDRESS.size] == doc[:ADDRESS.size]
        def values(data):
            return np.frombuffer(data[ADDRESS.size:], wire.DTYPE)[0]["fields"]
        allowed = [wire.FIELD_INDEX[k] for k in ("uncertain", "hp_fraction")]
        assert np.all(np.isin(np.flatnonzero(values(doc) != values(new)), allowed))
        assert values(new)[allowed[1]] == pytest.approx(wire.base.transform(hp / 50))
        assert add_fraction(doc, Projection(40, "unsupported"), 50) == doc
        dead = add_fraction(doc, Projection(40, "player_dead", final_hp=0), 50)
        assert values(dead)[allowed[1]] == 1
        with pytest.raises(ValueError, match="already carries"):
            add_fraction(dead, Projection(40, "player_dead", final_hp=0), 50)


def test_end_turn_modes_are_exclusive(monkeypatch):
    monkeypatch.setenv("PUBLIC_END_TURN_PROJECTION", "1")
    monkeypatch.setenv("PUBLIC_TURN_HP_FRACTION", "1")
    with pytest.raises(ValueError, match="one end-of-turn"):
        experiment_protocol()


@pytest.mark.parametrize("phase", ["event_choice", "bundle_select"])
def test_deck_attention_uses_enabled_roles_only(phase):
    if phase == "bundle_select":
        row = encode(phase, [action("select_bundle", bundle_index=i) for i in range(2)],
                     bundles=[dict(cards=[dict(id="CARD.SURVIVOR")]), dict(cards=[dict(id="CARD.NEUTRALIZE")])])
    else:
        row = encode(phase, [action("choose_option", option_index=i) for i in range(2)],
                     options=[dict(index=i, option_id=str(i)) for i in range(2)])
    plan = features.collate([row])[-1]
    assert bool(plan.any()) == (len(features.DECK_ROLES) == 8)
    assert not features.collate([(row[0], row[1][:1], row[2][:1])])[-1].any()
