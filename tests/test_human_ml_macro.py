"""Unit tests for Human-ML Macro Models (DAG Router, Campfire, Smith, Strike-remove)."""

from __future__ import annotations

from sts2rl.human_ml_macro import (
    DEFAULT_MACRO_MODEL_PATH,
    HumanMLMacroModel,
    build_map_from_live_rows,
    compute_dag_lookahead,
    deck_proportion_stats,
    remove_priority_v71,
)
from sts2rl.run_policy import IDENTITY


def _dummy_deck():
    return [
        {"id": "CARD.STRIKE_SILENT", "type": "Attack", "cost": 1, "upgrades": 0, "index": 0},
        {"id": "CARD.STRIKE_SILENT", "type": "Attack", "cost": 1, "upgrades": 0, "index": 1},
        {"id": "CARD.DEFEND_SILENT", "type": "Skill", "cost": 1, "upgrades": 0, "index": 2},
        {"id": "CARD.DEFEND_SILENT", "type": "Skill", "cost": 1, "upgrades": 0, "index": 3},
        {"id": "CARD.NEUTRALIZE", "type": "Attack", "cost": 0, "upgrades": 0, "index": 4},
        {"id": "CARD.FOOTWORK", "type": "Power", "cost": 1, "upgrades": 0, "index": 5},
        {"id": "CARD.WELL_LAID_PLANS", "type": "Power", "cost": 1, "upgrades": 0, "index": 6},
        {"id": "CARD.AFTERIMAGE", "type": "Power", "cost": 1, "upgrades": 0, "index": 7},
        {"id": "CARD.SUCKER_PUNCH", "type": "Attack", "cost": 1, "upgrades": 0, "index": 8},
        {"id": "CARD.DEADLY_POISON", "type": "Skill", "cost": 1, "upgrades": 0, "index": 9},
        {"id": "CARD.BLADE_DANCE", "type": "Skill", "cost": 1, "upgrades": 0, "index": 10},
        {"id": "CARD.CLUMSY", "type": "Curse", "cost": -1, "upgrades": 0, "index": 11},
    ]


def test_remove_priority_v71_orders_curse_strike_defend():
    deck = _dummy_deck()

    def grade(c):
        return 6.5 if "STRIKE" in c["id"] else 5.0 if "DEFEND" in c["id"] else 10.0
    curse = next(c for c in deck if c["type"] == "Curse")
    strike = next(c for c in deck if "STRIKE_SILENT" in c["id"])
    defend = next(c for c in deck if "DEFEND_SILENT" in c["id"])
    footwork = next(c for c in deck if "FOOTWORK" in c["id"])

    s_curse = remove_priority_v71(curse, deck, grade, act=2)
    s_strike = remove_priority_v71(strike, deck, grade, act=2)
    s_defend = remove_priority_v71(defend, deck, grade, act=2)
    s_fw = remove_priority_v71(footwork, deck, grade, act=2)

    assert s_curse > s_strike > s_defend > s_fw


def test_dag_lookahead_and_macro_model_inference():
    assert DEFAULT_MACRO_MODEL_PATH.exists()
    model = HumanMLMacroModel.load(DEFAULT_MACRO_MODEL_PATH)

    rows = [
        [
            {"row": 1, "col": 0, "type": "Elite", "children": [{"row": 2, "col": 0}]},
            {"row": 1, "col": 2, "type": "RestSite", "children": [{"row": 2, "col": 2}]},
        ],
        [
            {"row": 2, "col": 0, "type": "RestSite", "children": [{"row": 3, "col": 1}]},
            {"row": 2, "col": 2, "type": "Monster", "children": [{"row": 3, "col": 1}]},
        ],
        [
            {"row": 3, "col": 1, "type": "Boss", "children": []},
        ],
    ]
    g = build_map_from_live_rows(rows)
    dp = compute_dag_lookahead(g)
    assert dp[(1, 0)]["max_e"] == 1.0
    assert dp[(1, 0)]["rest_after_e"] == 1.0
    assert dp[(1, 2)]["max_e"] == 0.0

    deck = _dummy_deck()
    # Low HP route should prefer RestSite over Elite
    low_hp_state = {
        "runtime_identity": IDENTITY,
        "decision": "map_select",
        "context": {"act": 2, "floor": 8},
        "player": {"hp": 14, "max_hp": 66, "gold": 100, "potions": [], "relics": [{}] * 8, "deck": deck},
        "choices": [{"row": 1, "col": 0, "type": "Elite"}, {"row": 1, "col": 2, "type": "RestSite"}],
    }
    act_low = model.choose_route(low_hp_state, rows, elite_caution=0.6)
    assert (act_low.args["row"], act_low.args["col"]) == (1, 2)

    # Full HP route should strongly prefer Elite over RestSite
    full_hp_state = {
        **low_hp_state,
        "player": {**low_hp_state["player"], "hp": 64},
    }
    act_full = model.choose_route(full_hp_state, rows, elite_caution=0.6)
    assert (act_full.args["row"], act_full.args["col"]) == (1, 0)

    # Campfire probability monotonically increases with HP
    c_low = {
        "runtime_identity": IDENTITY,
        "decision": "rest_site",
        "context": {"act": 1, "floor": 10},
        "player": {"hp": 16, "max_hp": 66, "potions": [], "relics": [{}]*4, "deck": deck},
        "options": [{"index": 0, "option_id": "HEAL"}, {"index": 1, "option_id": "SMITH"}],
    }
    c_hi = {**c_low, "player": {**c_low["player"], "hp": 50}}
    assert model.smith_probability(c_low) < 0.5 < model.smith_probability(c_hi)

    # Smith model must rank Well-Laid Plans / Footwork / Afterimage well above Strike & Defend
    dstats = deck_proportion_stats(deck)
    sc = {
        c["id"].split(".")[-1]: model.score_smith_card(
            c, act=2, floor=8, deck=deck, deck_stats=dstats, fallback_gain=0.0
        )
        for c in deck
        if c["type"] != "Curse"
    }
    assert sc["WELL_LAID_PLANS"] > sc["STRIKE_SILENT"]
    assert sc["FOOTWORK"] > sc["DEADLY_POISON"]
    assert sc["AFTERIMAGE"] > sc["SUCKER_PUNCH"]
