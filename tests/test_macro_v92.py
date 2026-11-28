import json

import numpy as np
import pytest

from sts2rl.deck_policy import DeckPolicy
from sts2rl.deployed_controller import DeployedController
from sts2rl.draft_v92 import unsupported_bubble
from sts2rl.human_ml_macro import (
    DEFAULT_MACRO_MODEL_PATH,
    HumanMLMacroModel,
    deck_proportion_stats,
)
from sts2rl.native import legal_actions
from sts2rl.run_bundle import freeze_bundle
from sts2rl.run_policy import IDENTITY, RunPolicy, RunWeights
from sts2rl.strategy import StrategyModel


MERCHANT = {
    "reserve": 1.0,
    "permanent": 1.1,
    "marginal_removal": False,
    "gold_curve": True,
    "potion_capacity": True,
    "shop_fixes_v4": True,
    "shop_potions_v73": True,
}


def card(name, *, index=0, ctype="Skill", **fields):
    return {"id": f"CARD.{name}", "index": index, "type": ctype, **fields}


def shop(deck, cost, *, act=1):
    return {
        "runtime_identity": IDENTITY,
        "decision": "shop",
        "context": {"act": act, "floor": 5},
        "player": {"hp": 60, "max_hp": 70, "gold": cost, "deck": deck, "potions": [], "relics": []},
        "cards": [],
        "relics": [],
        "potions": [],
        "card_removal_cost": cost,
        "card_removal_available": True,
    }


def test_bubble_reward_cap_and_act1_no_skip(monkeypatch):
    ranks = [3.0, 1.0, 0.0]
    monkeypatch.setattr("sts2rl.strategy.strategy_arms", lambda state, *_args, **_kwargs: [
        (a, score, {}) for a, score in zip(legal_actions(state), ranks, strict=True)
    ])
    deck = [card("STRIKE_SILENT", ctype="Attack"), card("BUBBLE_BUBBLE")]
    bubble = card("BUBBLE_BUBBLE")
    reward = {**shop(deck, 75), "decision": "card_reward", "can_skip": True,
              "cards": [bubble, card("BACKFLIP", index=1)]}
    base = StrategyModel({}, ["card"])
    off = StrategyModel({}, ["card"], macro_bubble_only_v92=False)
    on = StrategyModel({}, ["card"], macro_bubble_only_v92=True)
    assert off.choose(reward, None) == base.choose(reward, None)
    assert base.choose(reward, None).args == {"card_index": 0}
    assert on.choose(reward, None).args == {"card_index": 1}
    event = {**reward, "from_event": True}
    assert on.choose(event, None) == base.choose(event, None)
    assert unsupported_bubble(bubble, reward["player"])
    for support in ({"deck": [*deck, card("POISONED_STAB")]}, {"relics": [{"name": "Twisted Funnel"}]}):
        supported = {**reward, "player": {**reward["player"], **support}}
        assert on.choose(supported, None) == base.choose(supported, None)
    ranks[1] = -1.0
    assert on.choose(reward, None).args == {"card_index": 0}
    act2 = {**reward, "context": {"act": 2, "floor": 5}}
    assert on.choose(act2, None).kind == "skip_card_reward"


def test_bubble_cap_reaches_merchant_and_bundle(monkeypatch):
    data = {"version": 1, "runtime_identity": IDENTITY, "merchant": MERCHANT, "trap_cleanup_v65": True}
    off = DeckPolicy.from_data(data)
    on = DeckPolicy.from_data(data, macro_bubble_only_v92=True)
    monkeypatch.setattr(DeckPolicy, "grade", lambda _self, c, *_: 20 if c["index"] == 0 else 10)
    bubble = card("BUBBLE_BUBBLE", cost=75, is_stocked=True)
    alternate = card("BACKFLIP", index=1, cost=75, is_stocked=True)
    state = {**shop([], 75), "card_removal_available": False, "cards": [bubble, alternate]}
    base = RunPolicy(RunWeights())
    assert off.choose(state, base).args == {"card_index": 0}
    assert on.choose(state, base).args == {"card_index": 1}
    state["player"]["deck"].append(card("SNAKEBITE"))
    assert on.choose(state, base) == off.choose(state, base)

    monkeypatch.setattr(RunPolicy, "card_value", lambda self, c, **kwargs: 30 if c["index"] == 0 else 25)
    bundle = {**state, "decision": "bundle_select", "bundles": [{"cards": [bubble]}, {"cards": [alternate]}]}
    bundle["player"] = {**state["player"], "deck": []}
    assert off.choose(bundle, base).args == {"bundle_index": 0}
    assert on.choose(bundle, base).args == {"bundle_index": 1}


def test_smith_uses_the_act_specific_median_only_for_oov():
    model = HumanMLMacroModel.load(DEFAULT_MACRO_MODEL_PATH)
    in_vocab = card("AFTERIMAGE")
    oov = card("V92_UNKNOWN")
    deck = [in_vocab, oov]
    kwargs = {"floor": 6, "deck": deck, "deck_stats": deck_proportion_stats(deck), "fallback_gain": 3.5}
    for act in (1, 2, 3):
        median = np.median(model.smith_card_bias + model.smith_card_act[:, act - 1])
        off = model.score_smith_card(oov, act=act, **kwargs)
        assert model.score_smith_card(oov, act=act, macro_smith_oov_v92=False, **kwargs).hex() == off.hex()
        assert model.score_smith_card(oov, act=act, macro_smith_oov_v92=True, **kwargs) - off == pytest.approx(median)
        assert model.score_smith_card(in_vocab, act=act, macro_smith_oov_v92=True, **kwargs).hex() == (
            model.score_smith_card(in_vocab, act=act, **kwargs).hex()
        )


@pytest.mark.parametrize("flag", (None, "macro_bubble_only_v92", "macro_smith_oov_v92"))
def test_bundle_roundtrip_keeps_flags_independent(tmp_path, flag):
    weights = tmp_path / "weights.json"
    weights.write_text(json.dumps(RunWeights().checkpoint()), encoding="utf-8")
    deck_model = tmp_path / "deck.json"
    deck_model.write_text(json.dumps({"version": 1, "runtime_identity": IDENTITY}), encoding="utf-8")
    strategy_model = tmp_path / "strategy.json"
    StrategyModel({}, ["card"]).save(strategy_model)
    args = {"roles": ["candidate"], "weights": weights, "deck_model": deck_model, "strategy_model": strategy_model}
    if flag:
        args[flag] = True
    policy = freeze_bundle({"args": args}, tmp_path / "bundle")
    deployed = DeployedController.from_bundle(policy)
    assert deployed.deck_model.macro_bubble_only_v92 is (flag == "macro_bubble_only_v92")
    assert deployed.strategy.macro_bubble_only_v92 is (flag == "macro_bubble_only_v92")
    assert deployed.deck_model.macro_smith_oov_v92 is (flag == "macro_smith_oov_v92")
