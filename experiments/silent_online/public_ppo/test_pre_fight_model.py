import pytest
import torch

from pre_fight_model import FightModel, forecast
from pre_fight_probe import map_features


def test_forecast_conditions_hp_on_survival():
    class FixedModel:
        index = {"enemy:A": 0, "enemy:B": 1}

        def inputs(self, features, encounter):
            return torch.tensor(self.index["enemy:" + encounter])

        def __call__(self, x):
            return torch.logit(torch.tensor([0.75, 0.25])[x]), torch.tensor([10., 50.])[x]

    model = FixedModel()
    assert forecast(model, {}, None) is None
    result = forecast(model, {}, {"A": 0.5, "B": 0.5})
    assert result["death_probability"] == pytest.approx(0.5)
    assert result["survivor_hp"] == pytest.approx(40)


def test_features_only_use_predecision_inventory_and_context():
    state = dict(context=dict(act=1, floor=8, act_name="Overgrowth"),
                 player=dict(hp=30, max_hp=70, gold=135, deck=[dict(id="CARD.A", upgrades=1)] * 2,
                             relics=[], potions=[dict(id="POTION.A")]))
    x = map_features(state, "Elite")
    assert x["CARD.A+"] == 2 and x["POTION.A"] == 1
    assert map_features(dict(state, encounter_id="SECRET", seed=10), "Elite") == x
    model = FightModel(sorted(x))
    assert torch.equal(model.inputs(x, "unseen"), model.inputs(x))
