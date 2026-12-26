import numpy as np
import pytest
import torch

import pre_fight_model
from pre_fight_model import FightModel, _fit_inputs, _forecast_inputs, forecast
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


def _stacked(model, features, ids):
    return torch.stack([model.inputs(features, i) for i in ids])


@pytest.mark.parametrize("features", [
    {},
    {"hp": 0.3, "max_hp": 0.7, "unknown": 10},
    {"hp": 0.5, "max_hp": 1, "enemy:A": 4, "enemy:B": -0.5},
])
def test_forecast_matches_stacked_inputs(monkeypatch, features):
    model = FightModel(["hp", "max_hp", "enemy:A", "enemy:B", "unused"]).eval()
    odds = {"B": 0.25, "unknown": 0.25, "A": 0.5, "ignored": 0}
    ids = ["B", "unknown", "A"]
    assert torch.equal(_forecast_inputs(model, features, ids), _stacked(model, features, ids))
    result = forecast(model, features, odds)
    monkeypatch.setattr(pre_fight_model, "_forecast_inputs", _stacked)
    assert result == forecast(model, features, odds)
    assert result["known_encounter_mass"] == 0.75
    assert list(result["encounters"]) == ids


@pytest.mark.parametrize("odds", [{"A": 0}, {"A": 1, "B": -0.1}, {"A": 0.8}])
def test_forecast_rejects_invalid_odds_before_encoding(odds):
    with pytest.raises(ValueError, match="Invalid encounter distribution"):
        forecast(None, None, odds)


@pytest.mark.parametrize("value", ["0.5", None, np.float32(0.5), 2**80, 1e40])
def test_forecast_keeps_torch_assignment_errors(value):
    model = FightModel(["hp", "max_hp"])
    features = {"hp": value}
    with pytest.raises((TypeError, ValueError, RuntimeError)) as original:
        model.inputs(features, "A")
    with pytest.raises(type(original.value)) as actual:
        forecast(model, features, {"A": 1})
    assert str(actual.value) == str(original.value)


def test_forecast_inputs_respect_torch_defaults():
    model = FightModel(["hp", "max_hp"])
    features = {"hp": 0.1}
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        batch = _forecast_inputs(model, features, ["A"])
        assert batch.dtype == torch.float64
        assert torch.equal(batch, _stacked(model, features, ["A"]))
    finally:
        torch.set_default_dtype(original)
    with torch.device("meta"):
        assert _forecast_inputs(model, features, ["A"]).device.type == "meta"


def test_forecast_inputs_honor_custom_encoding():
    class Custom(FightModel):
        def inputs(self, features, encounter):
            return torch.tensor([2.0])

    model = Custom(["hp"])
    assert _forecast_inputs(model, {}, ["A"]).item() == 2
    model = FightModel(["hp"])
    model.inputs = lambda features, encounter: torch.tensor([3.0])
    assert _forecast_inputs(model, {}, ["A"]).item() == 3


def test_duplicate_names_keep_torch_index_error():
    model = FightModel(["hp", "hp", "max_hp"])
    with pytest.raises(IndexError, match="dimension 0"):
        forecast(model, {"max_hp": 1}, {"A": 1})
    with pytest.raises(IndexError, match="dimension 0"):
        _fit_inputs(model, [{"features": {"max_hp": 1}}], False)


@pytest.mark.parametrize("use_id", [False, True, None])
def test_fit_inputs_match_stacked_bytes(monkeypatch, use_id):
    features = map_features(dict(
        context=dict(act=1, floor=8, act_name="Overgrowth"),
        player=dict(hp=31, max_hp=70, gold=135, deck=[dict(id="CARD.A", upgrades=1)] * 3,
                    relics=[], potions=[dict(id="POTION.A")])), "Elite")
    model = FightModel(["hp", "max_hp", "gold", "CARD.A+", "POTION.A", "enemy:A", "enemy:None", "unused"])
    rows = [
        dict(features={**features, "enemy:A": 4, "enemy:None": -0.5}, encounter="A", odds={"A": 1}),
        dict(features={"hp": 1}, encounter="A", odds={}),
        dict(features={}, encounter="unknown", odds=None),
        dict(features={"hp": -0.0, "enemy:A": 2}, encounter="unknown", odds={"A": 1}),
    ]
    if use_id is None:
        rows = [r for r in rows if r["odds"]]
        expected = torch.stack([model.inputs(r["features"]) for r in rows])
    else:
        expected = torch.stack([model.inputs(r["features"], r["encounter"] if use_id else None) for r in rows])
    monkeypatch.setattr(torch, "stack", lambda *_: pytest.fail("unexpected fallback"))
    actual = _fit_inputs(model, rows, use_id)
    assert actual.is_contiguous() and actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.numpy().tobytes() == expected.numpy().tobytes()


@pytest.mark.parametrize("value", ["0.5", None, np.float32(0.5), 2**80, 1e40])
def test_fit_inputs_keep_torch_assignment_errors(value):
    model = FightModel(["hp"])
    rows = [{"features": {}}, {"features": {"hp": value}}]
    with pytest.raises((TypeError, ValueError, RuntimeError)) as original:
        model.inputs(rows[1]["features"], None)
    with pytest.raises(type(original.value)) as actual:
        _fit_inputs(model, rows, False)
    assert str(actual.value) == str(original.value)


def test_fit_inputs_respect_torch_defaults():
    model = FightModel(["hp"])
    rows = [{"features": {"hp": 0.1}}]
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        batch = _fit_inputs(model, rows, False)
        assert batch.dtype == torch.float64 and batch.item() == 0.1
    finally:
        torch.set_default_dtype(original)
    with torch.device("meta"):
        assert _fit_inputs(model, rows).device.type == "meta"


def test_fit_inputs_fall_back_for_unusual_values_and_weights(monkeypatch):
    model = FightModel(["hp", "enemy:7"])
    monkeypatch.setattr(torch, "from_numpy", lambda *_: pytest.fail("unexpected fast path"))
    for features, encounter in [({"hp": torch.tensor(0.5)}, "7"), ({"hp": 1}, 7), ({"unseen": None}, "7")]:
        rows = [dict(features=features, encounter=encounter)]
        assert torch.equal(_fit_inputs(model, rows, True), model.inputs(features, encounter)[None])
    model.double()
    assert _fit_inputs(model, [{"features": {"hp": 1}}], False).dtype == torch.float32


def test_fit_inputs_preserve_encoder_arguments():
    model = FightModel(["hp"])
    calls = []

    def encode(features, *args):
        calls.append(args)
        return torch.tensor([1.0])

    model.inputs = encode
    rows = [dict(features={}, encounter="A")]
    _fit_inputs(model, rows, True)
    _fit_inputs(model, rows, False)
    _fit_inputs(model, rows)
    assert calls == [("A",), (None,), ()]
