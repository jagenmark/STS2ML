"""Small offline CPU controls for ARCH-08. No production checkpoint or game process."""

from copy import deepcopy
from io import BytesIO
import json
from types import SimpleNamespace

import numpy as np
import pytest

import strategy_cases as fixtures
import strategy_probe as probe


def test_interaction_and_regression_flags():
    assert probe.effects(dict(base=1, x=4, y=3, xy=5)) == dict(x=3, y=2, interaction=-1)
    cell = dict(top="a", no_prior_top="b", macro_value=2, policy_p=[.6, .4], no_prior_p=[.4, .6])
    old = dict(test=dict(effects=dict(learned_margin=dict(x=.4)), cells=dict(base=cell)))
    new = deepcopy(old)
    new["test"]["effects"]["learned_margin"]["x"] = -.1
    new["test"]["cells"]["base"].update(top="b", policy_p=[.4, .6])
    change = probe.compare(old, new)["test"]
    assert change["learned_sign_reversals"] == ["x"]
    assert change["effect_changes"]["learned_margin"]["x"] == pytest.approx(-.5)
    assert change["cells"]["base"]["top_changed"]
    assert change["cells"]["base"]["policy_p_tv"] == pytest.approx(.2)
    assert change["cells"]["base"]["no_prior_p_tv"] == 0


def test_wrong_archive_rejected(tmp_path):
    fake = tmp_path / "short.json"
    fake.write_bytes(b"[]")
    with pytest.raises(ValueError, match="Wrong archive slice"):
        fixtures.sources(fake)


@pytest.fixture
def local(monkeypatch):
    if not fixtures.ARCHIVE.is_file() or not fixtures.SOURCE.is_dir():
        pytest.skip("Needs the local v16916 public archive and certified Python export")
    import numeric
    from policy_options import ACTIVE
    from settings import PATCH_RUNTIME

    if numeric.SCHEMA != 13 or PATCH_RUNTIME is None or ACTIVE != {"commit_smith": True}:
        pytest.skip("Use the documented offline ARCH-08 environment")
    monkeypatch.syspath_prepend(str(fixtures.SOURCE))
    return fixtures.sources()


def test_reference_digests_and_bindings(local):
    reference = json.loads((fixtures.REPO / "docs/evidence/strategy-encoding-v1.json").read_bytes())
    actual = json.loads(json.dumps(probe.report([], ()), allow_nan=False))
    assert actual["cases"] == reference["cases"]
    assert actual["models"] == actual["comparisons"] == {}
    assert {s["act"] for s in actual["cases"].values()} == {1, 2, 3}
    assert [len(set(s["input_sha256"].values())) for s in actual["cases"].values()] == [4, 4, 4, 1]


def test_interventions_hold_other_inputs_fixed(local):
    for case in fixtures.cases(local):
        base = case.states["base"]
        for key, cell in case.states.items():
            restored = deepcopy(cell)
            if case.name == "route":
                assert fixtures.fights(cell) == ([0, 2] if key == "base" else [1, 2])
                restored["map_rows"] = base["map_rows"]
            elif case.name == "approach":
                restored["player"]["potions"][0] = base["player"]["potions"][0]
                restored["context"]["second_boss_id"] = base["context"]["second_boss_id"]
            else:
                p = restored["player"]
                assert p["schema12_end_combat_hp"] == pytest.approx(p["hp"] / p["max_hp"])
                for field in ("hp", "schema12_end_combat_hp"):
                    p[field] = base["player"][field]
                index = 5 if case.name == "finisher" else 0
                p["deck"][index] = base["player"]["deck"][index]
            assert restored == base


def test_reject_broken_and_changed_menus(local):
    case = fixtures.cases(local)[0]
    cards = case.states["x"]["cards"]
    cards[0]["index"] = 1
    with pytest.raises(ValueError, match="indices"):
        probe.prepare(case)
    cards[0]["index"] = 0
    cards[0]["cost"] += 1
    with pytest.raises(ValueError, match="Menu or binding"):
        probe.prepare(case)
    state = local["approach"]
    state["player"]["potion_slots"].reverse()
    with pytest.raises(ValueError, match="slot map"):
        fixtures.encode(state)


def test_tiny_checkpoint_modes_and_priors(local):
    import schema13_model as model

    # An untrained one-layer network exercises the real NumPy path entirely in memory.
    weights = model.initialize(427, width=128, heads=4, layers=1)
    weights["deck_out"][:] = .15
    ema = {f"ema__{k}": weights[k] for k in model.shapes(128, 1)}
    ema["ema__policy_out"] = -weights["policy_out"]

    def memory_checkpoint(position):
        buffer = BytesIO()
        np.savez(buffer, **weights, **ema, ema_steps=1, action_prior_scales=[position, 1.])
        return SimpleNamespace(open=lambda mode: BytesIO(buffer.getvalue()))

    report = probe.report([("first", memory_checkpoint(1.)), ("next", memory_checkpoint(0.))], ("raw", "ema"))
    assert report["models"]["first/raw"]["scores"] != report["models"]["first/ema"]["scores"]
    for mode in ("raw", "ema"):
        change = report["comparisons"][f"next/{mode}"]
        assert change["baseline"] == f"first/{mode}"
        before = report["models"][f"first/{mode}"]["scores"]["finisher"]
        after = report["models"][f"next/{mode}"]["scores"]["finisher"]
        assert abs(before["effects"]["direct_deck_margin"]["interaction"]) < 1e-5
        assert before["cells"]["base"]["prior"][-1] == pytest.approx(-.045)
        assert after["cells"]["base"]["prior"] == [0.] * 4
        assert "index_tv" in after["cells"]["base"]
        drift = change["changes"]["finisher"]["cells"]["base"]
        assert drift["no_prior_p_tv"] == drift["macro_value_delta"] == 0
        assert drift["policy_p_tv"] > 0
    json.dumps(report, allow_nan=False)
