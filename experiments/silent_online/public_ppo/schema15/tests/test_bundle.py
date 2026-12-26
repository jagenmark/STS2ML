"""Selector resolution in the generated selection sidecar."""

import json

import pytest

from .. import bundle, manifest


@pytest.fixture
def selectors(tmp_path, monkeypatch):
    rules = {
        "selectors": {
            "first": ["Zap", "Missing", "DualWield"],
            "second": ["Zap", "Dual_Wield", "Snap"],
        }
    }
    (tmp_path / "rules.json").write_text(json.dumps(rules))
    (tmp_path / "SelectionSidecar.cs").write_text("/*PLAYERS*/\n/*CALLERS*/")
    monkeypatch.setattr(bundle, "HERE", tmp_path)
    monkeypatch.setattr(
        manifest,
        "IDENTITIES",
        {"CARD.ZAP", "CARD.DUAL_WIELD", "POWER.SNAP", "CARD.UN_USED", "RELIC.UNUSED"},
    )


def test_source_preserves_order_aliases_and_hooks(selectors):
    assert bundle.source() == (
        '"DualWield", "Dual_Wield", "Zap"\n'
        '            "DualWield" => "CARD.DUAL_WIELD",\n'
        '            "Dual_Wield" => "CARD.DUAL_WIELD",\n'
        '            "Missing" => "HOOK.Missing",\n'
        '            "Snap" => "POWER.SNAP",\n'
        '            "Zap" => "CARD.ZAP",'
    )


def test_source_rechecks_only_requested_collisions(selectors):
    bundle.source()
    manifest.IDENTITIES.update({"RELIC.DUALWIELD", "POWER.ZAP"})
    with pytest.raises(ValueError, match="^Ambiguous source DualWield$"):
        bundle.source()
