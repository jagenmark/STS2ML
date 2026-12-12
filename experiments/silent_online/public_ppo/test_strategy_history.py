"""Light controls for the historical ARCH-08 analysis. No weights or local archives required."""

from copy import deepcopy
import json

import numpy as np
import pytest

from strategy_history import EVIDENCE, METRICS, compact, compare_fixed, identities, natural_changes, skip_summary, VERSIONS


def test_published_identities():
    hashes, archive = identities()
    assert tuple(hashes) == VERSIONS
    assert len(set(hashes.values())) == len(VERSIONS)
    assert all(len(s) == 64 for s in (*hashes.values(), archive))


def test_published_history_reconciles():
    report = json.loads((EVIDENCE / "strategy-history-v21618.json").read_bytes())
    hashes, archive = identities()
    assert {int(v): h for v, h in report["sha256"].items()} == hashes
    assert report["policy_options"] == {"commit_smith": True}
    assert report["prior_scales"] == [1, 1]
    assert tuple(report["cell_columns"]) == METRICS
    panel = report["natural"]
    assert panel["archive_sha256"] == archive
    assert panel["max_ema_value_error"] < 1e-5
    assert panel["selected"] + sum(panel["skipped"].values()) == 256
    assert len(report["fixed"]) == 16
    for model in report["fixed"].values():
        assert model["route"]["base"] == model["route"]["x"]
        for case in model.values():
            for row in case.values():
                assert row[METRICS.index("row_order_error")] <= 1e-5
                assert row[0] == pytest.approx(np.log(row[1] / row[2]), abs=1e-6)
    for mode in ("raw", "ema"):
        groups = report["comparisons"]["19903-21618/" + mode]["natural"]
        early = panel["endpoint_controls"]["acts12"]
        drafts = [groups["act1/skip"], groups["act2/skip"]]
        assert sum(d["n"] for d in drafts) == early["n"]
        for version, key in (("v19903", "p_before"), ("v21618", "p_after")):
            mean = sum(d[key] * d["n"] for d in drafts) / early["n"]
            assert mean == pytest.approx(early["models"][version + "/" + mode]["skip"])


def test_natural_menus_and_denominators():
    rows = [
        (1, "card_reward", ["CARD.FINISHER", "other", "skip"], None, None, "a"),
        (1, "card_reward", ["other", "skip"], None, None, "a"),
        (3, "map_select", ["1,1:Shop", "1,2:Elite", "1,3:Shop"], None, None, "b"),
        (3, "map_select", ["1,1:Shop", "1,2:Monster"], None, None, "c"),
    ]
    first = [(np.array(x), 2.) for x in ([.7, .1, .2], [.4, .6], [.2, .7, .1], [.8, .2])]
    next_ = [(np.array(x), 1.) for x in ([.2, .3, .5], [.3, .7], [.3, .5, .2], [.8, .2])]
    result = natural_changes(rows, first, next_)
    skip = result["act1/skip"]
    assert (skip["n"], skip["seeds"], skip["changed"]) == (2, 1, 1)
    assert skip["p_before"] == pytest.approx(.4)
    assert skip["tv"] == pytest.approx(.3)
    assert skip["value_delta"] == -1
    assert result["CARD.FINISHER"]["p_after"] == pytest.approx(.2)
    assert result["shop_with_elite"]["n"] == 1
    assert result["shop_with_elite"]["p_after"] == pytest.approx(.5)
    assert "p_after" not in result["act3/map"]
    with pytest.raises(ValueError):
        natural_changes(rows, first[:-1], next_)


def test_later_minus_earlier_interaction():
    a = {"draft": {k: [0.] * len(METRICS) for k in ("base", "x", "y", "xy")}}
    b = deepcopy(a)
    for k, amount in zip(b["draft"], (1., 3., 2., 6.), strict=True):
        b["draft"][k][METRICS.index("policy_margin")] = amount
    assert compare_fixed(a, b)["draft"]["policy_margin"] == dict(base=1., x=2., y=1., interaction=2.)
    assert compact({"f": [1. / 3, 1e-10]}) == {"f": [.333333333, 1e-10]}


def test_skip_controls_align_by_identity_and_exclude_maps():
    rows = [(1, "map_select", [], None, None, "a"),
            (2, "card_reward", ["card", "skip"], None, None, "a"),
            (3, "card_reward", ["skip", "other"], None, None, "a")]
    a, b = np.array([.6, .4]), np.array([.2, .8])
    panel = skip_summary(rows, {"model": ([(None, 0), (a, 0), (b, 0)], {1: (b, a), 2: (b, b)})})
    assert panel["all"]["n"] == 2 and panel["all"]["seeds"] == 1
    assert panel["all"]["models"]["model"]["skip"] == pytest.approx(.3)
    assert panel["acts12"]["models"]["model"] == pytest.approx(
        dict(skip=.4, no_prior_skip=.8, rotated_no_prior_skip=.4,
             prior_top_changes=1, rotation_top_changes=1, rotation_tv=.4))
