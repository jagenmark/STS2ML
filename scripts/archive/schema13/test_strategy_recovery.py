"""ARCH-08 controls that need only NumPy, pytest and committed files."""

import json

import numpy as np
import pytest

import strategy_recovery as audit
import strategy_recovery_inputs as inputs


def test_controls_keep_candidate_multiplicity_and_filter_forced_types():
    row = dict(phase="map_select", kinds=["select_map_node"]*3, labels=["Elite", "Monster", "Elite"])
    metrics = dict(audit.eligible_groups(row))
    assert metrics["route_Elite"] == [0, 2]
    assert metrics["elite_with_monster"] == [0, 2]
    assert not list(audit.eligible_groups(dict(row, labels=["Elite"]*3)))


def test_removal_is_a_separate_action_and_not_a_product():
    row = dict(phase="shop", kinds=["buy_potion", "buy_card", "leave_room", "remove_card", "discard_potion"])
    metrics = dict(audit.eligible_groups(row))
    assert metrics["buy_any"] == [0, 1]
    assert metrics["remove_card"] == [3]
    assert metrics["buy_potion_and_card/buy_card"] == [1]
    assert "buy_any" not in dict(audit.eligible_groups(dict(phase="shop", kinds=["leave_room", "remove_card"])))


def test_pool_physical_copies_only_after_softmax():
    row = dict(ordinal=1, act=1, hp=44, maximum=70,
               labels=["CARD.STRIKE_SILENT", "CARD.STRIKE_SILENT", "CARD.DEFEND_SILENT", "cancel"])
    p = audit.softmax(np.zeros((4, 4)))
    result = audit.target_summary(row, p, {"policy": [0, 1, 2, 3]}, audit.MAIN)
    assert result["counts"] == [2, 1, 1, 0]
    np.testing.assert_array_equal(result["probability"]["policy"][0], [.5, .25, .25, 0.])


def test_rotation_preserves_item_attributes_and_never_scrambles_player_potions():
    offers = [dict(index=0, id="A", cost=5), dict(index=1, id="B", cost=3)]
    shop = dict(decision="shop", cards=offers, potions=offers, relics=[], player={"potions": offers})
    changed = inputs.presentation(shop)
    assert changed["potions"] == [dict(index=0, id="B", cost=3), dict(index=1, id="A", cost=5)]
    assert changed["player"]["potions"] == offers
    assert shop["cards"][0]["id"] == "A"
    with pytest.raises(ValueError):
        inputs.presentation(dict(shop, cards=[offers[1]]))
    assert inputs.presentation(dict(decision="map_select", choices=[1, 2]))["choices"] == [2, 1]


def test_duplicate_controls_and_health_boundaries():
    row = dict(seed="x", act=1, floor=8, phase="shop", hp=10, maximum=60, source=1)
    rows = [row, dict(row, hp=20, source=2), dict(row, hp=40, act=2), dict(row, phase="card_reward")]
    assert audit.first_sites(rows).tolist() == [True, False, True, True]
    masks = audit.slices(rows)
    assert masks["low"].tolist() == [True, False, False, True]
    assert masks["middle"].tolist() == [False, True, False, False]
    assert masks["high"].tolist() == [False, False, True, False]


def test_seed_resampling_keeps_clusters_and_weights_each_menu_once():
    draws = np.array([[2, 0], [1, 1], [0, 2]])
    got = audit.intervals(np.array([[.2], [.4], [.9]]), np.array([0, 0, 1]), draws)
    np.testing.assert_allclose(got[:, 0], [.3, .5, .9])
    with pytest.raises(ValueError, match="Empty resampled cell"):
        audit.intervals(np.array([[.1]]), np.array([1]), draws)


def test_bootstrap_uses_common_family_and_seeds():
    x = np.array([[.7, .3, .6, .6], [.5, .3, .4, .4]])
    groups = {k: (np.array([0, 1]), x) for k in audit.PRIMARY}
    half, bands = audit.bands(groups, [0, 1])
    assert half == pytest.approx(.1)
    for k in audit.PRIMARY:
        np.testing.assert_allclose(bands[k], [[-.4, -.2], [.1, .3], [.1, .3]])


def test_gate_rejects_marginal_or_directionally_unstable_results():
    d = audit.difference(np.array([.50, .40, .49, .47]))
    assert audit.qualifies(d, .05, [d], 20)
    assert not audit.qualifies(d, .07, [d], 20)
    assert not audit.qualifies(d, .05, [d, -d], 20)
    assert not audit.qualifies(d, .05, [d], 19)
    assert not audit.qualifies(np.array([.1, -.02, -.09]), .01, [-d], 25)
    assert not audit.qualifies(np.array([.1, -.1, .2]), .01, [], 25)


def test_small_shifts_and_wrong_direction_are_not_menu_reversals():
    x = np.array([[.7, .3, .6, .6], [.2, .5, .4, .1], [.7, .4, .42, .6], [.5, .7, .8, .3]])
    result = audit.reversals(x)
    assert (result["down_up_up"], result["up_down_down"]) == (1, 1)


def test_card_ranking_and_skip_are_separate():
    row = dict(kinds=["select_card_reward", "select_card_reward", "skip_card_reward"])
    p = np.array([[.2, .1, .7], [.1, .2, .7], [.6, .3, .1], [.1, .7, .2]])
    assert audit.card_changes([(row, p)], dict(policy=[0, 1, 2, 3])) == [
        dict(different_best_card=1), dict(from_skip=1, different_best_card=1), dict(from_skip=1)]


def test_archived_primary_rows_and_controls():
    r = json.loads(audit.REFERENCE_REPORT.read_bytes())
    assert audit.check_public(r) == ["route_Elite"]
    assert sum(m["n"] for m in r["movement"].values()) == 779
    assert r["controls"]["unique"] + sum(r["controls"]["duplicates"].values()) + sum(
        r["controls"]["forced"].values()) == 1024
    old = r["earlier_exploratory"]["controls"]
    assert (old["unique"] + sum(old["overlap_removed"].values())
            + sum(old["duplicates"].values()) + sum(old["forced"].values())) == 1536
    assert r["controls"]["reversal_max"] < 1e-5 and old["reversal_max"] < 1e-5
    assert max(r["controls"]["value_errors"].values()) < 1e-5
    for m in r["removal_cases"]:
        np.testing.assert_allclose(np.sum(m["probability"]["policy"], axis=1), 1)
        assert len(m["timeline"]) == len(r["timeline_names"])
    for m in r["movement"].values():
        assert m["stable_return"] == len(m["stable_cases"]) <= m["both_return"]
        for case in m["stable_cases"]:
            top = case["top"]
            assert top[0] != top[1] and top[0] == top[2] == top[3]
            assert np.argmax(case["policy"], axis=1).tolist() == top
    r["paired"]["samples"]["early_skip"][0][-1][0] = 2.
    with pytest.raises(ValueError, match="Bad probabilities"):
        audit.check_public(r)
