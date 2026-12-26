from copy import deepcopy
from hashlib import sha256
from itertools import product
import random

import numpy as np
import pytest

import schema14_audit_draws as draws
import schema14_boss_report as br
import schema14_phase3_audit as phase3

EXPECTED_SHA256 = "d09bd4eec6cca5c4ef933dd8bc459388e4d89117a6617cc9a6a0b9a62d43b5e8"


def test_fixed_draws_match_every_python_choice_and_preserve_boss_cache():
    indices = draws.fixed_draws(np)
    assert indices.shape == (10000, 192) and indices.dtype == np.int16
    assert sha256(indices).hexdigest() == EXPECTED_SHA256
    rng = random.Random(28832)
    for row in indices:
        assert row.tolist() == rng.choices(range(192), k=192)

    br.resamples.cache_clear()
    try:
        cached = br.resamples(192)
        assert np.array_equal(cached, indices)
        cached.fill(0)
        assert br.resamples(192) is cached
        assert phase3.bootstrap_sums([1] + [0] * 191) == sorted((indices == 0).sum(axis=1).tolist())
    finally:
        br.resamples.cache_clear()


def test_unverified_indices_fall_back_in_both_audits(monkeypatch):
    monkeypatch.setattr(draws, "DRAW_SHA256", "0" * 64)
    assert draws.fixed_draws(np) is None
    br.resamples.cache_clear()
    try:
        indices = br.resamples(192)
        assert sha256(indices).hexdigest() == EXPECTED_SHA256
        diff = [-1, 0, 1] * 64
        assert phase3.bootstrap_sums(diff) == sorted(np.asarray(diff, dtype=np.int8)[indices].sum(axis=1).tolist())
    finally:
        br.resamples.cache_clear()


def test_incompatible_generator_rejects_fast_path(monkeypatch):
    def unsupported(seed):
        raise ValueError("unavailable generator")

    monkeypatch.setattr(np.random, "RandomState", unsupported)
    assert draws.fixed_draws(np) is None


def test_other_panel_sizes_keep_python_sampling():
    rng = random.Random(28832)
    for row in br.resamples(7):
        assert row.tolist() == rng.choices(range(7), k=7)
    with pytest.raises(TypeError):
        br.resamples(192.0)


def test_costly_fight_uses_net_hp_and_combat_entries():
    first = dict(hp=75, exit_hp=50, potions=1, next_hp=50, next_belt=0)
    second = dict(hp=52, belt=1, potions=0)
    winner = dict(receipt=dict(win=True), fights=[first, second])
    loser = dict(receipt=dict(win=False), fights=[first | dict(exit_hp=47), second | dict(hp=49, belt=0)])
    early = dict(receipt=dict(win=False), fights=[first])
    data = br.shared_resources([(winner, loser), (early, winner)])
    assert br.cost(winner) == 25
    assert data["base"]["n"] == data["switch"]["n"] == data["flips"] == 1
    assert data["base"]["belt_changed"] == data["base"]["hp_changed"] == 1
    assert data["winner_spent_less_hp"] == data["winner_healthier"] == data["winner_more_potions"] == 1
    assert br.changes([(early, winner), (winner, loser)]) == dict(
        n=2, gained=1, lost=1, first_saved=1, new_first_deaths=0)


def test_paired_difference_and_exact_sparse_bounds():
    estimate = br.paired([1] * 26 + [-1] * 27 + [0] * 139)
    assert (estimate["gained"], estimate["lost"], estimate["net"]) == (26, 27, -1)
    assert estimate["ci95_pp"] == [-7.812, 6.771]
    assert br.paired([0] * 192)["ci95_pp"] == [-2.256, 2.256]
    assert br.paired([0, 0, 1])["ci95_pp"] == [-v for v in reversed(br.paired([0, 0, -1])["ci95_pp"])]
    with pytest.raises(ValueError):
        br.paired([2, -1])


@pytest.mark.parametrize("rule,expected", [
    (lambda x: x[0] == "B", [6, 0, 0]),
    (lambda x: x[1] == "A", [0, -6, 0]),
    (lambda x: x[1:] == "BB", [0, 3, 3]),
    (lambda x: x[0] == "A" or x[2] == "B", [-3, 0, 3]),
    (lambda x: x == "BBB", [2, 2, 2])])
def test_contributions_include_interactions(rule, expected):
    scores = {"".join(arm): int(rule("".join(arm))) for arm in product("AB", repeat=3)}
    assert br.role_sixths(scores) == expected


def fixture():
    fight = dict(hp=56, max_hp=70, belt=0, inventory=[], deck_size=28, proof="q"*64, slot=1, start=6, steps=4)
    rows = {a: dict(fights=[fight.copy()], final=a[1]) for a in br.ARMS if a[0] == "A"}
    split = dict(arms=list(rows), proof="q"*64, at=6, slot=1, choices=dict(A=[0], B=[1]))
    return dict(rows=rows, splits=[split])


def test_tree_rejects_missing_split_mismatched_opening_and_different_leaf():
    valid = fixture()
    br.check_tree(valid, "A")
    with pytest.raises(ValueError, match="Unexplained"):
        br.check_tree(valid | dict(splits=[]), "A")
    changed = deepcopy(valid)
    changed["rows"]["AAA"]["fights"][0]["hp"] = 55
    with pytest.raises(ValueError, match="Mismatched"):
        br.check_tree(changed, "A")
    valid["rows"]["AAB"]["final"] = "B"
    with pytest.raises(ValueError, match="Unexplained"):
        br.check_tree(valid, "A")


def test_unknown_or_unplayed_results_cannot_be_counted_as_wins():
    rows = [dict(receipt=dict(win=w, step_limit=c), fights=[{}]*k)
            for w, c, k in [(False, False, 0), (False, True, 0), (False, False, 1), (False, False, 2), (True, False, 2)]]
    assert br.tally(rows) == dict(n=5, early=1, cap=1, first_deaths=1, second_deaths=1, first=3, second=2, wins=1)
    with pytest.raises(ValueError, match="Missing"):
        br.analyze([{"index": 0}] * 192, "test")
