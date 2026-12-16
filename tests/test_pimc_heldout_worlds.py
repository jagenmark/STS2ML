import pytest

from scripts.archive.pimc.pimc_heldout_worlds import Trial, adaptive, extra_check, summarize, trial


def test_veto_scores_only_the_two_worlds_not_used_to_choose():
    # One fold vetoes on both negative worlds. The two unused worlds are positive.
    t = Trial("a", 1, .2, .0, False, (-1., -1., 1., 1.))
    assert extra_check(t, .005) == pytest.approx(-1 / 6)
    with pytest.raises(ValueError):
        extra_check(Trial("a", 1, .2, .0, False), .005)


def test_random_control_pays_for_exactly_as_many_confirmation_pairs():
    trials = [Trial("a", 1, .2, -1., False, (-1.,) * 4),
              Trial("a", 1, .2, 1., True, (1.,) * 4),
              Trial("a", 1, .001, -1., False, (-1.,) * 4)]
    rows = adaptive(trials, .005)
    assert rows["eligible"] == 2 and rows["rechecked"] == 1
    assert rows["unstable"]["mean"] == pytest.approx(1/3)
    assert rows["matched_random"]["mean"] == pytest.approx(1/6)
    assert rows["difference"]["ci95"] == pytest.approx([1/6, 1/6])
    assert adaptive(trials[2:], .005)["difference"]["mean"] == 0


def evidence():
    return dict(baseline=9, rounds=[
        dict(candidates=[5, 2, 9], extra_turns=0, world_indices=[0, 1],
             paired_deltas={"2": [.1, .1], "5": [.1, .5]}),
        dict(candidates=[5, 2, 9], extra_turns=0, world_indices=[2, 3, 4, 5],
             paired_deltas={"5": [-.1, -.2, -.3, -.4], "2": [1., 1., 1., 1.]}),
    ])


def test_heldout_winner_cannot_change_selection():
    e = evidence()
    e.update(choice=2, switch_gate={"challenger": 2}, confidence={"reason": "abstain"})
    e["rounds"].append(dict(extra_turns=1, paired_deltas={"5": [100.]}))
    selected = trial("a", e)
    assert selected.challenger == 5
    assert selected.screen == pytest.approx(.3)
    assert selected.heldout == pytest.approx(-.25)
    assert not selected.stable  # Tie after dropping the second world.


def test_order_breaks_screen_ties_and_stability_requires_beating_baseline():
    e = evidence()
    e["rounds"][0]["paired_deltas"]["5"] = [.15, .05]
    assert trial("a", e).challenger == 5
    e["rounds"][0]["paired_deltas"] = {"5": [-.01, .5], "2": [-.02, .1]}
    assert not trial("a", e).stable
    e["rounds"][0]["paired_deltas"]["5"] = [.01, .5]
    assert trial("a", e).stable


def test_missing_or_contaminated_holdout_fails_loudly():
    e = evidence()
    for change in (dict(world_indices=[0, 1, 2, 3]), dict(extra_turns=1), dict(paired_deltas={})):
        e = evidence()
        e["rounds"][1].update(change)
        with pytest.raises(ValueError):
            trial("a", e)


def test_cluster_bootstrap_and_no_switch_denominators():
    result = summarize([Trial("a", 1, .5, -.25, True), Trial("a", 1, .25, .75, False),
                        Trial("a", 1, 0., 0., False)], .005)
    assert result["seeds"] == 1
    rules = result["rules"]
    assert rules["all"]["reversal_rate"]["mean"] == .5
    assert rules["positive"]["heldout"]["ci95"] == [.25, .25]
    assert rules["positive"]["heldout_per_root"]["mean"] == pytest.approx(.5 / 3)
    assert rules["stable_margin"]["accepted"] == 1
    assert rules["stable_margin"]["heldout"]["mean"] == -.25
    empty = summarize([Trial("a", 1, 0., 0., False)], .005)["rules"]
    assert empty["positive"]["optimism"] is None
    assert empty["positive"]["heldout_per_root"]["mean"] == 0
