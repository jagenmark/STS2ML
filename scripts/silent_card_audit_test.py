"""Small offline regression cases for the Silent reward screen."""
from collections import Counter

import pytest

from silent_card_audit import Offer, contrast, offers, panel, player_choices, route_choices


def test_prior_only_contains_earlier_qualifying_picks():
    options = [("A", False, .1), ("B", True, .6), ("C", False, .2)]
    choices = [(1, "shop", options, "A"), (1, "monster", options[:2], "A"),
               (1, "elite", options, "B"), (2, "monster", options, None)]
    rows = list(offers(0, choices, {"A", "B", "C"}))
    assert len(rows) == 6
    assert all(not x.prior for x in rows[:3])
    assert all(x.prior == {"B"} for x in rows[3:])
    assert rows[1].context == (1, "elite", True)


def test_common_support_and_deduplication():
    take = Offer(1, "A", (1, "elite", True), "A", frozenset({"B"}), .8)
    skip = Offer(2, "A", (1, "elite", True), None, frozenset({"B"}), .15)
    rare = Offer(3, "A", (1, "elite", False), None, frozenset(), .01)
    out = contrast([take] * 6 + [skip] * 4 + [rare] * 9, [skip, skip, rare], {2})
    assert out["shared_n"] == 2 and out["human_expected"] == 1.2
    assert out["skip"] == 3 and out["skip_runs"] == 2 and out["lost_skip_runs"] == 1
    assert contrast([], [skip, rare], set(), {"B"})["model"] == [0, 1]


def test_player_excludes_inconsistent_gains():
    record = dict(card_choices=[dict(card=dict(id="CARD.A"), was_picked=True)], cards_gained=[])
    game = {"map_point_history": [[dict(rooms=[{"room_type": "elite"}], player_stats=[record])]]}
    assert not list(player_choices(game))


def test_alternative_is_counted_but_never_classified_as_skip():
    cards = [dict(kind="select_card_reward", id="CARD." + name) for name in "ABC"]
    menu = dict(phase="card_reward", options=cards + [dict(kind="choose_card_reward_alternative")])
    visit = dict(room="Monster", steps=[dict(menu=0, pick=3, p=[.1, .2, .2, .5])])
    route = dict(menus=[menu], acts={"1": dict(visits=[visit])})
    counts = Counter()
    assert not list(route_choices(route, counts))
    assert counts["menus", None] == 1 and counts["offered", "A"] == 1


def test_refuse_wrong_checkpoint(tmp_path):
    (tmp_path / "ema-eval-v12-greedy.json").write_text('{"checkpoint": "v13"}')
    with pytest.raises(ValueError, match="Invalid or incomplete"):
        panel(tmp_path, 12, set())
