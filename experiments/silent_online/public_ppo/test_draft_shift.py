import numpy as np
import pytest

from draft_shift import SKIP, compare, observed


def test_repeated_cards_and_seed_clusters_are_counted_per_menu():
    row = b"board", (b"0", b"1", b"2"), np.zeros(3)
    q = (20630, 2, "s1", ("CARD.A", "CARD.A", SKIP), row, .6)
    old = np.array([.6, .2, .2])
    new = np.array([.1, .2, .7])
    trial = compare([q] * 20, [old] * 20, [new] * 20)
    assert trial["seeds"] == trial["deduplicated_skip"]["n"] == 1
    assert trial["top_changes"] == 20
    assert trial["skip_seed_bootstrap95"] == pytest.approx([.5, .5])
    assert trial["skip_by_act"][2]["delta"] == pytest.approx(.5)
    assert trial["cards"]["CARD.A"] == pytest.approx(dict(n=20, old=.8, new=.3, delta=-.5))


def test_menu_inputs_cannot_be_dropped_or_resized():
    row = b"b", (b"0", b"1"), np.zeros(2)
    q = (19903, 1, "s1", ("CARD.C", SKIP), row, .5)
    p = np.array([.5, .5])
    for malformed in ([], [np.array([1.])], [np.array([np.nan, 0.])], [np.array([.1, .1])]):
        with pytest.raises(ValueError):
            compare([q], [p], malformed)


def test_archive_statistics_use_actual_boss_entries_and_distinguish_skips():
    records = {"first": dict(
        encounters=[dict(act=3, room_type="Boss", floor=i, deck_size=i+9) for i in [15, 16]],
        card_reward=[dict(act=2, cards=[dict(id="CARD.Y", picked=accepted)], skip=not accepted)
                     for accepted in (False, True)])}
    result = observed(records)
    assert result["offers_picks"] == {"CARD.Y": [2, 1]}
    assert result["offers_skips_by_act"] == {2: [2, 1]}
    assert result["act3_entries"] == 1 and result["deck_at_act3_boss"] == 24
