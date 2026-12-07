from collections import Counter, defaultdict
from random import Random

import pytest

from pimc_eval import (PairDiverged, candidate_indices, check_pair_prefix, choose_action, eligible,
                       public_draw_multiset, sample_worlds)


def test_permutations_require_only_the_public_multiset():
    cards = [{"id": "CARD.DEFEND", "upgrades": 0}, {"id": "CARD.STRIKE", "upgrades": 0}]
    cards.append(cards[0].copy())
    obs = dict(pile_order="unordered", draw_pile_count=len(cards), draw_pile=cards)
    multiset = public_draw_multiset(obs)
    worlds = sample_worlds(multiset, Random(23))
    assert worlds == sample_worlds(public_draw_multiset(dict(obs, draw_pile=cards[::-1])), Random(23))
    assert len({world.shuffle_seed for world in worlds}) == 16
    assert len({world.order for world in worlds}) > 1
    assert all(Counter(world.order) == Counter(multiset) for world in worlds)

    cards[-1]["upgrades"] = 1
    assert public_draw_multiset(obs) is None
    with pytest.raises(ValueError, match="unordered"):
        public_draw_multiset(dict(obs, pile_order="known"))


@pytest.mark.parametrize("gap,draw,expected", [(0.4, False, 8), (0.01, False, 16), (0.4, True, 16)])
def test_selection_reuses_worlds_and_appends_eight_when_needed(gap, draw, expected):
    worlds = sample_worlds(["A", "B"], Random(7))
    seen = defaultdict(list)

    def evaluate(candidate, world):
        seen[candidate].append(world)
        # A world effect can dwarf the candidate gap. It cancels with CRN.
        return int(world.order[0] == "A") * 2 + gap * int(candidate == 7)

    assert choose_action([2, 7, 4], worlds, evaluate, draw) == (7, expected)
    assert dict(seen) == dict.fromkeys((2, 7, 4), worlds[:expected])


def test_candidate_order_and_stable_value_tie():
    assert candidate_indices([0.03, 0.6, 0.02, 0.3, 0.05]) == [1, 3, 4]
    assert candidate_indices([0.96, 0.01, 0.03]) == [0, 2]
    worlds = sample_worlds([], Random(7))
    assert choose_action([3, 0], worlds, lambda *_: 1.0, False) == (3, 16)


def test_pair_prefix_rejects_unpaired_observations_actions_and_terminal():
    prefix = [("root", 1), ("next", 0), ("terminal", None)]
    check_pair_prefix("seed", 0, ("root", 1), prefix)
    check_pair_prefix("seed", 2, ("terminal", None), prefix)
    for step, signature in [(0, ("other", 1)), (0, ("root", 0)), (1, ("terminal", None)),
                            (3, ("terminal", None))]:
        with pytest.raises(PairDiverged, match="before an intervention"):
            check_pair_prefix("seed", step, signature, prefix)


@pytest.mark.parametrize("act,room,p,broad,late", [
    (1, "Boss", 0.6, False, False),
    (2, "Monster", 0.74, True, False),
    (2, "Monster", 0.75, False, False),
    (2, "Elite", 0.9, True, False),
    (2, "Boss", 0.9, True, True),
    (3, "Elite", 0.9, True, True),
    (3, "Boss", 0.9, True, True),
])
def test_qualification(act, room, p, broad, late):
    class Game:
        phase = "combat_play"

        def progress(self):
            return act, 16, room, None, False

    assert eligible(Game(), "broad", [p, 1 - p]) is broad
    assert eligible(Game(), "late", [p, 1 - p]) is late
    assert not eligible(Game(), "broad", [1.0])
