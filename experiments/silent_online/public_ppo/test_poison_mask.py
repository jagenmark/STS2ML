from types import SimpleNamespace
import pytest
from poison_mask import assigned, blocked_ids, filter_acquisitions


@pytest.mark.parametrize(("pick", "skip"), [("select_card_reward", "skip_card_reward"), ("buy_card", "leave_room")])
@pytest.mark.parametrize("upgrade", [0, 1, 2])
def test_acquisition_mask(pick, skip, upgrade):
    ids = sorted(blocked_ids()) + ["CARD.ENVENOM", "CARD.NOXIOUS_FUMES", "CARD.MIRAGE"]
    cards = [dict(index=i+5, id=card, upgrades=upgrade) for i, card in enumerate(ids)]
    legal = [SimpleNamespace(kind=pick, args={"card_index": c["index"]}) for c in cards]
    leave = SimpleNamespace(kind=skip, args={})
    assert filter_acquisitions(dict(cards=cards), legal + [leave]) == legal[9:] + [leave]
    assert filter_acquisitions(dict(cards=cards), legal[:9] + [leave]) == [leave]
    assert filter_acquisitions(dict(cards=cards), legal[:9]) == legal[:9]


def test_assignment_stays_with_fresh_episode():
    cohort = [assigned("half", "TRAIN", str(i), True) for i in range(1000)]
    assert 450 < sum(cohort) < 550
    assert cohort == [assigned("half", "TRAIN", str(i), True) for i in range(1000)]
    assert not assigned("half", "TRAIN", "example", False)
    assert not assigned("half", "EVAL", "example", True)
    assert assigned("eval", "EVAL", "example", True)
    assert not assigned("", "TRAIN", "example", True)
