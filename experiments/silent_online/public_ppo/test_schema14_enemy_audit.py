"""Regression cases for ARCH-12. No live hosts or learner imports."""
import pytest

from schema14_enemy_audit import paired_menu, check_menu, check_terms
from schema14_actions import encode_actions
from schema14_env import legal_actions
from schema14_public import _enemy, encode_public
from schema14_vocab import build_public_vocab


def test_revival_and_duplicate_targets():
    state = paired_menu("MONSTER.TEST_SUBJECT")
    actions = legal_actions(state)
    public = check_menu(state, actions, build_public_vocab())
    assert ("enemy", -2) not in public["refs"]
    assert public["refs"]["enemy", 0] != public["refs"]["enemy", 1]
    assert [r["targetable"] for r in public["records"] if r["role"] == "enemy"] == [1, 0, 1]
    with pytest.raises(ValueError):
        encode_actions(state, actions[1:], public)


def test_visible_intent_and_power_fields():
    e = dict(id="MONSTER.TEST_SUBJECT", powers=[dict(id="POWER.ENRAGE_POWER", amount=3, display_amount=3)],
             intents=[dict(type="Attack", damage=9, total_damage=27, hits=3),
                      dict(type="StatusCard", status_count=2)])
    row = _enemy(e)
    check_terms([row], build_public_vocab())
    assert [row["intent.0." + k] for k in ("damage", "total_damage", "hits")] == [9, 27, 3]
    assert row["intent.1.status_count"] == 2
    assert row["power.POWER.ENRAGE_POWER.0.amount"] == 3
    assert _enemy(dict(e, powers=[dict(id="POWER.ENRAGE_POWER", visible=False)])) == _enemy(dict(e, powers=[]))


def test_known_loss_and_missing_category():
    def hit(base):
        return _enemy(dict(id="MONSTER.TEST_SUBJECT", intents=[dict(type="Attack", damage=9, base_damage=base)]))
    assert hit(12) == hit(13)
    with pytest.raises(ValueError, match="Hidden"):
        check_terms([_enemy(dict(id="MONSTER.ARCHITECT", intents=[dict(type="Hidden")]))], build_public_vocab())


def test_illusion_representation_if_exported():
    for name in ("EYE_WITH_TEETH", "PARAFRIGHT"):
        state = paired_menu("MONSTER." + name, [dict(type="Heal")])
        public = check_menu(state, legal_actions(state), build_public_vocab())
        before = [r for r in public["records"] if r["role"] == "enemy"]
        del state["enemies"][1]
        after = [r for r in encode_public(state)["records"] if r["role"] == "enemy"]
        assert before[1]["intent.0.type"] == "Heal" and before[1]["targetable"] == 0
        assert after == [before[0], before[2]]
