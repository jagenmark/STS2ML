import pytest

from schema10_effects import Effects


@pytest.mark.parametrize("power_id", [None, "POWER.ADAPTABLE_POWER", "POWER.ADAPTABLE", "AdaptablePower"])
def test_test_subject_revive_is_not_lethal(power_id):
    enemy = dict(id="MONSTER.TEST_SUBJECT", index=0, hp=3, block=0, powers=[
        dict(id="POWER.POISON_POWER", amount=3),
    ])
    if power_id is not None:
        enemy["powers"].append(dict(id=power_id, amount=1))
    effects = Effects(dict(player=dict(hp=60, block=0), energy=3, max_energy=3, enemies=[enemy]))
    strike = dict(id="CARD.STRIKE_SILENT", type="Attack", cost=1, damage_by_target=[
        dict(target_index=0, damage=6),
    ])
    potion = dict(id="POTION.FIRE_POTION", vars=dict(Damage=20))
    for effect in (effects.play(strike, enemy), effects.potion(potion, enemy), effects.end_turn()):
        assert effect["enemy_hp_after"] == 0
        assert effect["lethal"] == int(power_id is None)
