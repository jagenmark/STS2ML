"""Regression tests for the fast Schema 12/13 observations."""
from types import SimpleNamespace

import numeric
import schema12_features as features


def test_hand_record_omits_preview_but_binding_keeps_current_damage():
    preview = dict(target_index=0, damage=6)
    card = dict(index=0, id="CARD.STRIKE_SILENT", stats={"damage": 6}, damage_by_target=[preview])
    state = dict(hand=[card], enemies=[dict(index=0, id="MONSTER.TEST")])
    action = SimpleNamespace(kind="play_card", args={"card_index": 0, "target_index": 0})
    first = features.Models().record("hand", card)
    preview["damage"] = 9
    assert features.Models().record("hand", card) == first
    bound = numeric.candidate_fields(state, action)
    assert bound["damage_on_target"]["damage"] == 9
    assert "damage_by_target" not in bound["card"]
    assert card["damage_by_target"] == [preview]
    card["stats"]["damage"] = 12
    assert features.Models().record("hand", card) == features.model_record("hand", card) != first


def test_equipment_cache_uses_nested_values_and_physical_order():
    relic = dict(id="RELIC.RING_OF_THE_SNAKE", vars={"Cards": 2})
    potion = dict(id="POTION.VULNERABLE_POTION", index=0, vars={"VulnerablePower": 3})
    slots = [0, -1]
    player = dict(relics=[relic], potions=[potion], potion_slots=slots)
    first = features.Models().equipment(player)
    slots.reverse()
    moved = features.Models().equipment(player)
    assert first != moved
    relic["vars"]["Cards"] = 3
    assert features.Models().equipment(player) != moved
    slots.reverse()
    relic["vars"]["Cards"] = 2
    assert features.Models().equipment(player) == first


def test_shared_target_projection_accounts_for_buffer_and_artifact():
    enemy = dict(index=0, id="MONSTER.TEST", hp=5, block=0, powers=[
        dict(id="POWER.BUFFER", amount=1), dict(id="POWER.ARTIFACT", amount=1),
        dict(id="POWER.POISON", amount=2),
    ])
    effects = features.Effects(dict(player={}, enemies=[enemy]))
    out = {}
    effects.target_effect(out, [0], {0: (2, 2)}, 4)
    assert out["enemy_hp_after"] == 3
    assert out["poison_before_attack"] == 2
    assert not out["poison_lethal"]
    resolved = {}
    effects.target_effect(resolved, [0], {0: (2, 2)}, 4, resolved_poison=True)
    assert resolved["poison_before_attack"] == 3
    assert resolved["poison_lethal"]
