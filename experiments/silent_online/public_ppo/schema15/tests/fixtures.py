from types import SimpleNamespace
from .. import projection

if projection.__package__ == "schema15":
    from schema14_actions import visit_actions
else:
    from ...schema14_actions import visit_actions


def commands(state):
    result = []

    def add(kind, args, *refs, **metadata):
        result.append(SimpleNamespace(kind=kind, args=args))

    visit_actions(state, add, potion_extension=True)
    return result


def view(state, **kw):
    return projection.project(state, commands(state), **kw)


def fight():
    power = dict(id="POWER.WEAK_POWER", amount=2, display_amount=2)
    poison = dict(id="POWER.POISON_POWER", amount=200)
    foe = dict(
        index=10,
        id="MONSTER.AXEBOT",
        hp=8,
        max_hp=12,
        powers=[power, poison, power],
        intents=[dict(type="MultiAttack", damage=3, hits=2, total_damage=6), dict(type="Buff")],
    )
    card = dict(
        id="CARD.DAGGER_SPRAY",
        type="Attack",
        cost=1,
        stats={"Damage": 4, "HitCount": 2},
        target_type="AllEnemies",
        can_play=True,
    )
    previews = [dict(target_index=10, damage=3), dict(target_index=20, damage=7)]
    skill = dict(id="CARD.SURVIVOR", cost=1, can_play=True, target_type="Self", stats={"block": 8})
    return dict(
        decision="combat_play",
        energy=2,
        round=3,
        context=dict(boss=dict(id="AEONGLASS_BOSS"), second_boss_id="QUEEN_BOSS"),
        player=dict(
            hp=12,
            max_hp=70,
            block=999,
            deck=[card, skill, skill],
            deck_size=3,
            relics=[dict(id="RELIC.HAPPY_FLOWER"), dict(id="RELIC.NUNCHAKU")],
            potions=[
                dict(id="POTION.FIRE_POTION", index=i, can_use=True, target_type="AnyEnemy")
                for i in [3, 0]
            ],
            potion_slots=[0, -1, 3],
        ),
        player_powers=[power, poison],
        hand=[dict(card, index=5, damage_by_target=previews), dict(skill, index=1)],
        enemies=[foe, dict(foe, index=20, hp=12, powers=[])],
        draw_pile=[card, skill, card],
        public_combat_history=[dict(round=1, enemies=[foe])],
        observed_history=[
            ["play_card", dict(id="CARD.SURVIVOR", target_id="MONSTER.AXEBOT")],
            ["end_turn", {}],
        ],
    )


def event():
    option = dict(
        text_key="RELIC_TRADER.pages.INITIAL.options.TOP",
        vars={"TopRelicNew": "HAPPY_FLOWER.title", "TopRelicOwned": "NUNCHAKU.title"},
    )
    return dict(
        decision="event_choice",
        player=dict(relics=[dict(id="RELIC.NUNCHAKU"), dict(id="RELIC.HAPPY_FLOWER")]),
        event_id="EVENT.RELIC_TRADER",
        options=[option, dict(text_key="PROCEED")],
    )


def selector(n=3):
    return dict(
        decision="card_select",
        player={},
        min_select=1,
        max_select=2,
        selection_source=dict(
            id="CARD.DUAL_WIELD", level=1, purpose="duplicate", amounts=dict(copies=2)
        ),
        cards=[dict(id="CARD.DINGY_DAGGER", upgrades=i) for i in range(n)],
    )


def macro_states():
    cards = selector()["cards"][:2]
    node = dict(row=1, col=0, type="Monster", children=[dict(row=2, col=1)])
    other = dict(node, col=2)
    return [
        dict(
            decision="card_reward",
            player=dict(deck=cards),
            cards=cards,
            can_skip=True,
            reward_alternatives=["SACRIFICE", "REROLL"],
        ),
        dict(
            decision="bundle_select",
            player={},
            bundles=[dict(cards=cards), dict(cards=cards[:1] * 2)],
        ),
        dict(
            decision="map_select",
            player={},
            choices=[node, other],
            map_rows=[[node, other], [dict(row=2, col=1, type="Boss")]],
        ),
        dict(
            decision="shop",
            player=dict(gold=1000, potions=[]),
            cards=[dict(c, cost=100, card_cost=0, is_stocked=True) for c in cards],
            relics=[dict(id="RELIC.NUNCHAKU", cost=123, is_stocked=True)],
            potions=[dict(id="POTION.FIRE_POTION", cost=40, is_stocked=True)],
            card_removal_cost=75,
            card_removal_available=True,
        ),
        event(),
        selector(),
        dict(selector(5), max_select=3, subset_progress=dict(cursor=2, selected=[0])),
        dict(
            decision="rest_site",
            player={},
            options=[dict(option_id="HEAL"), dict(option_id="SMITH")],
            can_leave=True,
        ),
    ]
