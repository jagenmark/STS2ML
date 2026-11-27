"""Unit tests for strictly opt-in resilient_search_v72 combat search mode."""

from __future__ import annotations

import pytest

from sts2rl.combat_search_v2.integration import CombatSearchV2
from sts2rl.combat_search_v2.planner import Config, search
from sts2rl.combat_search_v2.state import END_TURN, Move, project, root_move
from sts2rl.combat_search_v2.transitions import legal
from sts2rl.combat_search_v2.value import DEAD, SURVIVED, UNRESOLVED, VICTORY
from sts2rl.native import legal_actions, runtime_identity


def _base_public(
    *,
    act: int = 1,
    floor: int = 13,
    room_type: str = "Elite",
    hp: int = 45,
    max_hp: int = 70,
    energy: int = 3,
    hand: list[dict] | None = None,
    enemies: list[dict] | None = None,
    relics: list[dict] | None = None,
    potions: list[dict] | None = None,
    player_powers: list[dict] | None = None,
) -> dict:
    return {
        "decision": "combat_play",
        "in_combat": True,
        "observation_version": 2,
        "pile_order": "unordered",
        "round": 1,
        "energy": energy,
        "max_energy": 3,
        "context": {"act": act, "floor": floor, "room_type": room_type},
        "player": {
            "hp": hp,
            "max_hp": max_hp,
            "block": 0,
            "gold": 100,
            "relics": relics if relics is not None else [],
            "potions": potions if potions is not None else [],
        },
        "player_powers": player_powers if player_powers is not None else [],
        "hand": hand if hand is not None else [],
        "draw_pile": [],
        "draw_pile_count": 0,
        "discard_pile": [],
        "discard_pile_count": 0,
        "exhaust_pile": [],
        "exhaust_pile_count": 0,
        "play_pile": [],
        "play_pile_count": 0,
        "enemies": enemies if enemies is not None else [],
    }


def _card(
    idx: int,
    cid: str,
    ctype: str,
    cost: int,
    target_type: str = "Self",
    *,
    upgrades: int = 0,
    can_play: bool = True,
    keywords: list[str] | None = None,
    enchantment_state: dict | None = None,
    stats: dict | None = None,
) -> dict:
    row = {
        "index": idx,
        "id": cid,
        "type": ctype,
        "cost": cost,
        "target_type": target_type,
        "upgrades": upgrades,
        "can_play": can_play,
        "keywords": keywords or [],
        "stats": stats or {},
    }
    if enchantment_state is not None:
        row["enchantment_state"] = enchantment_state
    return row


def _enemy(
    idx: int,
    eid: str,
    hp: int,
    max_hp: int,
    intents: list[dict],
    *,
    block: int = 0,
    powers: list[dict] | None = None,
) -> dict:
    return {
        "index": idx,
        "id": eid,
        "hp": hp,
        "max_hp": max_hp,
        "block": block,
        "powers": powers or [],
        "intents": intents,
    }


@pytest.mark.parametrize("boundary", ["free skill underlying cost", "serpent form random target", "draw"])
def test_uncertified_pass_opt_in_keeps_the_legal_legacy_card(boundary):
    enemies = [_enemy(0, "MONSTER.NIBBIT", 40, 40, [{"type": "Attack", "damage": 10, "hits": 1}])]
    powers = []
    if boundary == "free skill underlying cost":
        hand = [_card(0, "CARD.DEFEND_SILENT", "Skill", 0, upgrades=1),
                _card(1, "CARD.DEFEND_SILENT", "Skill", 0)]
        powers = [{"id": "POWER.FREE_SKILL", "amount": 1}]
    elif boundary == "serpent form random target":
        hand = [_card(0, "CARD.SHIV", "Attack", 0, "AnyEnemy")]
        enemies.append(_enemy(1, "MONSTER.NIBBIT", 40, 40, [{"type": "Attack", "damage": 10, "hits": 1}]))
        powers = [{"id": "POWER.SERPENT_FORM", "amount": 4}]
    else:
        hand = [_card(0, "CARD.ADRENALINE", "Skill", 0)]
    public = _base_public(hand=hand, enemies=enemies, player_powers=powers, energy=0)
    public.update(runtime_identity=runtime_identity(10), round=9)
    if boundary == "draw":
        public["draw_pile"] = [_card(0, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy"),
                               _card(1, "CARD.DEFEND_SILENT", "Skill", 1)]
        public["draw_pile_count"] = 2
    config = Config(silent_cards_v67=True, resilient_search_v72=True)
    actions = legal_actions(public)
    legacy = next(a for a in actions if a.kind == "play_card" and a.args["card_index"] == 0)
    end_turn = next(a for a in actions if a.kind == "end_turn")
    proj = project(public, silent_cards_v67=True, resilient_v72=True)
    roots = tuple(root_move(proj, a.kind, a.args) for a in actions)
    result = search(proj, roots, root_move(proj, legacy.kind, legacy.args), config)
    assert [score[0] for score in result.root_scores].count(SURVIVED) == 1
    assert result.line.score[0] == SURVIVED
    assert result.root_scores[actions.index(legacy)][0] == UNRESOLVED
    assert CombatSearchV2(config).choose(public, legacy, legal_actions) == end_turn
    enabled = CombatSearchV2(Config(silent_cards_v67=True, resilient_search_v72=True, uncertified_pass_v85=True))
    assert enabled.choose(public, legacy, legal_actions) is legacy
    assert enabled.last_uncertified_pass == boundary


@pytest.mark.parametrize("other_root", ["poison victory", "play_card", "use_potion"])
def test_uncertified_pass_preserves_victory_and_certified_alternatives(other_root):
    victory = other_root == "poison victory"
    hand = [_card(0, "CARD.DEFEND_SILENT", "Skill", 0, upgrades=1),
            _card(1, "CARD.DEFEND_SILENT", "Skill", 0)]
    if other_root == "play_card":
        hand.append(_card(2, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy"))
    potions = [{"index": 0, "id": "POTION.BLOCK_POTION", "target_type": "Self", "can_use": True,
                "vars": {"Block": 12}}] if other_root == "use_potion" else []
    enemies = [_enemy(0, "MONSTER.NIBBIT", 3 if victory else 40, 40,
                      [{"type": "Attack", "damage": 2, "hits": 1}],
                      powers=[{"id": "POWER.POISON", "amount": 3}] if victory else [])]
    public = _base_public(hand=hand, enemies=enemies, potions=potions,
                          player_powers=[{"id": "POWER.FREE_SKILL", "amount": 1}])
    public["runtime_identity"] = runtime_identity(10)
    actions = legal_actions(public)
    legacy = next(a for a in actions if a.kind == "play_card" and a.args["card_index"] == 0)
    config = Config(silent_cards_v67=True, resilient_search_v72=True, uncertified_pass_v85=True)
    proj = project(public, silent_cards_v67=True, resilient_v72=True)
    roots = tuple(root_move(proj, a.kind, a.args) for a in actions)
    result = search(proj, roots, root_move(proj, legacy.kind, legacy.args), config)
    assert result.root_scores[actions.index(legacy)][0] == UNRESOLVED
    assert result.root_scores[roots.index(END_TURN)][0] == (VICTORY if victory else SURVIVED)
    assert sum(score is not None and score[0] != UNRESOLVED for score in result.root_scores) == (1 if victory else 2)
    if other_root != "play_card":
        assert result.choice == END_TURN
    assert result.uncertified_pass_reason is None
    enabled = CombatSearchV2(config)
    assert enabled.choose(public, legacy, legal_actions) == actions[roots.index(result.choice)]
    assert enabled.last_uncertified_pass is None


def test_uncertified_pass_rejects_a_certified_lethal_strike_into_thorns():
    public = _base_public(
        hp=1,
        hand=[_card(0, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy")],
        enemies=[_enemy(0, "MONSTER.NIBBIT", 40, 40, [{"type": "Defend"}],
                        powers=[{"id": "POWER.THORNS", "amount": 3}])],
    )
    public["runtime_identity"] = runtime_identity(10)
    actions = legal_actions(public)
    legacy = next(action for action in actions if action.kind == "play_card")
    end_turn = next(action for action in actions if action.kind == "end_turn")
    config = Config(silent_cards_v67=True, resilient_search_v72=True, uncertified_pass_v85=True)
    projected = project(public, silent_cards_v67=True, resilient_v72=True)
    roots = tuple(root_move(projected, action.kind, action.args) for action in actions)
    result = search(projected, roots, roots[actions.index(legacy)], config)

    assert result.root_scores[actions.index(legacy)][0] == DEAD
    assert result.root_scores[actions.index(end_turn)][0] == SURVIVED
    assert result.choice == END_TURN
    assert result.uncertified_pass_reason is None
    controller = CombatSearchV2(config)
    assert controller.choose(public, legacy, legal_actions) == end_turn
    assert controller.last_uncertified_pass is None


def test_resilient_admits_unlisted_relic_and_unknown_elite_profile():
    """PHANTASMAL_GARDENER + LEAFY_POULTICE aborts strict mode, but searches cleanly in resilient_v72."""
    pub = _base_public(
        hand=[
            _card(0, "CARD.FOOTWORK", "Power", 1, "Self"),
            _card(1, "CARD.DEFEND_SILENT", "Skill", 1, "Self"),
            _card(2, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy"),
        ],
        enemies=[
            _enemy(0, "MONSTER.PHANTASMAL_GARDENER", 80, 80, [{"type": "Attack", "damage": 14, "hits": 1}]),
        ],
        relics=[{"id": "RELIC.LEAFY_POULTICE", "counter": None, "is_used_up": False, "vars": {}, "status": "Normal"}],
    )

    # Strict mode rejects as before
    proj_strict = project(pub, silent_cards_v67=True)
    roots_strict = legal(proj_strict.state)
    res_strict = search(proj_strict, roots_strict, END_TURN, Config(silent_cards_v67=True))
    assert res_strict.fallback != ""

    # Resilient mode searches cleanly and beats END_TURN (plays Footwork/Defend!)
    proj_res = project(pub, silent_cards_v67=True, resilient_v72=True)
    roots_res = legal(proj_res.state)
    cfg_res = Config(silent_cards_v67=True, value_v68=True, resilient_search_v72=True)
    res = search(proj_res, roots_res, END_TURN, cfg_res)
    assert res.fallback == ""
    assert res.choice != END_TURN
    assert res.line is not None
    # Footwork (slot 0) before Defend (slot 1) gives +2 extra block and persistent Dexterity
    assert res.choice == Move("play_card", 0, -1)


def test_resilient_handles_enchanted_known_card_and_unknown_card():
    """Enchanted Survivor + unlisted attack card are both simulated instead of aborting search."""
    pub = _base_public(
        act=3,
        floor=7,
        room_type="Elite",
        energy=1,
        hand=[
            _card(
                0,
                "CARD.SURVIVOR",
                "Skill",
                1,
                "Self",
                enchantment_state={"id": "ENCHANTMENT.GLAM", "amount": 1},
            ),
            _card(
                1,
                "CARD.SALVO",
                "Attack",
                1,
                "AnyEnemy",
                stats={"damage": 18, "hits": 1},
            ),
            _card(2, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy"),
        ],
        enemies=[
            _enemy(0, "MONSTER.SOUL_NEXUS", 15, 60, [{"type": "Attack", "damage": 25, "hits": 1}]),
        ],
        relics=[{"id": "RELIC.RAINBOW_RING", "counter": None, "is_used_up": False, "vars": {}, "status": "Normal"}],
    )

    proj_strict = project(pub, late_prompts=True, silent_cards_v67=True)
    roots_strict = legal(proj_strict.state)
    res_strict = search(
        proj_strict, roots_strict, END_TURN, Config(v61_act2_hallways_act3=True, silent_cards_v67=True)
    )
    assert res_strict.fallback != ""

    proj_res = project(pub, late_prompts=True, silent_cards_v67=True, resilient_v72=True)
    roots_res = legal(proj_res.state)
    cfg_res = Config(
        v61_act2_hallways_act3=True,
        silent_cards_v67=True,
        value_v68=True,
        resilient_search_v72=True,
    )
    res = search(proj_res, roots_res, END_TURN, cfg_res)
    assert res.fallback == ""
    # SALVO deals 18 damage to a 15-HP Soul Nexus -> immediate VICTORY!
    assert res.choice == Move("play_card", 1, 0)
    assert res.line is not None and res.line.state.outcome == "victory"


def test_resilient_accepts_best_survival_when_champion_is_unresolved():
    """If champion uses an unmodeled potion (UNRESOLVED), resilient mode still picks lethal/best survival."""
    pub = _base_public(
        hp=20,
        hand=[
            _card(0, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy"),
            _card(1, "CARD.DEFEND_SILENT", "Skill", 1, "Self"),
        ],
        enemies=[
            _enemy(0, "MONSTER.NIBBIT", 6, 40, [{"type": "Attack", "damage": 15, "hits": 1}]),
        ],
        potions=[{"index": 0, "id": "POTION.FOUL_POTION", "target_type": "AnyEnemy", "can_use": True, "vars": {}}],
    )
    proj_strict = project(pub, silent_cards_v67=True)
    roots_strict = legal(proj_strict.state)
    foul_move = next(m for m in roots_strict if m.kind == "use_potion")

    # Strict mode falls back because champion (Foul Potion) is unresolved
    res_strict = search(proj_strict, roots_strict, foul_move, Config(silent_cards_v67=True))
    assert res_strict.fallback == "champion continuation unresolved"
    assert res_strict.choice == foul_move

    # Resilient mode accepts Strike lethal victory instead of wasting Foul Potion!
    proj_res = project(pub, silent_cards_v67=True, resilient_v72=True)
    roots_res = legal(proj_res.state)
    res = search(proj_res, roots_res, foul_move, Config(silent_cards_v67=True, resilient_search_v72=True))
    assert res.fallback == ""
    assert res.choice == Move("play_card", 0, 0)
    assert res.line is not None and res.line.state.outcome == "victory"


def test_resilient_handles_act3_boss_non_attack_and_unlisted_power():
    """Act 3 Boss TEST_SUBJECT transformed debuff + unlisted player power ENTROPY searches cleanly."""
    pub = _base_public(
        act=3,
        floor=15,
        room_type="Boss",
        hp=40,
        hand=[
            _card(0, "CARD.DEFEND_SILENT", "Skill", 1, "Self"),
            _card(1, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy"),
        ],
        enemies=[
            _enemy(
                0,
                "MONSTER.TEST_SUBJECT",
                120,
                300,
                [{"type": "Attack", "damage": 12, "hits": 1}, {"type": "Debuff"}],
            )
        ],
        player_powers=[{"id": "POWER.ENTROPY_POWER", "amount": 1}],
    )

    proj_res = project(pub, late_prompts=True, silent_cards_v67=True, resilient_v72=True)
    roots_res = legal(proj_res.state)
    cfg = Config(v61_act2_hallways_act3=True, v61_boss_safe=True, silent_cards_v67=True, resilient_search_v72=True)
    res = search(proj_res, roots_res, END_TURN, cfg)
    assert res.fallback == ""
    assert res.choice != END_TURN
    assert res.line is not None and res.line.state.outcome == "completed"


def test_resilient_ravenous_corpse_slug_stuns_survivor():
    """Killing one Corpse Slug immediately Stuns the surviving RAVENOUS slug (0 dmg) and adds +RAVENOUS Strength."""
    pub = _base_public(
        act=1,
        floor=2,
        room_type="Monster",
        hp=52,
        energy=2,
        hand=[
            _card(0, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy"),
            _card(1, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy"),
            _card(2, "CARD.DEFEND_SILENT", "Skill", 1, "Self"),
        ],
        enemies=[
            _enemy(
                0,
                "MONSTER.CORPSE_SLUG",
                11,
                28,
                [{"type": "Attack", "damage": 9, "hits": 1}],
                powers=[{"id": "POWER.RAVENOUS_POWER", "amount": 5}],
            ),
            _enemy(
                1,
                "MONSTER.CORPSE_SLUG",
                25,
                28,
                [{"type": "Attack", "damage": 9, "hits": 1}],
                powers=[{"id": "POWER.RAVENOUS_POWER", "amount": 5}],
            ),
        ],
    )
    proj = project(pub, silent_cards_v67=True, resilient_v72=True)
    roots = legal(proj.state)
    res = search(proj, roots, END_TURN, Config(silent_cards_v67=True, value_v68=True, resilient_search_v72=True))
    assert res.fallback == ""
    assert res.choice == Move("play_card", 0, 0)
    assert res.line is not None
    # Killing slug 0 stuns slug 1 -> player keeps all 52 HP!
    assert res.line.state.hp == 52
    survivor = res.line.state.enemies[1]
    assert dict(survivor.powers).get("STRENGTH") == 5


def test_resilient_allows_unmodeled_boss_potion_unless_lethal():
    """Unmodeled Boss/Elite potion is allowed for champion unless lethal exists; still blocked in Hallways."""
    # Non-lethal Boss Turn 1 with POWER_POTION
    pub_boss = _base_public(
        act=1,
        floor=17,
        room_type="Boss",
        hp=60,
        hand=[_card(0, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy")],
        enemies=[_enemy(0, "MONSTER.VANTOM", 200, 200, [{"type": "Attack", "damage": 12, "hits": 1}])],
        potions=[{"index": 0, "id": "POTION.POWER_POTION", "target_type": "Self", "can_use": True, "vars": {}}],
    )
    proj_b = project(pub_boss, silent_cards_v67=True, resilient_v72=True)
    roots_b = legal(proj_b.state)
    pot_b = next(m for m in roots_b if m.kind == "use_potion")
    res_b = search(proj_b, roots_b, pot_b, Config(silent_cards_v67=True, resilient_search_v72=True))
    assert res_b.choice == pot_b
    assert res_b.fallback == "boss/elite unmodeled potion"

    # Same POWER_POTION in a Hallway -> blocked (saves potion for Boss/Elite!)
    pub_hall = _base_public(
        act=1,
        floor=4,
        room_type="Monster",
        hp=60,
        hand=[_card(0, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy")],
        enemies=[_enemy(0, "MONSTER.NIBBIT", 40, 40, [{"type": "Attack", "damage": 10, "hits": 1}])],
        potions=[{"index": 0, "id": "POTION.POWER_POTION", "target_type": "Self", "can_use": True, "vars": {}}],
    )
    proj_h = project(pub_hall, silent_cards_v67=True, resilient_v72=True)
    roots_h = legal(proj_h.state)
    pot_h = next(m for m in roots_h if m.kind == "use_potion")
    res_h = search(proj_h, roots_h, pot_h, Config(silent_cards_v67=True, resilient_search_v72=True))
    assert res_h.fallback == ""
    assert res_h.choice == Move("play_card", 0, 0)


def test_resilient_potion_pricing_by_room_and_tier():
    """S-tier potions are expensive in hallways, cheap in Act 1/2 Boss, and 0.0 in Act 3 Boss 2 (Floor 16)."""
    from sts2rl.combat_search_v2.transitions import _resilient_potion_cost

    st_hall = project(_base_public(act=1, floor=5, room_type="Monster"), resilient_v72=True).state
    st_elite = project(_base_public(act=1, floor=9, room_type="Elite"), resilient_v72=True).state
    st_boss1 = project(_base_public(act=1, floor=17, room_type="Boss"), resilient_v72=True).state
    st_boss2 = project(_base_public(act=3, floor=16, room_type="Boss"), resilient_v72=True).state

    assert _resilient_potion_cost(st_hall, "DEXTERITY_POTION") == 15.0
    assert _resilient_potion_cost(st_elite, "DEXTERITY_POTION") < 6.0
    assert _resilient_potion_cost(st_boss1, "DEXTERITY_POTION") < 3.0
    assert _resilient_potion_cost(st_boss2, "DEXTERITY_POTION") == 0.0
    assert _resilient_potion_cost(st_hall, "FIRE_POTION") == 6.0
    assert _resilient_potion_cost(st_hall, "FRUIT_JUICE") == 0.0


def test_resilient_fortifier_plays_block_before_tripling():
    """With FORTIFIER modeled in resilient_v72, search plays Defend BEFORE Fortifier to triple block."""
    pub = _base_public(
        act=1,
        floor=17,
        room_type="Boss",
        hp=20,
        energy=2,
        hand=[
            _card(0, "CARD.DEFEND_SILENT", "Skill", 1, "Self"),
            _card(1, "CARD.DEFEND_SILENT", "Skill", 1, "Self"),
        ],
        enemies=[_enemy(0, "MONSTER.VANTOM", 120, 120, [{"type": "Attack", "damage": 28, "hits": 1}])],
        potions=[{"index": 0, "id": "POTION.FORTIFIER", "target_type": "AnyPlayer", "can_use": True, "vars": {}}],
    )
    proj = project(pub, silent_cards_v67=True, resilient_v72=True)
    roots = legal(proj.state)
    res = search(proj, roots, END_TURN, Config(silent_cards_v67=True, value_v68=True, resilient_search_v72=True))
    assert res.fallback == ""
    # Must play Defend first (not Fortifier at 0 block!) so 2x Defend (10) -> Fortifier (30) blocks all 28!
    assert res.choice == Move("play_card", 0, -1)
    assert res.line is not None and res.line.state.hp == 20


def test_foul_potion_combat_cost_and_shop_potions_v73():
    """Foul Potion has high combat cost, uses +100g if usable in shop, discards if unusable, and upgrades weak belt potions."""
    from sts2rl.combat_search_v2.transitions import _resilient_potion_cost
    from sts2rl.merchant import merchant_choice

    st_hall = project(_base_public(act=1, floor=5, room_type="Monster"), resilient_v72=True).state
    assert _resilient_potion_cost(st_hall, "FOUL_POTION") >= 24.0

    def _shop(held_potions, shop_potions, gold=120):
        return {
            "decision": "shop",
            "context": {"act": 1, "floor": 12, "room_type": "Shop"},
            "player": {
                "hp": 45,
                "max_hp": 70,
                "gold": gold,
                "max_potions": 2,
                "deck": [],
                "potions": held_potions,
                "relics": [],
            },
            "cards": [],
            "relics": [],
            "potions": shop_potions,
            "card_removal_available": False,
        }

    # 1. Usable FOUL_POTION in shop -> throw at Merchant (use_potion) for +100g
    s_usable = _shop(
        [{"index": 0, "id": "POTION.FOUL_POTION", "name": "Foul Potion", "can_use": True}],
        [],
    )
    a1 = merchant_choice(s_usable, lambda c: 0.0, reserve=1.0, permanent=1.0, shop_potions_v73=True)
    assert a1.kind == "use_potion" and a1.args == {"potion_index": 0}

    # 2. Unusable FOUL_POTION (headless host) -> discard to free belt slot
    s_unusable = _shop(
        [{"index": 1, "id": "POTION.FOUL_POTION", "name": "Foul Potion", "can_use": False}],
        [],
    )
    a2 = merchant_choice(s_unusable, lambda c: 0.0, reserve=1.0, permanent=1.0, shop_potions_v73=True)
    assert a2.kind == "discard_potion" and a2.args == {"potion_index": 1}

    # 3. Never buy FOUL_POTION from shop
    s_buy_foul = _shop(
        [],
        [{"index": 0, "id": "POTION.FOUL_POTION", "name": "Foul Potion", "cost": 50, "is_stocked": True, "can_procure": True}],
    )
    a3 = merchant_choice(s_buy_foul, lambda c: 0.0, reserve=1.0, permanent=1.0, shop_potions_v73=True)
    assert a3.kind == "leave_room"

    # 4. Full belt with weak Fire Potion + Ghost in a Jar in shop -> discard Fire Potion first!
    s_upgrade = _shop(
        [
            {"index": 0, "id": "POTION.DEXTERITY_POTION", "name": "Dexterity Potion", "can_use": False},
            {"index": 1, "id": "POTION.FIRE_POTION", "name": "Fire Potion", "can_use": False},
        ],
        [
            {"index": 0, "id": "POTION.GHOST_IN_A_JAR", "name": "Ghost in a Jar", "cost": 75, "is_stocked": True, "can_procure": False},
        ],
        gold=150,
    )
    a4 = merchant_choice(
        s_upgrade,
        lambda c: 0.0,
        reserve=1.0,
        permanent=1.0,
        potion_capacity=True,
        shop_potions_v73=True,
    )
    assert a4.kind == "discard_potion" and a4.args == {"potion_index": 1}


def test_resilient_test_subject_adaptable_revives_instead_of_fake_victory():
    """Killing TEST_SUBJECT with ADAPTABLE stuns it for the turn and revives into Phase 2 (212 HP), NOT victory."""
    from sts2rl.combat_search_v2.end_turn import resolve as resolve_eot
    from sts2rl.combat_search_v2.transitions import advance

    pub = _base_public(
        act=3,
        floor=15,
        room_type="Boss",
        hp=40,
        energy=2,
        hand=[
            _card(0, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy"),
            _card(1, "CARD.FOOTWORK", "Power", 1, "Self"),
        ],
        enemies=[
            _enemy(
                0,
                "MONSTER.TEST_SUBJECT",
                5,
                111,
                [{"type": "Attack", "damage": 34, "hits": 1}],
                powers=[{"id": "POWER.ADAPTABLE_POWER", "amount": 1}, {"id": "POWER.ENRAGE_POWER", "amount": 3}],
            )
        ],
    )
    proj = project(pub, late_prompts=True, silent_cards_v67=True, resilient_v72=True)
    after_strike = advance(proj.state, Move("play_card", 0, 0))
    # Must NOT claim victory; TEST_SUBJECT is stunned at 0 HP so Footwork can still be played!
    assert after_strike.outcome == ""
    assert after_strike.enemies[0].hp == 0
    after_fw = advance(after_strike, Move("play_card", 1, -1))
    leaf = resolve_eot(after_fw)
    assert leaf.outcome == "completed"
    # Survived with full 40 HP (34 dmg prevented by phase stun) and revived into Phase 2 (212/212)!
    assert leaf.hp == 40
    assert leaf.enemies[0].hp == 212 and leaf.enemies[0].max_hp == 212
    assert dict(leaf.enemies[0].powers).get("PAINFUL_STABS") == 1


def test_resilient_aeonglass_uses_scaled_wither_damage():
    """WITHER in hand uses its live stats['damage'] (e.g. 9) instead of hardcoded 3."""
    from sts2rl.combat_search_v2.end_turn import resolve as resolve_eot

    pub = _base_public(
        act=3,
        floor=15,
        room_type="Boss",
        hp=30,
        energy=1,
        hand=[
            _card(0, "CARD.WITHER", "Status", -1, "None", can_play=False, keywords=["Unplayable"], stats={"damage": 9}),
            _card(1, "CARD.WITHER", "Status", -1, "None", can_play=False, keywords=["Unplayable"], stats={"damage": 9}),
        ],
        enemies=[
            _enemy(
                0,
                "MONSTER.AEONGLASS",
                200,
                535,
                [{"type": "StatusCard"}, {"type": "Buff"}],
                powers=[{"id": "POWER.WITHERING_PRESENCE_POWER", "amount": 6}],
            )
        ],
    )
    proj = project(pub, late_prompts=True, silent_cards_v67=True, resilient_v72=True)
    leaf = resolve_eot(proj.state)
    # Two 9-damage Withers deal 18 total damage (30 -> 12 HP), not 6 (30 -> 24 HP)!
    assert leaf.hp == 12


def test_resilient_queen_minion_victory_and_focus_priority():
    """Killing QUEEN kills MINION TORCH_HEAD_AMALGAM for immediate victory; damage focuses QUEEN."""
    from sts2rl.combat_search_v2.transitions import advance

    pub_lethal = _base_public(
        act=3,
        floor=15,
        room_type="Boss",
        hp=40,
        energy=1,
        hand=[_card(0, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy")],
        enemies=[
            _enemy(0, "MONSTER.TORCH_HEAD_AMALGAM", 180, 211, [{"type": "Attack", "damage": 20, "hits": 1}],
                   powers=[{"id": "POWER.MINION_POWER", "amount": 1}]),
            _enemy(1, "MONSTER.QUEEN", 5, 419, [{"type": "Defend"}, {"type": "Buff"}]),
        ],
    )
    proj = project(pub_lethal, late_prompts=True, silent_cards_v67=True, resilient_v72=True)
    after_kill = advance(proj.state, Move("play_card", 0, 1))
    assert after_kill.outcome == "victory"

    # Non-lethal turn: Deadly Poison targets QUEEN (slot 1), NOT TORCH_HEAD_AMALGAM (slot 0)!
    pub_focus = _base_public(
        act=3,
        floor=15,
        room_type="Boss",
        hp=50,
        energy=1,
        hand=[_card(0, "CARD.DEADLY_POISON", "Skill", 1, "AnyEnemy")],
        enemies=[
            _enemy(0, "MONSTER.TORCH_HEAD_AMALGAM", 120, 211, [{"type": "Attack", "damage": 20, "hits": 1}],
                   powers=[{"id": "POWER.MINION_POWER", "amount": 1}]),
            _enemy(1, "MONSTER.QUEEN", 380, 419, [{"type": "Defend"}, {"type": "Buff"}]),
        ],
    )
    proj_f = project(pub_focus, late_prompts=True, silent_cards_v67=True, resilient_v72=True)
    res_f = search(
        proj_f,
        legal(proj_f.state),
        END_TURN,
        Config(v61_act2_hallways_act3=True, v61_boss_safe=True, silent_cards_v67=True, value_v68=True, resilient_search_v72=True),
    )
    assert res_f.fallback == ""
    assert res_f.choice == Move("play_card", 0, 1)


def test_resilient_multitarget_symmetry_breaking_finds_deep_kill_line():
    """Exact duplicate-card symmetry breaking + low-HP target ordering finds 3xShiv kill + 2xDefend."""
    # Repro of human-micro-mirror 0ed2717d [1, 3, 2]: LEAF_SLIME_S (12) + LEAF_SLIME_M (27)
    pub = _base_public(
        act=1,
        floor=3,
        room_type="Monster",
        hp=56,
        energy=3,
        hand=[
            _card(0, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy"),
            _card(1, "CARD.DEFEND_SILENT", "Skill", 1, "Self"),
            _card(2, "CARD.DEFEND_SILENT", "Skill", 1, "Self"),
            _card(3, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy"),
            _card(4, "CARD.BLADE_DANCE", "Skill", 1, "Self"),
        ],
        enemies=[
            _enemy(0, "MONSTER.LEAF_SLIME_S", 12, 12, [{"type": "Attack", "damage": 4, "hits": 1}]),
            _enemy(1, "MONSTER.LEAF_SLIME_M", 27, 27, [{"type": "Attack", "damage": 9, "hits": 1}]),
        ],
    )
    proj = project(pub, silent_cards_v67=True, resilient_v72=True)
    res = search(
        proj,
        legal(proj.state),
        END_TURN,
        Config(width=16, depth=10, children=512, silent_cards_v67=True, value_v68=True, resilient_search_v72=True),
    )
    assert res.fallback == ""
    assert res.line is not None
    # Kills LEAF_SLIME_S (12 HP) with Blade Dance + 3xShiv and plays 2xDefend -> full 56 HP preserved!
    assert res.line.state.hp == 56
    assert res.line.state.enemies[0].hp == 0


def test_resilient_multitarget_focuses_slot2_kill_in_3_enemy_fight():
    """Repro of 0664910f [1, 14, 4]: kills 14-HP enemy in slot 2 instead of splitting damage."""
    pub = _base_public(
        act=1,
        floor=14,
        room_type="Monster",
        hp=35,
        energy=3,
        hand=[
            _card(0, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy", upgrades=1),
            _card(1, "CARD.NEUTRALIZE", "Attack", 0, "AnyEnemy", upgrades=1),
            _card(2, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy"),
            _card(3, "CARD.SNAKEBITE", "Skill", 2, "AnyEnemy"),
            _card(4, "CARD.DEFEND_SILENT", "Skill", 1, "Self"),
        ],
        enemies=[
            _enemy(0, "MONSTER.PHANTASMAL_GARDENER", 25, 25, [{"type": "Attack", "damage": 12, "hits": 1}]),
            _enemy(1, "MONSTER.PHANTASMAL_GARDENER", 20, 20, [{"type": "Buff"}]),
            _enemy(2, "MONSTER.PHANTASMAL_GARDENER", 14, 14, [{"type": "Attack", "damage": 7, "hits": 1}]),
        ],
    )
    proj = project(pub, silent_cards_v67=True, resilient_v72=True)
    res = search(
        proj,
        legal(proj.state),
        END_TURN,
        Config(width=16, depth=10, children=512, silent_cards_v67=True, value_v68=True, resilient_search_v72=True),
    )
    assert res.fallback == ""
    assert res.line is not None
    # Kills slot 2 (14 HP) via Strike+(9) + Strike(6), Neutralize+ on slot 0, Defend -> saves all 7 HP!
    assert res.line.state.enemies[2].hp == 0
    assert res.line.state.hp >= 31


def test_resilient_skittish_phantasmal_gardener_chooses_true_kill_target():
    """With SKITTISH=7 modeled, search knows 7+12+9 cannot kill 25-HP Gardener #0 and kills 14-HP #2 instead."""
    pub = _base_public(
        act=1,
        floor=14,
        room_type="Elite",
        hp=27,
        energy=3,
        player_powers=[{"id": "POWER.STRENGTH_POWER", "amount": 3}, {"id": "POWER.DEXTERITY_POWER", "amount": 3}],
        hand=[
            _card(0, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy", upgrades=1, stats={"damage": 12}),
            _card(1, "CARD.NEUTRALIZE", "Attack", 0, "AnyEnemy", upgrades=1, stats={"damage": 7, "weakpower": 2}),
            _card(2, "CARD.STRIKE_SILENT", "Attack", 1, "AnyEnemy", stats={"damage": 9}),
            _card(3, "CARD.SNAKEBITE", "Skill", 2, "AnyEnemy", upgrades=1, stats={"poisonpower": 10}),
            _card(4, "CARD.DEFEND_SILENT", "Skill", 1, "Self", stats={"block": 8}),
        ],
        enemies=[
            _enemy(0, "MONSTER.PHANTASMAL_GARDENER", 25, 25, [{"type": "Attack", "damage": 10, "hits": 1}],
                   powers=[{"id": "POWER.SKITTISH_POWER", "amount": 7}, {"id": "POWER.STRENGTH_POWER", "amount": 3}]),
            _enemy(1, "MONSTER.PHANTASMAL_GARDENER", 20, 20, [{"type": "Buff"}],
                   powers=[{"id": "POWER.SKITTISH_POWER", "amount": 7}]),
            _enemy(2, "MONSTER.PHANTASMAL_GARDENER", 14, 14, [{"type": "Attack", "damage": 8, "hits": 1}],
                   powers=[{"id": "POWER.SKITTISH_POWER", "amount": 7}, {"id": "POWER.STRENGTH_POWER", "amount": 3}]),
        ],
    )
    proj = project(pub, silent_cards_v67=True, resilient_v72=True)
    res = search(
        proj,
        legal(proj.state),
        END_TURN,
        Config(width=16, depth=10, children=512, silent_cards_v67=True, value_v68=True, resilient_search_v72=True),
    )
    assert res.fallback == ""
    assert res.line is not None
    # Kills slot 2 (14 + 7 Skittish = 21 == 12 + 9) and blocks slot 0 (Weak 7 <= Defend 8) -> full 27 HP!
    assert res.line.state.enemies[2].hp == 0
    assert res.line.state.hp == 27


def test_resilient_test_subject_phase1_potion_guard_and_enrage_penalty():
    """In TEST_SUBJECT Phase 1 (111 HP ADAPTABLE), save debuff/Ghost potions for P2-P3, keep permanent buffs cheap, and penalize ENRAGE Strength."""
    from sts2rl.combat_search_v2.transitions import _resilient_potion_cost
    from sts2rl.combat_search_v2.value import _act3_boss_adjustment

    pub_p1 = _base_public(
        act=3,
        floor=15,
        room_type="Boss",
        hp=60,
        energy=3,
        enemies=[
            _enemy(0, "MONSTER.TEST_SUBJECT", 90, 111, [{"type": "Attack", "damage": 22, "hits": 1}],
                   powers=[{"id": "POWER.ADAPTABLE_POWER", "amount": 1}, {"id": "POWER.ENRAGE_POWER", "amount": 3}, {"id": "POWER.STRENGTH_POWER", "amount": 6}]),
        ],
    )
    pub_p1_no_str = _base_public(
        act=3,
        floor=15,
        room_type="Boss",
        hp=60,
        energy=3,
        enemies=[
            _enemy(0, "MONSTER.TEST_SUBJECT", 90, 111, [{"type": "Attack", "damage": 16, "hits": 1}],
                   powers=[{"id": "POWER.ADAPTABLE_POWER", "amount": 1}, {"id": "POWER.ENRAGE_POWER", "amount": 3}]),
        ],
    )
    pub_p2 = _base_public(
        act=3,
        floor=15,
        room_type="Boss",
        hp=60,
        energy=3,
        enemies=[
            _enemy(0, "MONSTER.TEST_SUBJECT", 180, 212, [{"type": "Attack", "damage": 11, "hits": 5}],
                   powers=[{"id": "POWER.ADAPTABLE_POWER", "amount": 1}, {"id": "POWER.PAINFUL_STABS_POWER", "amount": 1}]),
        ],
    )
    s_p1 = project(pub_p1, late_prompts=True, silent_cards_v67=True, resilient_v72=True).state
    s_p1_clean = project(pub_p1_no_str, late_prompts=True, silent_cards_v67=True, resilient_v72=True).state
    s_p2 = project(pub_p2, late_prompts=True, silent_cards_v67=True, resilient_v72=True).state

    # Permanent buff stays cheap in Phase 1; Ghost/Poison/Weak are expensive in P1 and cheap in P2!
    assert _resilient_potion_cost(s_p1, "DEXTERITY_POTION") < 1.5
    assert _resilient_potion_cost(s_p1, "GHOST_IN_A_JAR") > 6.0
    assert _resilient_potion_cost(s_p1, "POISON_POTION") > 6.0
    assert _resilient_potion_cost(s_p2, "GHOST_IN_A_JAR") < 1.5
    assert _resilient_potion_cost(s_p2, "POISON_POTION") < 1.5
    # ENRAGE-pumped Strength in Phase 1 is penalized cleanly.
    assert _act3_boss_adjustment(s_p1, neural_scale=True) < _act3_boss_adjustment(s_p1_clean, neural_scale=True)


def test_surgical_draft_v78_zero_act1_and_act23_counterfactual_rules():
    """surgical_draft_v78 leaves Act 1 strictly 0.0 and applies only proven Act 2-3 rules."""
    from sts2rl.strategy import _surgical_draft_v78_adjustment

    st_a1 = {
        "context": {"act": 1, "floor": 10},
        "player": {"deck": [{"id": "CARD.BLADE_DANCE", "type": "Skill"}, {"id": "CARD.CLOAK_AND_DAGGER", "type": "Skill"}]},
    }
    for cid, ctype in [("PIERCING_WAIL", "Skill"), ("ACCURACY", "Power"), ("PHANTOM_BLADES", "Power"), ("SKEWER", "Attack"), ("DASH", "Attack")]:
        assert _surgical_draft_v78_adjustment({"id": f"CARD.{cid}", "type": ctype}, st_a1) == 0.0

    st_a2 = {
        "context": {"act": 2, "floor": 7},
        "player": {
            "deck": [
                {"id": "CARD.BLADE_DANCE", "type": "Skill"},
                {"id": "CARD.CLOAK_AND_DAGGER", "type": "Skill"},
                *[{"id": "CARD.STRIKE_SILENT", "type": "Attack"} for _ in range(23)],
            ]
        },
    }
    assert _surgical_draft_v78_adjustment({"id": "CARD.PIERCING_WAIL", "type": "Skill"}, st_a2) == 3.0
    assert _surgical_draft_v78_adjustment({"id": "CARD.ACCURACY", "type": "Power"}, st_a2) > 3.5
    assert _surgical_draft_v78_adjustment({"id": "CARD.PHANTOM_BLADES", "type": "Power"}, st_a2) > 2.0
    assert _surgical_draft_v78_adjustment({"id": "CARD.SKEWER", "type": "Attack"}, st_a2) < -3.5
    assert _surgical_draft_v78_adjustment({"id": "CARD.POISONED_STAB", "type": "Attack"}, st_a2) < -2.5
    assert _surgical_draft_v78_adjustment({"id": "CARD.DASH", "type": "Attack"}, st_a2) < -3.0
    assert _surgical_draft_v78_adjustment({"id": "CARD.FLICK_FLACK", "type": "Attack"}, st_a2) < -0.5
    # Proven strong cards untouched!
    assert _surgical_draft_v78_adjustment({"id": "CARD.BUBBLE_BUBBLE", "type": "Skill"}, st_a2) == 0.0
    assert _surgical_draft_v78_adjustment({"id": "CARD.SNAKEBITE", "type": "Skill"}, st_a2) == 0.0
    assert _surgical_draft_v78_adjustment({"id": "CARD.DEADLY_POISON", "type": "Skill"}, st_a2) == 0.0
    assert _surgical_draft_v78_adjustment({"id": "CARD.KNIFE_TRAP", "type": "Skill"}, st_a2) == 0.0
    assert _surgical_draft_v78_adjustment({"id": "CARD.INFINITE_BLADES", "type": "Power"}, st_a2) == 0.0


def test_act1_elite_v79_flag_roundtrips_on_survival_router():
    """SurvivalRouter preserves opt-in act1_elite_v79 flag and defaults to False."""
    from sts2rl.survival_route import SurvivalRouter

    base_data = {
        "version": 2,
        "cells": {},
        "boss_coefficients": {"1": [0.0] * 7, "2": [0.0] * 7, "3": [0.0] * 7},
    }
    assert SurvivalRouter.from_data(base_data).act1_elite_v79 is False
    assert SurvivalRouter.from_data({**base_data, "act1_elite_v79": True}).act1_elite_v79 is True











