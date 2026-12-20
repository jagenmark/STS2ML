from itertools import product
from ..forecast import forecast, legal_moves, MACHINES
from ..manifest import ENUMS
from ..projection import resolve
from ..calc import values
from .fixtures import view
from .test_combat import foe, state


def test_catalog_and_cycles():
    assert len(MACHINES) == 117
    for moves in MACHINES.values():
        for name, rule in moves.items():
            assert name in ENUMS["move"]
            for target, _, _ in rule.get("next", ()):
                assert target in moves
                for kind in moves[target]["intent"]:
                    if kind != "Hidden":
                        resolve(kind, "INTENT")
    for species, cycle in (
        ("QUEEN", ("ENRAGE_MOVE", "OFF_WITH_YOUR_HEAD_MOVE", "EXECUTION_MOVE")),
        ("AEONGLASS", ("EBB_MOVE", "EYE_LASERS_MOVE", "INCREASING_INTENSITY_MOVE")),
        ("CEREMONIAL_BEAST", ("BEAST_CRY_MOVE", "STOMP_MOVE", "CRUSH_MOVE")),
    ):
        for i, move in enumerate(cycle):
            assert legal_moves("MONSTER." + species, [move]) == (cycle[(i + 1) % 3],)
    assert legal_moves("MONSTER.CEREMONIAL_BEAST", ["STUN_MOVE"]) == ("BEAST_CRY_MOVE",)
    assert legal_moves("MONSTER.QUEEN", ["YOU_ARE_MINE_MOVE"]) is None
    assert legal_moves("MONSTER.QUEEN", ["YOU_ARE_MINE_MOVE"], amalgam_dead=True) == (
        "OFF_WITH_YOUR_HEAD_MOVE",
    )
    assert legal_moves("MONSTER.QUEEN", ["YOU_ARE_MINE_MOVE"], amalgam_dead=False) == (
        "BURN_BRIGHT_FOR_ME_MOVE",
    )


def test_exhaustive_cooldown_and_consecutive():
    fly = ("VULNERABLE_SPORES_MOVE", "FRAIL_SPORES_MOVE", "SMASH_MOVE")
    fossil = ("TACKLE_MOVE", "LATCH_MOVE", "LASH_MOVE")
    for n in range(1, 6):
        for history in product(fly, repeat=n):
            expected = tuple(sorted(m for m, t in zip(fly, (3, 2, 1)) if m not in history[-t:]))
            assert legal_moves("MONSTER.FLYCONID", history, complete=True) == (expected or None)
        for history in product(fossil, repeat=n):
            expected = tuple(sorted(m for m in fossil if history[-2:] != (m, m)))
            assert legal_moves("MONSTER.FOSSIL_STALKER", history, complete=True) == expected
    assert legal_moves("MONSTER.FOSSIL_STALKER", ["LATCH_MOVE"]) is None
    assert legal_moves("MONSTER.FLYCONID", ["SMASH_MOVE"]) is None
    assert legal_moves("MONSTER.TWO_TAILED_RAT", ["HIDDEN"]) is None


def test_projection_and_private_invariance():
    s = state(dict(foe(1, 80, 10, 2), id="MONSTER.AEONGLASS"))
    d = view(s, calculate=True)
    assert len(d.board) == len(view(s).board)
    assert d.board[1].fields["forecast_valid"]
    leaf = next(c for c in d.board[1].children if c.role == "enemy_forecast")
    assert not leaf.children and leaf.fields["certain"] and leaf.fields["max_hits"] == 0
    assert values(d.menu[0])["calc.incoming_damage"] == 20
    s.update(seed=777, rng_state="private", future_ids=["x"])
    assert view(s, calculate=True) == d
    s["enemies"][0]["intents"] = [dict(type="Attack", damage=22, hits=1), dict(type="Defend")]
    (prediction,) = forecast(s, 0)
    assert prediction.fields["min_hits"] == prediction.fields["max_hits"] == 2
    assert prediction.fields["min_base_damage"] == 22
    assert "max_damage" not in prediction.fields
    s["enemies"][0]["intents"] = [dict(type="Unknown")]
    assert not view(s, calculate=True).board[1].fields["forecast_valid"]
    s["enemies"][0]["hp"] = 0
    assert forecast(s, 0) == ()
    s["enemies"][0]["is_reviving"] = True
    assert forecast(s, 0) is None


def test_ambiguous_matching_and_missing_history():
    enemy = dict(foe(1, 40, 12, 1), id="MONSTER.FOSSIL_STALKER")
    s = dict(state(enemy), round=2)
    assert forecast(s, 0) is None
    s["public_combat_history"] = [dict(round=1, enemies=[enemy])]
    candidates = forecast(s, 0)
    assert {f.move for f in candidates} == {"TACKLE_MOVE", "LASH_MOVE"}
    assert not any(f.fields["certain"] for f in candidates)
    s["public_combat_history"][0]["enemies"].append(dict(enemy, index=2))
    assert forecast(s, 0) is None


def test_contradictory_history_and_phase():
    enemy = dict(foe(1, 80, 10, 2), id="MONSTER.AEONGLASS")
    s = dict(state(enemy), round=2, public_combat_history=[dict(round=1, enemies=[enemy])])
    assert forecast(s, 0) is None
    queen = dict(foe(1, 100), id="MONSTER.QUEEN", intents=[dict(type="Debuff")])
    assert forecast(state(queen), 0) is None
    for hp, move in [(0, "OFF_WITH_YOUR_HEAD_MOVE"), (50, "BURN_BRIGHT_FOR_ME_MOVE")]:
        ally = dict(foe(2, hp), id="MONSTER.TORCH_HEAD_AMALGAM")
        for enemies in [(queen, ally), (ally, queen)]:
            (candidate,) = forecast(state(*enemies), enemies.index(queen))
            assert candidate.move == move and candidate.fields["certain"]


def test_waterfall_giant_explosion_is_terminal():
    species = "MONSTER.WATERFALL_GIANT"
    assert legal_moves(species, ["ABOUT_TO_BLOW_MOVE"]) == ("EXPLODE_MOVE",)
    assert legal_moves(species, ["EXPLODE_MOVE"]) == ()
    e = dict(foe(0, 40), id=species, intents=[dict(type="DeathBlow")])
    assert forecast(state(e), 0) == ()
    row = view(state(e), calculate=True).board[1]
    assert row.fields["forecast_valid"]
    assert not any(c.role == "enemy_forecast" for c in row.children)
