"""CPU checks for domain routing, encounter attribution and paired contrasts."""
from types import SimpleNamespace

import numpy as np

from schema15_crossover import Router, encounter_identity
from schema15_crossover_report import ARMS, contrasts, telemetry


def test_route_complete_decisions():
    def actor(tag):
        return SimpleNamespace(predict=lambda ds: (tag, ds[0]))
    router = Router(actor("macro"), actor("combat"))
    for macro in (True, False, False, True):
        d = SimpleNamespace(macro=macro)
        assert router.predict([d]) == ("macro" if macro else "combat", d)
    assert router.counts == {"macro": 2, "combat": 2}


def test_death_uses_second_boss_and_opening_roster():
    ctx = dict(boss=dict(id="FIRST"), second_boss_id="SECOND")
    row = dict(won=False, fights=[[3,16,"Boss","A+B",ctx]],
               last=[3,16,"Boss","B","combat_play",ctx], choices=[])
    assert telemetry(row)[0] == (3, "Boss2", "SECOND")
    row["fights"][0][2] = row["last"][2] = "Elite"
    assert telemetry(row)[0] == (3, "Elite", "A+B")


def test_factorial_sign_and_scaling():
    w = {k: np.zeros(192,dtype=np.int8) for k in ARMS}
    w["R0"][:] = 1
    w["EE"][:] = 1
    pairs,effects = contrasts(w)
    assert [r["pp"] for r in effects] == [50,-50,-100,50,50,100]
    assert all(r["low"] == r["high"] == r["pp"] for r in effects)
    assert next(r for r in pairs if r["arm"]=="R0" and r["ref"]=="00")["gains"] == 192

def test_cap_is_not_a_death():
    row = dict(won=False, capped=True, fights=[],
               last=[3,12,"Elite","A","combat_play",{}], choices=[])
    assert telemetry(row)[0] is None


def test_encounter_precedence_and_roster_fallback():
    board = dict(encounter_id="board", context={"encounter_id": "inner"},
                 enemies=[{"id": tag} for tag in ("MONSTER.Z", "FX", None, "MONSTER.A", "MONSTER.A")])
    state = dict(combat_state=board, encounter_id="state", context={"encounter_id": "outer"})
    for source, expected in [(board, "board"), (state, "state"),
                             (board["context"], "inner"), (state["context"], "outer")]:
        assert encounter_identity(state) == expected
        del source["encounter_id"]
    assert encounter_identity(state) == encounter_identity(board) == "MONSTER.A+MONSTER.A+MONSTER.Z"
    assert encounter_identity({}) is None
