"""CPU checks for domain routing, encounter attribution and paired contrasts."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import schema15_crossover as cross
from schema15_crossover import Router, encounter_identity
from schema15_crossover_report import ARMS, contrasts, telemetry
from schema15.distill_collect import Addresses, Dual
from schema15.native_actor import DLL, NativeActor, Staged
from schema15.tests.fixtures import commands, event, fight


def test_game_stages_only_exact_native_pair_and_dual(monkeypatch):
    class OtherDual(Dual):
        pass

    class OtherActor(NativeActor):
        pass

    def actor(tag, cls=NativeActor):
        a = object.__new__(cls)
        a.predict = lambda ds: (tag, ds[0])
        return a

    monkeypatch.setattr(cross, "actors", dict(M=actor("M"), C=actor("C"), X=actor("X", OtherActor)),
                        raising=False)
    monkeypatch.setattr(Staged, "accelerated", lambda d, cache: (d, cache))

    def run(trace, router, seed, index):
        for macro, tag in zip((True, False), arm):
            d = SimpleNamespace(macro=macro)
            trace.start()
            expected = (d, dual.cache) if staged else d
            assert router.predict([d]) == (tag, expected)
        return dict(steps=2, capped=False)

    monkeypatch.setattr(cross.ev, "run_game", run)
    for cls, arm, staged in [(Dual, "MC", True), (OtherDual, "MC", False),
                             (Dual, "XC", False), (Dual, "MX", False)]:
        dual = object.__new__(cls)
        dual.start = lambda: setattr(dual, "cache", object())
        assert cross.game(dual, arm, "fixture", 0)["routed"] == {"macro": 1, "combat": 1}


def test_game_preserves_staging_failure_and_step_check(monkeypatch):
    dual = object.__new__(Dual)
    dual.cache = object()
    monkeypatch.setattr(cross, "actors", {"A": object.__new__(NativeActor)}, raising=False)

    def fail(d, cache):
        raise ValueError("invalid input")

    monkeypatch.setattr(Staged, "accelerated", fail)
    monkeypatch.setattr(cross.ev, "run_game", lambda t, r, *args: r.predict([SimpleNamespace(macro=True)]))
    with pytest.raises(ValueError, match="invalid input"):
        cross.game(dual, "AA", "fixture", 0)
    monkeypatch.setattr(cross.ev, "run_game", lambda *args: dict(steps=1, capped=False))
    with pytest.raises(ValueError, match="fixture"):
        cross.game(dual, "AA", "fixture", 0)


@pytest.mark.skipif(not DLL.exists(), reason="Requires built Schema 15 native actor")
def test_game_native_parity(monkeypatch):
    ev = cross.ev
    with ev.torch.random.fork_rng(devices=[]):
        ev.torch.manual_seed(515)
        actor = NativeActor(ev.export_actor(ev.Actor(ev.SHAPES[1]).eval(), bf16=True))
    dual = object.__new__(Dual)
    monkeypatch.setattr(cross, "actors", {"A": actor}, raising=False)

    def run(trace, router, seed, index):
        dual.cache = Addresses(json.dumps)
        for state in (fight(), event()):
            d = cross.project_student(state, commands(state), mode=1, cache=dual.cache, calculate=True)
            expected, actual = actor.predict([d]), router.predict([d])
            for field in ("logits", "probabilities", "legal"):
                np.testing.assert_array_equal(getattr(expected, field), getattr(actual, field))
        return dict(steps=2, capped=False)

    monkeypatch.setattr(ev, "run_game", run)
    assert cross.game(dual, "AA", "fixture", 0)["routed"] == {"macro": 1, "combat": 1}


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
