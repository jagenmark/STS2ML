"""Contract tests. Set S15_HOST_TEST=1 to run the separate live-host comparison."""

from collections import Counter
from contextlib import closing
from dataclasses import replace
import os
import shutil
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import pytest

from .. import bundle, coverage_gate as gate, trace
from ..benchmark import stats
from ..calc import values
from ..calc_combat import Body, Fight, Hit, Play, coupled_search
from ..fast_search import build
from ..forecast import forecast
from ..projection import project
from ..row_cache import Rows
from ..staging import stage
from .fixtures import selector, commands


@pytest.fixture
def work():
    with TemporaryDirectory() as folder:
        yield Path(folder)


def test_bundle_rejects_modified_copy(work):
    folder = work / bundle.NAME
    folder.mkdir()
    (folder / "sequence.json").write_text("{}")
    with pytest.raises(ValueError, match="Unverified"):
        bundle.verify(folder)
    if (bundle.ROOT / bundle.NAME).is_dir():
        assert bundle.verify(bundle.ROOT / bundle.NAME).is_file()


@pytest.mark.parametrize(
    "caller,ident,level,key,value",
    [
        ("TyrannyPower", "POWER.TYRANNY_POWER", None, "strength", 0),
        ("ToastyMittens", "RELIC.TOASTY_MITTENS", None, "strength", 1),
        ("DualWield", "CARD.DUAL_WIELD", 0, "copies", 1),
        ("DualWield", "CARD.DUAL_WIELD", 1, "copies", 2),
    ],
)
def test_decode_and_join(caller, ident, level, key, value):
    state = dict(selector(), max_select=1)
    raw = dict(
        entry="FromHand",
        caller=caller,
        id=ident,
        family=ident.split(".")[0],
        amounts={key: value, "count": 1},
        level=level,
        min=1,
        max=1,
        options=[c["id"] for c in state["cards"]],
    )
    source = trace.decode(raw, state)
    decision = project(state, commands(state), calculate=True, selection_source=source)
    assert values(decision.menu[0])["selection." + key] == value
    for bad in (dict(max=2), dict(family="EVENT"), dict(options=[]), dict(caller="Unknown")):
        with pytest.raises(ValueError):
            trace.decode(raw | bad, state)


def test_transcript_rejects_drift_and_missing_metadata():
    control = dict(key="abc", state=selector(), pick=0)
    candidate = dict(control, source={"entry": "FromHand"})
    assert trace.prove([control], [candidate])["selectors"] == 1
    for bad in (dict(pick=1), dict(key="def"), dict(source=None)):
        with pytest.raises(ValueError):
            trace.prove([control], [candidate | bad])


def test_summary_and_timer_percentiles():
    counts = Counter(correct=95, false=1)
    counts["mask:cap"] = 4
    summary = gate.summarize(counts)
    assert summary["rate"] == 0.95 and summary["false"] == 1 and summary["mask_rate"] == 0.04
    samples = [(False, 3, (0, 1000, 3000, 6000))] * 99 + [
        (False, 5, (0, 1, 2, 90000)),
        (True, 2, (0, 10, 20, 30)),
    ]
    result = stats(samples)
    assert result["combat"]["total"]["p99"] == 6
    assert result["combat"]["board_max"] == 5
    assert result["macro"]["calc"]["mean"] == 0.01


def test_forecast_opening_in_history():
    foe = dict(id="MONSTER.SHRINKER_BEETLE", hp=30, intents=[dict(type="Attack", base_damage=8)])
    state = dict(enemies=[foe], round=2, public_combat_history=[dict(round=2, enemies=[foe])])
    assert forecast(state, 0)[0].move == "STOMP_MOVE"
    foe.update(id="MONSTER.FUZZY_WURM_CRAWLER", intents=[dict(type="Attack", base_damage=6)])
    state.update(round=1, public_combat_history=[])
    assert forecast(state, 0)[0].move == "INHALE"


def test_corrupt_prediction_and_cache(monkeypatch):
    state = selector()
    actions = tuple(commands(state))
    row = dict(
        actions=actions,
        state=state,
        pick=0,
        source=None,
        answers=[
            ("macro", "selection.copies", 1, False),
            ("macro", "selection.copies", None, False),
        ],
    )
    monkeypatch.setattr(gate, "guard", lambda: None)
    result = gate.evaluate([row])
    assert len(result["errors"]) == 2 and not result["passed"]["macro:hidden"]
    cache = Rows(trace._canonical)
    d = project(state, actions, calculate=True, cache=cache)
    rows = [r.live for root in (*d.board, *d.menu) for r in root.walk()]
    assert stage(rows) == cache.pack(rows) == cache.pack(rows)


@pytest.mark.skipif(
    sys.platform != "win32" or not shutil.which("g++"), reason="Helmer compiler required"
)
def test_native_bfs_and_fallback(work):
    with closing(build(work)) as fast:
        f = Fight(Body(12), (Body(9), Body(6, 2)), ((Hit(9, "capped", 9),), ()), energy=3)
        attack = tuple(Play(1, 1, targets=(j,), amounts=(6,), preview=True) for j in range(2))
        cards = (attack, attack, (Play(1, 0, block=5),), (Play(0, 0, draw=1),))
        for cap in (1, 3, 7, 192):
            assert fast(f, cards, cap=cap) == coupled_search(f, cards, cap=cap)
        assert fast.hits == 4
        special = replace(f, free=(1, 0, 0))
        assert fast(special, cards) == coupled_search(special, cards)
        assert fast.fallback == 1


@pytest.mark.skipif(os.getenv("S15_HOST_TEST") != "1", reason="Explicit single-host test")
def test_host_roundtrip():
    trace.ART.mkdir(exist_ok=True)
    candidate = trace.collect(bundle, trace.SEEDS[:1], limit=16)
    baseline = trace.collect(bundle.baseline, trace.SEEDS[:1], limit=16)
    assert trace.prove(baseline, candidate)["selectors"] >= 2
    probes = trace.selector_probes(bundle)
    assert trace.prove(trace.selector_probes(bundle.baseline), probes)["selectors"] == 4
    extra = trace.stress(bundle)
    assert trace.prove(trace.stress(bundle.baseline), extra)["selectors"] == 1
    assert len(extra[-1]["teacher"]["actions"]) == 990


@pytest.mark.skipif(not (trace.ART / "stress.json.gz").is_file(), reason="Frozen panel required")
def test_frozen_claims():
    report = gate.evaluate(gate.panel())
    assert not report["errors"]
    for k, v in report["scores"].items():
        assert report["passed"][k], (k, v)
    assert report["scores"]["hand_witness:decidable"]["n"] > 0
    assert report["scores"]["hand:coupled"]["n"] > 0
    assert report["selectors"]["FromDeckForRemoval/AMALGAMATOR"] == 1


def test_required_claim_inventory_and_independent_witness():
    from ..oracle import execute_witness

    rows = gate.panel()
    missing = "action/calc.damage:decidable"
    row = next(
        r
        for r in rows
        if any(k == "calc.hand_can_kill_all" and v for _, k, v, _ in r["answers"])
        and len([c for c in r["state"]["hand"] if c["id"] == "CARD.STRIKE_SILENT"]) == 1
    )
    captured = {}

    def corrupt(*args, **kwargs):
        result = coupled_search(*args, **kwargs)
        path = result.witnesses["hand_can_kill_all"]
        captured["path"] = path
        return replace(result, witnesses=dict(result.witnesses, hand_can_kill_all=()))

    report = gate.evaluate([row], search=corrupt)
    assert missing in gate.REQUIRED and not report["passed"][missing]
    assert report["scores"][missing]["n"] == 0
    assert report["scores"]["hand/calc.hand_can_kill_all:decidable"]["correct"] == 1
    assert report["scores"]["hand_witness:decidable"]["false"] == 1
    assert any(e[1] == "hand_witness" for e in report["errors"])
    path = captured["path"]
    assert execute_witness(row, path)
    assert not execute_witness(row, path + path)
    assert not execute_witness(row, (replace(path[0], targets=(99,)),))
    assert not execute_witness(row, (replace(path[0], amounts=(999,)),))
    assert not execute_witness(dict(row, state=dict(row["state"], energy=0)), path)
    stronger = dict(row["state"], enemies=[dict(row["state"]["enemies"][0], hp=10)])
    assert not execute_witness(dict(row, state=stronger), path + path)


def test_execution_sources_are_named_and_content_bound(tmp_path):
    from ..manifest import EXECUTION_FILES, HERE, execution_fingerprint

    required = {
        "search.cpp",
        "native.cpp",
        "forest.h",
        "native_stage.h",
        "native_projection.h",
        "route_kernel.h",
        "schema15_native.cpp",
        "fast_search.py",
        "accelerated.py",
        "model.py",
        "packed_batch.py",
        "packed_credit.py",
        "export.py",
    }
    assert required <= set(EXECUTION_FILES)
    for name in EXECUTION_FILES:
        shutil.copyfile(HERE / name, tmp_path / name)
    expected = execution_fingerprint()
    assert execution_fingerprint(tmp_path) == expected
    for name in required:
        with (tmp_path / name).open("ab") as f:
            f.write(b"\n")
        assert execution_fingerprint(tmp_path) != expected
        shutil.copyfile(HERE / name, tmp_path / name)


def test_fixed_witness_rejects_unsupported_mechanics_and_uses_public_offsets():
    from ..oracle import execute_witness

    strike = dict(
        id="CARD.STRIKE_SILENT",
        type="Attack",
        cost=1,
        can_play=True,
        damage_by_target=[dict(target_index=1, damage=6)],
    )
    defend = dict(id="CARD.DEFEND_SILENT", type="Skill", cost=1, can_play=True)
    enemy = dict(hp=6)
    state = dict(energy=2, hand=[defend, strike], enemies=[dict(hp=0), enemy])
    teacher = dict(
        actions=[
            dict(kind="play_card", args=dict(card_index=0)),
            dict(kind="play_card", args=dict(card_index=1, target_index=1)),
        ]
    )
    path = (Play(1, 0, key=defend["id"]), Play(1, 1, targets=(0,), amounts=(6,), key=strike["id"]))

    def check(**changes):
        return execute_witness(dict(state=state | changes, teacher=teacher), path)

    assert check()
    for power in ("BUFFER", "INTANGIBLE", "MINION", "THORNS"):
        assert not check(
            enemies=[dict(hp=0), dict(enemy, powers=[dict(id=f"POWER.{power}_POWER")])]
        )
    assert not check(enemies=[dict(hp=0), dict(enemy, is_secondary=True)])
    assert not check(player_powers=[dict(id="POWER.FREE_SKILL_POWER")])
    assert not check(hand=[defend, dict(strike, target_type="AllEnemies")])
    assert not check(hand=[dict(defend, pre_waiver_cost=2), strike])
    assert not check(hand=[defend, dict(strike, damage_by_target=None)])
    assert not check(hand=[defend, dict(strike, index=-1)])
    assert not check(enemies=[dict(hp=0), dict(enemy, index=None)])
