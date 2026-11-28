"""Public before/after receipts from the pinned v0.111.0 native host."""

from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from sts2rl.combat_search_v2.integration import _after_draw_prompt, _board, _difference, _positions
from sts2rl.combat_search_v2.state import power, project, root_move
from sts2rl.combat_search_v2.transitions import admission, advance, card_supported


FIXTURE = Path(__file__).parent / "fixtures/card_fidelity_v91b_native.json"


@pytest.fixture(scope="module")
def cases():
    return json.loads(FIXTURE.read_bytes())["cases"]


def projected(public, *, enabled=True, resilient=True):
    board = project(public, late_prompts=True, silent_cards_v67=True, resilient_v72=resilient,
                    encounters_complete_v91=True, combat_bugs_v91b=True, card_fidelity_v91b=enabled)
    return replace(board, state=replace(board.state, late=True, facing=0, preview_facing=0))


def play(case, **options):
    board = projected(case["before"], **options)
    return board.state, advance(board.state, root_move(board, **case["action"]))


def test_ultimate_defend_uses_native_hand_preview_once(cases):
    # a264f5f70e6d02e8, round 3 after both Footwork plays.
    case = cases["ultimate-defend"]
    before, result = play(case)
    assert power(before.powers, "DEXTERITY") == 5
    assert before.block == 4
    assert result.block == case["after"]["player"]["block"] == 20
    assert play(case, enabled=False)[1].block == 25


def test_generic_attack_uses_native_strength_preview_once(cases):
    case = cases["strength"]
    before, result = play(case)
    assert power(before.powers, "STRENGTH") == 2
    assert before.enemies[0].hp - result.enemies[0].hp == 7
    assert result.enemies[0].hp == case["after"]["enemies"][0]["hp"]
    assert play(case, enabled=False)[1].enemies[0].hp == result.enemies[0].hp - 2


def test_capture_spirit_loses_hp_and_creates_four_souls(cases):
    # 959607ce2c609d4d, round 1.
    case = cases["capture"]
    p = projected(case["before"], resilient=False)
    variant = p.state.hand[case["action"]["args"]["card_index"]].variant
    assert card_supported(variant, card_fidelity_v91b=True)
    assert not card_supported(variant)
    before, result = play(case, resilient=False)
    assert before.enemies[1].hp == 209 and result.enemies[1].hp == 205
    assert sum(v.name == "SOUL" for v in result.draw) - sum(v.name == "SOUL" for v in before.draw) == 4
    native = projected(case["after"], resilient=False).state
    assert _board(result) == _board(native)
    assert _positions(result) == _positions(native)


@pytest.mark.parametrize("name,draws", [("finesse-vambrace", 1), ("soul", 2)])
def test_qualified_single_card_draw_uses_native_count(cases, name, draws):
    case = cases[name]
    root = projected(case["before"], resilient=False)
    assert admission(root) is None
    before, result = play(case, resilient=False)
    assert result.boundary.reason == "draw"
    assert result.boundary.count == draws == len(case["after"]["hand"]) - len(case["before"]["hand"]) + 1
    if name == "finesse-vambrace":
        assert power(before.powers, "DEXTERITY") == power(before.powers, "FRAIL") == 1
        assert before.relics[0].status == "Active"
        assert result.block - before.block == case["after"]["player"]["block"] - before.block == 7
        assert result.relics[0].status == case["after"]["player"]["relics"][0]["status"]
    else:
        assert "CARD.SOUL" in [c["id"] for c in case["after"]["exhaust_pile"]]


def test_unqualified_flash_of_steel_draw_is_explicitly_unresolved(cases):
    case = cases["flash"]
    before, result = play(case)
    assert len(case["after"]["hand"]) == len(before.hand)
    assert result.boundary.reason == "unqualified draw/FLASH_OF_STEEL"
    assert result.draw == before.draw


@pytest.mark.parametrize("resilient", [False, True])
def test_active_stone_calendar_with_null_counter_stops_before_enemy_actions(cases, resilient):
    # CSV41DEV_SEEDED_0242, Act 2 floor 16 round 7.
    case = cases["stone"]
    before, result = play(case, resilient=resilient)
    calendar = next(r for r in before.relics if r.name == "STONE_CALENDAR")
    assert (before.floor, before.round, calendar.counter, calendar.status) == (16, 7, None, "Active")
    assert case["before"]["player"]["relics"][2]["vars"]["Damage"] == 52
    assert case["after"]["decision"] == "card_reward" and case["after"]["player"]["hp"] == before.hp
    assert result.boundary.reason == "stone calendar damage"
    assert result.enemies == before.enemies


def test_dagger_throw_counts_pen_nib_before_draw_and_once_across_selection(cases):
    # CSV41DEV_DEFAULT_0174, Act 1 floor 12 round 3.
    case = cases["pen-nib"]
    before, pending = play(case, resilient=False)
    assert (before.floor, before.round, before.relics[-1].counter) == (12, 3, 2)
    assert (pending.boundary.reason, pending.relics[-1].counter) == ("draw", 3)
    assert case["after"]["combat_state"]["player"]["relics"][-1]["counter"] == 3
    resumed = _after_draw_prompt(pending, case["after"])
    assert resumed is not None
    selection = case["after_selection"]
    native_prompt = projected(case["after"], resilient=False)
    selected = advance(resumed, root_move(native_prompt, **selection["action"]))
    assert selected.relics[-1].counter == 3
    assert not _difference(selected, projected(selection["after"], resilient=False).state)


@pytest.mark.parametrize("base,combat_fixes", [("4f3037b", True), ("5312afd", False)])
def test_card_flag_off_keeps_frozen_planner_bits(tmp_path, base, combat_fixes):
    root = FIXTURE.parents[2]
    archive = subprocess.check_output(["git", "archive", "--format=zip", base, "src"], cwd=root)
    with ZipFile(BytesIO(archive)) as source:
        source.extractall(tmp_path)
    script = """
from dataclasses import asdict, replace
import json
from pathlib import Path
from struct import pack
import sys

from sts2rl.combat_search_v2.integration import CombatSearchV2
from sts2rl.combat_search_v2.planner import Config, search
from sts2rl.combat_search_v2.state import project, root_move
from sts2rl.native import legal_actions

cases = json.loads(Path(sys.argv[1]).read_bytes())['cases']
frozen = dict(encounters_complete_v91=True, combat_bugs_v91b=True) if sys.argv[2] == 'True' else {}
config = Config(silent_cards_v67=True, resilient_search_v72=True, v61_boss_safe=True,
                kaiser_v63=True, draw_pimc_v68=True, value_v68=True, uncertified_pass_v85=True, **frozen)
rows = []
for case in cases.values():
    public = case['before']
    board = project(public, late_prompts=True, silent_cards_v67=True, resilient_v72=True, **frozen)
    board = replace(board, state=replace(board.state, late=True, kaiser_v63=True, v61_rules=True))
    moves = tuple(root_move(board, a.kind, a.args) for a in legal_actions(public))
    result = search(board, moves, moves[0], config)
    rows.append([asdict(result.choice), result.fallback, result.uncertified_pass_reason,
                 result.attempts, result.duplicates, result.boundary_counts,
                 [pack('!id', *score).hex() if score is not None else None for score in result.root_scores]])
CombatSearchV2(config, record=True).write(Path.cwd())
metadata = json.loads(Path('combat-search-v2.jsonl').read_text(encoding='utf-8').splitlines()[0])
print(json.dumps([metadata, rows], sort_keys=True))
"""

    def trace(source):
        env = {**os.environ, "PYTHONPATH": str(source), "STS2RL_PYTHON_KERNELS": "1"}
        return subprocess.check_output([sys.executable, "-c", script, str(FIXTURE), str(combat_fixes)],
                                       cwd=tmp_path, env=env)

    assert trace(root / "src") == trace(tmp_path / "src")
