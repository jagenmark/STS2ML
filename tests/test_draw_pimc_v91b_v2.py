"""Transition, pairing, and certification regressions for draw v91b v2."""

from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from sts2rl.combat_search_v2 import draw_pimc_v2 as pimc
from sts2rl.combat_search_v2.planner import Config, _Search, search
from sts2rl.combat_search_v2.integration import _positions
from sts2rl.combat_search_v2.state import END_TURN, Card, DrawEffect, Effect, Intent, Move, Play, Prompt, Relic, Variant, project, root_move
from sts2rl.combat_search_v2.transitions import _discard_cards, _drain, advance, draw, legal
from sts2rl.combat_search_v2.value import SURVIVED, UNRESOLVED, VICTORY
from test_combat_search_v2 import ADRENALINE, STRIKE, SURVIVOR, card, view
from test_combat_v91b import combat, monster

STR = Variant("STRIKE_SILENT", "Attack", 1, "AnyEnemy")
DEF = Variant("DEFEND_SILENT", "Skill", 1, "Self")
ADR = Variant("ADRENALINE", "Skill", 0, "Self", keywords=("Exhaust",))
ESC = Variant("ESCAPE_PLAN", "Skill", 0, "Self")
FIN = Variant("FINESSE", "Skill", 0, "Self", stats=(("block", 9), ("cards", 1)))
CAP = Variant("CAPTURE_SPIRIT", "Skill", 1, "AnyEnemy", 1, stats=(("cards", 4), ("damage", 4)))
CONFIG = Config(card_fidelity_v91b=True, draw_select_v91b_v2=True, silent_cards_v67=True,
                resilient_search_v72=True, draw_pimc_v68=True)


def fight(*, hand=(), draw=(), discard=(), relics=(), **kwargs):
    foe = monster("ENTOMANCER", 100, (Intent("Attack", 8),), block=6)
    defaults = dict(card_fidelity_v91b=True, draw_select_v91b_v2=True)
    return replace(combat(foe, hand=hand, **{**defaults, **kwargs}), draw=tuple(sorted(draw)),
                   discard=tuple(sorted(discard)), relics=relics)


def test_capture_spirit_requires_card_fidelity_and_creates_souls():
    state = fight(hand=(CAP, STR, STR), draw=(STR, DEF), powers=(("STRENGTH", 7),))
    result = advance(state, Move("play_card", 0, 0))
    assert not result.boundary and result.enemies[0].hp == 96 and result.enemies[0].block == 6
    assert result.hand == state.hand[1:]
    assert [v.name for v in result.draw].count("SOUL") == 4
    assert result.energy == state.energy - 1
    old_cards = advance(replace(state, card_fidelity_v91b=False), Move("play_card", 0, 0))
    assert old_cards.boundary.reason == "unqualified draw"
    assert all(v.name != "SOUL" for v in old_cards.draw)


def test_finesse_has_nine_block_before_reveal_and_vambrace_is_consumed():
    initial = fight(hand=(FIN, STR, STR), draw=(STR, DEF), block=7, powers=(("DEXTERITY", 5),))
    state = advance(initial, Move("play_card", 0))
    assert state.block == 16 and state.boundary.draw_effect.source == "FINESSE"
    assert [c.variant for c in state.hand] == [STR, STR] and state.draw == initial.draw
    vambrace = Relic("VAMBRACE", None, False, (), "Active")
    doubled = advance(replace(initial, relics=(vambrace,)), Move("play_card", 0))
    assert doubled.block == 25 and doubled.relics[0].status == "Normal"


@pytest.mark.parametrize("from_discard", [False, True])
def test_reveal_commits_zone_and_void_before_a_terminal_draw_hook(from_discard):
    void = Variant("VOID", "Status", -1, "None", stats=(("energy", 1),))
    pile = (void,)
    state = replace(fight(draw=() if from_discard else pile, discard=pile if from_discard else (),
                          powers=(("SPEEDSTER", 2),)), enemies=(monster("ENTOMANCER", 1, (Intent("Buff"),)),))
    known = draw(state, 1, source="FINESSE")
    assert known.outcome == "victory" and not known.draw and not known.discard
    assert len(known.hand) == 1 and known.hand[0].variant == void and known.energy == 2
    mixed = replace(state, **{"discard" if from_discard else "draw": tuple(sorted((STR, void)))})
    suspense = draw(mixed, 1, source="FINESSE")
    result, cursor = pimc.realization(suspense, (0.0,), forced_index=1)
    assert result.outcome == "victory" and result.draw == (STR,) and not result.discard
    assert result.hand == known.hand and result.energy == known.energy and cursor == 1


def test_free_skill_cost_and_stats_survive_public_reveal():
    block = Variant("FINESSE", "Skill", 2, "Self", stats=(("block", 9), ("cards", 1)))
    state = draw(fight(draw=(block,), powers=(("FREE_SKILL", 1),)), 1, source="FINESSE", expertise=True)
    drawn = state.hand[0].variant
    assert drawn.cost == 0 and drawn.free_skill_cost == 2 and drawn.stats == block.stats
    assert drawn.flags == ("retain_this_turn",)
    unstamped = draw(fight(draw=(block,), powers=(("CONFUSED", 1),)), 1, source="FINESSE")
    assert unstamped.boundary.reason == "unqualified card reveal" and not unstamped.hand


@pytest.mark.parametrize("first,expected", [(0, 7), (1, 1)])
def test_escape_plan_iron_club_vambrace_resume_afterimage_and_counters(first, expected):
    club = Relic("IRON_CLUB", 3, False, (("cards", 4),), "Active")
    vambrace = Relic("VAMBRACE", None, False, (), "Active")
    fork = Relic("TUNING_FORK", 0, False, (("cards", 4),), "Normal")
    initial = fight(hand=(ESC,), draw=(STR, DEF, DEF), relics=(club, vambrace, fork),
                    powers=(("AFTERIMAGE", 1),))
    boundary = advance(initial, Move("play_card", 0))
    assert boundary.boundary.draw_effect.source == "ESCAPE_PLAN"
    # Choose a Skill after the first reveal regardless of which card it was.
    final, cursor = pimc.realization(boundary, (0.0, 0.0), forced_index=0 if first == 0 else 2)
    assert final.block == expected and cursor == (2 if first == 0 else 1)
    assert [r.counter for r in final.relics] == [0, None, 1]
    assert final.relics[1].status == ("Normal" if first == 0 else "Active")
    assert not final.queue and not final.boundary and final.discard == (ESC,)


def test_iron_club_resume_keeps_queued_escape_plan_replay():
    club = Relic("IRON_CLUB", 3, False, (("cards", 4),), "Active")
    state = fight(hand=(ESC,), draw=(STR, STR, DEF, DEF), relics=(club,),
                  powers=(("AFTERIMAGE", 1), ("DUPLICATION", 1)))
    pending = advance(state, Move("play_card", 0))
    final, cursor = pimc.realization(pending, (0.99, 0.0, 0.0))
    assert cursor == 3 and final.block == 5 and final.relics[0].counter == 1
    assert [c.variant for c in final.hand] == [STR, DEF, DEF]
    assert final.discard == (ESC,) and not final.queue and not final.play and not final.boundary


def test_exact_support_weights_and_unresolved_mass_use_the_same_utility(monkeypatch):
    initial = fight(draw=(STR, STR, STR, DEF))
    pending = draw(initial, 1, source="FINESSE")
    solver = pimc.DrawDecision(initial, CONFIG, None, False)
    calls = []

    def known(state, scenario, cursor, budget):
        calls.append(state.hand[-1].variant)
        return (VICTORY, 8.0) if state.hand[-1].variant == DEF else (SURVIVED, 4.0)

    monkeypatch.setattr(solver, "_beam", known)
    score, duplicate = solver.evaluate((pending, replace(pending, next_slot=50)))
    assert score == duplicate == pimc.DrawEstimate((SURVIVED, 5.0), 0, 4, True)
    assert calls == [DEF, STR] and solver.cache_hits == 1
    broken = pimc.DrawDecision(initial, CONFIG, None, False)
    monkeypatch.setattr(broken, "_beam", lambda state, *_: (VICTORY, 8.0) if state.hand[-1].variant == DEF else None)
    score, = broken.evaluate((pending,))
    assert score.score[0] == UNRESOLVED and score.unresolved == 3 and score.mass == 4


def test_duplicate_strikes_share_iron_club_continuations_and_slot_dispatch():
    club = Relic("IRON_CLUB", 3, False, (("cards", 4),), "Active")
    state = fight(hand=(STR, STR, DEF), draw=(STR, DEF), relics=(club,))
    pending = [advance(state, Move("play_card", slot, 0)) for slot in (0, 1)]
    assert pending[0].hand[0].slot == 1 and pending[1].hand[0].slot == 0
    assert pimc.equivalent(pending[0]) == pimc.equivalent(pending[1])
    solver = pimc.DrawDecision(state, CONFIG, None, False)
    first, second = solver.evaluate(pending)
    assert first == second and first.unresolved == 0 and solver.cache_hits > 0
    assert 0 < solver.advances <= pimc.DECISION_ADVANCES


def test_skip_and_nightmare_are_retained_and_sly_order_is_distinct():
    a = replace(STR, keywords=("Sly",))
    b = replace(DEF, keywords=("Sly",))
    state = fight(hand=(a, b, a, b, STR, DEF, STR, DEF, STR, DEF))
    moves = tuple(range(len(state.hand)))
    discard = replace(state, prompt=Prompt("PREPARED", moves, 0, 2))
    assert Move("select_cards") in pimc._moves(discard, False)
    assert pimc.selection_key(discard, Move("select_cards", selection=(0, 1))) != pimc.selection_key(
        discard, Move("select_cards", selection=(1, 2)))
    nightmare = replace(state, prompt=Prompt("NIGHTMARE", moves, 1, 1))
    assert pimc._moves(nightmare, False) == legal(nightmare) and len(legal(nightmare)) == 10


def test_selection_reach_and_sampled_evidence_never_certifies(monkeypatch):
    public = view(SURVIVOR, ADRENALINE, STRIKE, card("BACKFLIP"), draw=(STRIKE, card("DEFEND_SILENT"), STRIKE))
    projected = project(public, resilient_v72=True, silent_cards_v67=True, draw_select_v91b_v2=True)
    prompt = advance(projected.state, Move("play_card", 0))
    projected = replace(projected, state=prompt)
    roots = legal(prompt)
    assert not search(projected, roots, roots[0], CONFIG, record_timing=True).draw_estimates
    result = search(projected, roots, roots[0], replace(CONFIG, draw_select_reach_v91b_v2=True), record_timing=True)
    assert {row[0] for row in result.draw_estimates} >= {1, 2}
    boundary = draw(fight(draw=(STR, DEF)), 1, source="FINESSE")
    solver = _Search((Move("play_card", 0), END_TURN), 0, replace(CONFIG, uncertified_pass_v85=True), None, True, False, None)
    solver.leaf(boundary, (Move("play_card", 0),), 0)
    solver.leaf(replace(boundary, outcome="completed", boundary=None), (END_TURN,), 1)
    monkeypatch.setattr(pimc.DrawDecision, "evaluate", lambda *args: [pimc.DrawEstimate((SURVIVED, 1000.0), 0, 1, True)])
    result = solver.result(boundary)
    assert solver.certified[0] is None and result.choice.kind == "play_card"
    assert result.uncertified_pass_reason is None


def test_nested_adrenaline_uses_each_nodes_cursor_and_limits_one_voluntary_reveal(monkeypatch):
    state = fight(hand=(ADR, replace(ADR, upgrade=1)), draw=(STR, DEF, ESC, FIN, STR))
    # A mandatory Iron Club-like draw is queued after the outer reveal. That
    # extra reveal must move the cursor before branching into Adrenaline.
    source = Play(Card(50, FIN))
    boundary = draw(replace(state, queue=(Effect("draw", 1, source),)), 1, source="FINESSE")
    scenario = (0.0, 0.5, 0.99, 0.25, 0.5, 0.25)
    realized, outer_cursor = pimc.realization(boundary, scenario)
    assert outer_cursor == 2
    nested = pimc.realization
    observations = []

    def record(board, scenario, cursor=0, **kwargs):
        result, next_cursor = nested(board, scenario, cursor, **kwargs)
        observations.append((board.energy, cursor, next_cursor, tuple(c.variant for c in result.hand)))
        return result, next_cursor

    monkeypatch.setattr(pimc, "realization", record)
    enabled = pimc.DrawDecision(state, replace(CONFIG, draw_nested_adrenaline_v91b_v2=True), None, False)
    enabled._beam(realized, scenario, outer_cursor, 24)
    assert {e for e, _, _, _ in observations} >= {4, 5}
    assert all(cursor == 2 and next_cursor == 4 for _, cursor, next_cursor, _ in observations)
    assert all(hand[-2:] == (STR, ESC) for _, _, _, hand in observations)
    observations.clear()
    enabled._beam(realized, scenario, outer_cursor, 4)
    assert not observations
    pimc.DrawDecision(state, CONFIG, None, False)._beam(realized, scenario, outer_cursor, 24)
    assert not observations


def test_nested_reveal_leaves_a_second_unknown_replay_unresolved():
    state = fight(hand=(ADR,), draw=(STR, DEF, STR, DEF, ESC, FIN), powers=(("DUPLICATION", 1),))
    boundary = advance(state, Move("play_card", 0))
    scenario = (0.0, 0.5, 0.99, 0.25)
    nested, cursor = pimc.realization(boundary, scenario, draw_limit=1)
    assert cursor == 2 and pimc.qualified(nested) and len(nested.hand) == 2
    assert nested.boundary.draw_effect.source == "ADRENALINE"
    complete, cursor = pimc.realization(nested, scenario, cursor)
    assert cursor == 4 and len(complete.hand) == 4 and not complete.queue and not complete.boundary


@pytest.fixture(scope="module")
def kaiser_cases():
    fixture = Path(__file__).with_name("fixtures") / "draw_v91b_v2_kaiser.json"
    data = json.loads(fixture.read_text(encoding="utf-8"))
    assert data["native_host_sha256"] == "7408d040c28416331279a84e299b52ff35086d80b4cb9711aefd0f91168d8f20"
    return data["cases"]


def kaiser_board(public):
    board = project(public, late_prompts=True, resilient_v72=True, silent_cards_v67=True,
                    encounters_complete_v91=True, combat_bugs_v91b=True, card_fidelity_v91b=True,
                    draw_select_v91b_v2=True)
    return replace(board, state=replace(board.state, late=True, kaiser_v63=True, v61_rules=True))


def test_kaiser_capture_spirit_matches_native_959607ce2c609d4d(kaiser_cases):
    case = kaiser_cases["959607ce2c609d4d"]
    assert case["digest"] == "b69c3e87b252beeabff940ebbd9cb73174ed6657d1c91dc70755bcfe54e4c179"
    before, native = kaiser_board(case["before"]), kaiser_board(case["after"]).state
    move = root_move(before, **case["action"])
    predicted = advance(before.state, move)
    assert [e.hp for e in before.state.enemies] == [219, 209]
    assert [e.hp for e in predicted.enemies] == [e.hp for e in native.enemies] == [219, 205]
    assert predicted.block == native.block == 10 and predicted.energy == native.energy == 2
    assert _positions(predicted) == _positions(native)
    assert sum(v.name == "SOUL" for v in predicted.draw) == 4
    assert predicted.boundary is None and len(predicted.hand) == len(before.state.hand) - 1


def test_kaiser_finesse_after_acrobatics_matches_native_a264f5f70e6d02e8(kaiser_cases):
    case = kaiser_cases["a264f5f70e6d02e8"]
    assert case["digest"] == "4ed09d4e436629aee84dfefa3663acfd7be32dbbfd97c418198a948721e56ee3"
    prompt = kaiser_board(case["acrobatics_prompt"]).state
    assert prompt.prompt.operation == "ACROBATICS"
    discard = next(c.slot for c in prompt.hand if c.variant.name == "ESCAPE_PLAN")
    selected = advance(prompt, Move("select_cards", selection=(discard,)))
    before, native = kaiser_board(case["before"]), kaiser_board(case["after"]).state
    assert selected.block == before.state.block == 7
    assert _positions(selected) == _positions(before.state)
    pending = advance(before.state, root_move(before, **case["action"]))
    assert pending.block == 16 and pending.boundary.draw_effect.source == "FINESSE"
    assert pending.draw == before.state.draw and len(pending.hand) == len(before.state.hand) - 1
    assert native.hand[-1].variant.name == "BACKFLIP"
    index = next(i for i, v in enumerate(pending.draw) if v.name == "BACKFLIP")
    predicted, cursor = pimc.realization(pending, (0.0,), forced_index=index)
    assert predicted.block == native.block == 16 and cursor == 1
    assert _positions(predicted) == _positions(native)
    strikes = [c.slot for c in prompt.hand if c.variant.name == "STRIKE_SILENT"]
    first, second = (advance(prompt, Move("select_cards", selection=(i,))) for i in strikes)
    assert pimc.equivalent(first) == pimc.equivalent(second)


@pytest.mark.parametrize("base,mode", [("4f3037b", "enemies"), ("5312afd", "v85"), ("a6b2cca", "cards")])
def test_draw_flags_off_keep_frozen_planner_bits(tmp_path, base, mode):
    root = Path(__file__).resolve().parents[1]
    fixture = root / "tests/fixtures/draw_v91b_v2_kaiser.json"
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

cases = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))['cases']
mode = sys.argv[2]
frozen = dict(encounters_complete_v91=True, combat_bugs_v91b=True) if mode != "v85" else {}
if mode == "cards":
    frozen["card_fidelity_v91b"] = True
config = Config(silent_cards_v67=True, resilient_search_v72=True, v61_boss_safe=True,
                kaiser_v63=True, draw_pimc_v68=True, value_v68=True, uncertified_pass_v85=True, **frozen)
out = []
for case in cases.values():
    for key in ('before', 'after', 'acrobatics_prompt'):
        if key not in case:
            continue
        public = case[key]
        board = project(public, late_prompts=True, silent_cards_v67=True, resilient_v72=True, **frozen)
        board = replace(board, state=replace(board.state, late=True, kaiser_v63=True, v61_rules=True))
        moves = tuple(root_move(board, a.kind, a.args) for a in legal_actions(public))
        chosen = search(board, moves, moves[0], config)
        out.append(dict(choice=asdict(chosen.choice), fallback=chosen.fallback, pass_guard=chosen.uncertified_pass_reason,
                        work=(chosen.attempts, chosen.duplicates, chosen.boundary_counts),
                        scores=[pack('!id', *s).hex() if s is not None else None for s in chosen.root_scores]))
CombatSearchV2(config, record=True).write(Path.cwd())
metadata = json.loads(Path('combat-search-v2.jsonl').read_text(encoding='utf-8').splitlines()[0])
print(json.dumps([metadata, out], sort_keys=True))
"""

    def trace(source):
        env = {**os.environ, "PYTHONPATH": str(source), "STS2RL_PYTHON_KERNELS": "1"}
        return subprocess.check_output([sys.executable, "-c", script, str(fixture), mode],
                                       cwd=tmp_path, env=env)

    assert trace(root / "src") == trace(tmp_path / "src")


def test_singleton_slither_and_sampled_slither_stop_before_reveal():
    slither = replace(DEF, modifier=(("enchantment_state", "SLITHER", 1),))
    state = fight(draw=(slither,))
    known = draw(state, 1, source="FINESSE")
    assert known.boundary.reason == "unqualified draw/SLITHER" and known.draw == state.draw and not known.hand
    mixed = draw(fight(draw=(slither, STR)), 1, source="FINESSE")
    sampled, _ = pimc.realization(mixed, (0.0,), forced_index=0)
    assert sampled.boundary.reason == known.boundary.reason and sampled.draw == mixed.draw and not sampled.hand


@pytest.mark.parametrize("hook", ["THE_ABACUS", "PERFECT_FIT", "STRATAGEM", "BIIIG_HUG"])
def test_unsupported_shuffle_stops_deterministic_and_sampled_paths(hook):
    relics = (Relic(hook, None, False),) if hook in ("THE_ABACUS", "BIIIG_HUG") else ()
    powers = (("STRATAGEM", 1),) if hook == "STRATAGEM" else ()
    discarded = (replace(DEF, modifier=(("enchantment_state", "PERFECT_FIT", 1),))
                 if hook == "PERFECT_FIT" else DEF)
    state = fight(discard=(discarded,), relics=relics, powers=powers)
    known = draw(state, 1, source="FINESSE")
    assert known.boundary.reason == f"unqualified shuffle/{hook}"
    assert known.discard == state.discard and not known.hand
    state = replace(state, draw=tuple(sorted((DEF, STR))))
    mixed = draw(state, 3, source="ACROBATICS")
    assert pimc.qualified(mixed)
    result, cursor = pimc.realization(mixed, (0.0, 0.0, 0.0))
    assert result.boundary.reason == known.boundary.reason and cursor == 2
    assert result.discard == state.discard and len(result.hand) == 2


def test_afterimage_precedes_lethal_iron_club_draw():
    club = Relic("IRON_CLUB", 3, False, (("cards", 4),), "Active")
    state = fight(hand=(DEF,), draw=(DEF,), powers=(("AFTERIMAGE", 1), ("SPEEDSTER", 2)), relics=(club,))
    state = replace(state, enemies=(monster("ENTOMANCER", 1, (Intent("Buff"),)),))
    known = advance(state, Move("play_card", 0))
    assert (known.outcome, known.block) == ("victory", 6)
    mixed = advance(replace(state, draw=tuple(sorted((DEF, STR)))), Move("play_card", 0))
    assert mixed.block == 6 and mixed.boundary.draw_effect.source == "IRON_CLUB"
    sampled, _ = pimc.realization(mixed, (0.0,))
    assert (sampled.outcome, sampled.block) == ("victory", 6)


def test_draw_refuses_unwitnessed_speedster_and_corrosive_wave_order():
    powers = (("CORROSIVE_WAVE", 3), ("SPEEDSTER", 2))
    state = fight(draw=(DEF,), powers=powers)
    known = draw(state, 1, source="FINESSE")
    assert known.boundary.reason == "unwitnessed corrosive wave and speedster order"
    suspense = draw(fight(draw=(DEF, STR)), 1, source="FINESSE")
    sampled, cursor = pimc.realization(replace(suspense, powers=powers), (0.0,))
    assert cursor == 0 and not sampled.hand and sampled.boundary == known.boundary


REFLEX = Variant("REFLEX", "Skill", 1, "Self", keywords=("Sly",))
TACTICIAN = Variant("TACTICIAN", "Skill", 1, "Self", keywords=("Sly",))
GAMBLE = Variant("CALCULATED_GAMBLE", "Skill", 0, "Self", keywords=("Exhaust",))


def test_reflex_can_redraw_the_pending_tactician_before_its_sly_play():
    state = fight(hand=(REFLEX, TACTICIAN))
    discarded = _discard_cards(state, (0, 1))
    # Reflex moves to play, then redraws the physical Tactician from discard.
    final = _drain(discarded)
    assert not final.boundary and not final.hand
    assert final.energy == state.energy + 1
    assert final.discard == (REFLEX, TACTICIAN) and not final.queue


def test_gamble_draws_before_sly_and_plays_the_redrawn_physical_copies():
    state = fight(hand=(GAMBLE, REFLEX, TACTICIAN))
    pending = advance(state, Move("play_card", 0))
    assert pending.boundary.draw_effect == DrawEffect("CALCULATED_GAMBLE")
    assert not pending.hand and [e.play.card.variant for e in pending.queue[:2]] == [REFLEX, TACTICIAN]
    assert [v.pending_sly_slot for v in pending.discard] == [1, 2]
    resolved, cursor = pimc.realization(pending, (0.99, 0.0))
    assert cursor == 2 and not resolved.queue and not resolved.boundary
    assert resolved.energy == state.energy + 1 and resolved.hand == ()
    assert resolved.discard == (REFLEX, TACTICIAN) and resolved.exhaust == (GAMBLE,)


def test_outer_beam_keeps_order_sensitive_hand_trick_and_nonadjacent_plays():
    state = fight(hand=(STR, DEF, STR, STR))
    solver = _Search((END_TURN,), 0, CONFIG, None, True, False, None)
    assert [move.slot for move in solver.continuations(state) if move.kind == "play_card"] == [0, 1, 2]
    hand_trick = replace(state, prompt=Prompt("HAND_TRICK", (0, 1, 2, 3), 1, 1))
    choices = solver.continuations(hand_trick)
    assert len(choices) == 4
    assert advance(hand_trick, choices[2]).hand != advance(hand_trick, choices[3]).hand


@pytest.mark.parametrize("trial_cap", [24, 40])
def test_genuine_draw_trials_are_protected_from_selection_reach(monkeypatch, trial_cap):
    state = fight(draw=(STR, DEF, STR, DEF, STR, DEF))
    genuine = draw(state, 2, source="ACROBATICS")
    extra = draw(state, 3, source="ADRENALINE")
    config = replace(CONFIG, draw_select_reach_v91b_v2=True, draw_trial_advances_v91b_v2=trial_cap)
    solver = _Search((Move("play_card", 0), Move("select_cards", selection=(0,))), 0,
                     config, None, True, False, None)
    solver.leaf(extra, (Move("select_cards", selection=(0,)), Move("play_card", 1)), 1)
    solver.leaf(genuine, (Move("play_card", 0),), 0)
    trials = []

    def simulate(self, board, scenario, cursor, budget):
        self.advances += budget
        trials.append((len(board.hand), budget))
        return (SURVIVED, 1.0)

    monkeypatch.setattr(pimc.DrawDecision, "_beam", simulate)
    solver._sampled(state)
    assert trials[:6] == [(2, trial_cap)] * 6
    assert trials[6:] == [(3, min(trial_cap, 40 - trial_cap))] * 6
    assert dict(solver.draw_work)["advances"] == 240
