"""Combat facts are captured before an automatic practice bridge can replace them."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace as NS

import pytest

from schema14_aux_labels import Trace
from schema14_env import Action, Frame


def _frame(step, *, hp=80, foe=100, act=1, phase="combat_play", room="Monster",
           ended=None, victory=None, timeout=False):
    player = dict(hp=hp, max_hp=100)
    if ended is not None:
        player["schema12_end_combat_hp"] = ended
    context = dict(room_type=room, act=act)
    enemy = dict(id="MONSTER.TEST", hp=foe, max_hp=100)
    state = dict(decision=phase, player=player, enemies=[enemy], context=context)
    if victory is not None:
        state.update(decision="game_over", victory=victory)
    return Frame(state, (), 0., victory is not None or timeout, bool(victory), timeout, step)


def _push(t, before, raw, *, after=None, tr=0, practice=None, paid=False):
    env = NS(_progress=NS(paid_first=paid))
    t.before(before, env, practice, tr, before.steps)
    t.raw(raw)
    t.after(raw if after is None else after)


def _macro(t, n=11, tr=1):
    for i in range(n):
        _push(t, _frame(i, phase="shop"), _frame(i + 1, phase="shop"), tr=tr)


@pytest.mark.parametrize("victory", [False, True])
def test_full_game_boss_targets_cross_map_but_fight_targets_do_not(victory):
    trace = Trace(fight_guard=0, boss_guard=0)
    first = _frame(72, act=3, room="Boss")
    edge = _frame(73, hp=98, phase="map_select", ended=.03, act=3, room="Map")
    second = _frame(74, hp=3, act=3, room="Boss")
    final = _frame(75, hp=100, victory=victory, ended=.02 if victory else None)
    _push(trace, first, edge, tr=4)
    _push(trace, edge, second, tr=4, paid=True)
    _push(trace, second, final, tr=4, paid=True)
    _macro(trace, tr=5)
    packet = trace.finish()
    assert packet == json.loads(json.dumps(packet, allow_nan=False))
    assert packet["trajectory"] == [4] * 3 + [5] * 11
    assert packet["step"] == [72, 73, 74, *range(11)]
    assert packet["mode"] == [1] * 14
    assert packet["terminal"] == [False, False, True] + [False] * 11
    x, menu, y, *rest = packet["targets"]
    assert x == pytest.approx([1, 1, 1, .77, 1, 1, 1, .77, 0, 0, 1, 2 if victory else 1])
    assert y == pytest.approx([1, 1, 1, .01, 1, 1, 1, .01, 0, 0, 0, 0] if victory
                              else [1, 0, 0, 0, 1, 2, 1, .03, 0, 0, 0, 0])
    assert menu == [0] * 12 and rest == [[0] * 12] * 11


@pytest.mark.parametrize("second_dies_on_open", [False, True])
def test_actual_chain_bridge_records_two_distinct_outcomes(second_dies_on_open):
    from schema14_curriculum import bank_practice

    trace = Trace(fight_guard=0, boss_guard=0)
    before = _frame(15, act=3, room="Boss")
    raw = replace(_frame(16, phase="map_select", ended=.25),
                  actions=(Action("select_map_node", {}),))
    opened = _frame(16, hp=50, act=3, room="Boss", victory=False if second_dies_on_open else None)
    final = _frame(17, victory=False)
    env = NS(_progress=NS(paid_first=False), _host=NS(step=lambda cmd: opened.state),
             _decision=lambda state: state, _publish=lambda state: opened)
    cls = bank_practice()
    practice = cls.__new__(cls)
    practice.c = NS(env=env)
    practice.rows = 0
    practice.active = dict(chain=True, group=[3, "Boss", 1], opening={})
    practice.second = None
    practice.selection = NS(metrics=Counter())
    trace.before(before, env, practice, 0, before.steps)
    env._progress.paid_first = True
    trace.raw(raw)
    after = practice.transition(before, raw)
    trace.after(after)
    if not second_dies_on_open:
        trace.before(after, env, practice, 0, after.steps)
        trace.raw(final)
        trace.after(practice.transition(after, final))
    _macro(trace)
    packet = trace.finish()
    assert packet["mode"][0] == 0
    assert packet["targets"][0] == pytest.approx([1, 1, 1, .55, 1, 1, 1, .55, 0, 0, 1, 1])
    if not second_dies_on_open:
        assert packet["targets"][1] == [1, 0, 0, 0, 1, 2, 1, .50, 0, 0, 0, 0]


@pytest.mark.parametrize("practice", [None, NS(active=None, replay_seed="REPLAY"),
                                     NS(active={"chain": True}, second=None), NS(active={"boss": True})])
def test_first_boss_death_and_single_fight_exclusion(practice):
    trace = Trace(fight_guard=0, boss_guard=0)
    _push(trace, _frame(0, act=3, room="Boss"), _frame(1, victory=False), practice=practice)
    _macro(trace)
    y = trace.finish()["targets"][0]
    assert y[:10] == [1, 0, 0, 0, 1, 2, 1, .80, 0, 0]
    single = practice and practice.active and not practice.active.get("chain")
    assert y[10:] == ([0, 0] if single else [1, 0])


def test_horizon_is_twelve_decisions_including_chosen_move_and_nested_prompts():
    trace = Trace(fight_guard=0, boss_guard=0)
    frames = [_frame(i, hp=60 + i, foe=99 - i * 4) for i in range(13)]
    board = frames[0].state
    frames[0] = replace(frames[0], state=dict(decision="card_select", in_combat=True, combat_state=board))
    frames.append(_frame(13, phase="card_reward", ended=.45))
    before = deepcopy(frames)
    for start, raw in zip(frames, frames[1:]):
        _push(trace, start, raw)
    y = trace.finish()["targets"]
    assert y[0] == pytest.approx([1, 1, 1, .15, 1, 0, 1, -.12, 1, .48, 0, 0])
    assert y[1] == pytest.approx([1, 1, 1, .16, 1, 1, 1, .16, 0, 0, 0, 0])
    assert all(r[4:10] == [0] * 6 for r in y[2:])  # Uniform right censoring even for fast endings.
    assert frames == before


@pytest.mark.parametrize("case", ["summon", "revive", "phase", "missing", "form"])
def test_mask_enemy_even_if_temporary_change_is_invisible_at_endpoints(case):
    frames = [_frame(i, hp=60, foe=90 - i) for i in range(13)]
    enemies = frames[5].state["enemies"]
    if case == "summon":
        enemies.append(dict(id="MONSTER.MINION", hp=4, max_hp=4))
    elif case == "revive":
        enemies[0]["is_reviving"] = True
    elif case == "phase":
        enemies[0]["max_hp"] = 212
    elif case == "form":
        enemies[0]["form"] = 2
    else:
        del enemies[0]["max_hp"]
    trace = Trace(fight_guard=0, boss_guard=0)
    for start, raw in zip(frames, frames[1:]):
        _push(trace, start, raw)
    y = trace.finish()["targets"]
    assert y[0] == [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0]
    assert y[1:] == [[0] * 12] * 11


def test_timeout_or_cut_never_uses_another_episode_result():
    trace = Trace(fight_guard=0, boss_guard=0)
    first = _frame(0, act=3, room="Boss")
    _push(trace, first, _frame(1, timeout=True))
    _push(trace, first, _frame(1, victory=False), tr=1)
    _push(trace, first, _frame(1, phase="card_reward"), tr=2)
    _push(trace, _frame(1, phase="card_reward"), _frame(2, phase="map_select"), tr=2)
    _push(trace, _frame(2, act=3, room="Boss"), _frame(3), tr=2, paid=True)
    a, b, c, menu, d = trace.finish()["targets"]
    assert a == menu == d == [0] * 12
    assert b == [1, 0] + [0] * 8 + [1, 0]
    assert c == [1, 1] + [0] * 10  # Post-combat HP with no settled marker is unknown.


def test_misalignment_or_partial_capture_fails_closed():
    trace = Trace(fight_guard=0, boss_guard=0)
    with pytest.raises(ValueError):
        trace.raw(_frame(1))
    trace.before(_frame(1), None, None, 2, 1)
    with pytest.raises(ValueError):
        trace.after(_frame(2))
    with pytest.raises(ValueError):
        trace.raw(_frame(3))
    with pytest.raises(ValueError):
        trace.finish()
    trace.raw(_frame(2))
    trace.after(_frame(2))
    with pytest.raises(ValueError):
        trace.before(_frame(3), None, None, 2, 3)
    assert trace.finish()["step"] == [1]
    with pytest.raises(ValueError):
        trace.finish()


@pytest.mark.parametrize("final_room", ["Boss", "Map"])
def test_full_game_immediate_death_on_boss_two_map_edge(final_room):
    trace = Trace(fight_guard=0, boss_guard=0)
    first = _frame(0, act=3, room="Boss")
    edge = _frame(1, act=3, room="Map", phase="map_select", ended=.1)
    _push(trace, first, edge)
    _push(trace, edge, _frame(2, act=3, room=final_room, victory=False), paid=True)
    y = trace.finish()["targets"]
    assert y[0][10:] == ([1, 1] if final_room == "Boss" else [0, 0])
    assert y[1] == [0] * 12


def test_unobserved_room_change_cannot_extend_a_horizon_or_fight():
    trace = Trace(fight_guard=0, boss_guard=0)
    before = _frame(0)
    unseen = _frame(1, room="Elite")
    _push(trace, before, unseen)
    _push(trace, unseen, _frame(2, victory=False))
    _macro(trace)
    y = trace.finish()["targets"]
    assert y[0] == [0] * 12
    assert y[1][:6] == [1, 0, 0, 0, 1, 2]


def test_short_horizon_excludes_hard_timeout_fringe_even_on_death():
    from schema14_env import _MAX_STEPS

    trace = Trace(fight_guard=0, boss_guard=0)
    start = _MAX_STEPS - 5
    _push(trace, _frame(start), _frame(start + 1, victory=False))
    _macro(trace)
    assert trace.finish()["targets"][0] == [1, 0] + [0] * 10


@pytest.mark.parametrize("victory", [False, True])
@pytest.mark.parametrize("roster", ["absent", "empty", "last_known"])
def test_terminal_enemy_health_is_unknown_even_with_incoming_damage(victory, roster):
    trace = Trace()
    raw = _frame(1, victory=victory, ended=.2 if victory else 0)
    # CombatManager.History counts enemy attacks on our player. A historic
    # board or an empty list contains no settled enemy vitals either.
    raw.state["player"]["schema12_enemy_hp_loss"] = 60
    raw.state["public_combat_history"] = [dict(round=1, enemies=raw.state["enemies"])]
    if roster == "absent":
        del raw.state["enemies"]
    elif roster == "empty":
        raw.state["enemies"] = []
    _push(trace, _frame(0), raw)
    _macro(trace, n=256)
    y = trace.finish()["targets"][0]
    assert y[4:8] == pytest.approx([1, 1 if victory else 2, 1, .6 if victory else .8])
    assert y[8:10] == [0, 0]


def test_production_guards_exclude_even_quick_boss_deaths_without_losing_short_labels():
    trace = Trace()
    first = _frame(0, act=3, room="Boss")
    death = _frame(1, victory=False)
    for i in range(4096):
        _push(trace, first, death, tr=i)
    y = trace.finish()["targets"]
    assert [r[:2] for r in y] == [[1, 0]] * (4096 - 128) + [[0, 0]] * 128
    assert [r[4:6] for r in y] == [[1, 2]] * (4096 - 11) + [[0, 0]] * 11
    assert [r[10:] for r in y] == [[1, 0]] * (4096 - 256) + [[0, 0]] * 256


@pytest.mark.parametrize("remaining,fight,boss", [(257, 1, 1), (256, 1, 0), (129, 1, 0), (128, 0, 0)])
def test_production_guards_also_apply_before_the_step_limit(remaining, fight, boss):
    from schema14_env import _MAX_STEPS

    start = _MAX_STEPS - remaining
    trace = Trace()
    _push(trace, _frame(start, act=3, room="Boss"), _frame(start + 1, victory=False))
    _macro(trace, n=256)
    y = trace.finish()["targets"][0]
    assert y[:2] == [fight, 0]
    assert y[4:6] == [1, 2]
    assert y[10:] == [boss, 0]


def test_guards_do_not_hide_observed_results_from_earlier_eligible_positions():
    trace = Trace()
    frames = [_frame(i, act=3, room="Boss") for i in range(260)]
    for before, raw in zip(frames, frames[1:]):
        _push(trace, before, raw)
    _push(trace, frames[-1], _frame(260, victory=False))
    y = trace.finish()["targets"]
    assert sum(row[0] for row in y) == 132
    assert sum(row[10] for row in y) == 4
    with pytest.raises(ValueError):
        Trace(fight_guard=-1)
    with pytest.raises(ValueError):
        Trace(boss_guard=False)
