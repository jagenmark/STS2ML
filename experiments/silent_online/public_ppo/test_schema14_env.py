"""S14-03 adapter checks using injected replies and frozen public menus only."""

from collections import deque
from copy import deepcopy
import hashlib
import json
import os
import pickle
from types import SimpleNamespace

import pytest

import schema14_env as env
from schema14_actions import encode_actions
from schema14_public import encode_public


class Host:
    def __init__(self, *states):
        self.states = states
        self.requests = []
        self.closed = False

    def reset(self, seed):
        self.commands = []
        self.seed = seed
        return self.states[0]

    def step(self, command):
        self.commands.append(command)
        return self.states[len(self.commands)]

    def request(self, payload):
        self.requests.append(payload)
        if payload == {"cmd": "get_map"}:
            state = self.states[len(self.commands)]
            return dict(type="map", context=state["context"], rows=state["map_rows"], boss=state["map_boss"])
        assert payload == dict(cmd="write_continue_save", inline_save=True)
        return dict(success=True, save_json=json.dumps(dict(schema_version=22, private="unseen")))

    def close(self):
        self.closed = True


def state(phase, act=1, floor=1, room="Monster", **kw):
    return dict(decision=phase, player=dict(hp=60, max_hp=70, deck=[], potions=[]),
                context=dict(act=act, floor=floor, room_type=room), **kw)


def reward(**kw):
    return state("card_reward", cards=[dict(index=0, id="CARD.A"), dict(index=1, id="CARD.A")],
                 can_skip=True, **kw)


def fight(**kw):
    return state("combat_play", observation_version=2, in_combat=True,
                 hand=[dict(id="CARD.A", index=0, can_play=True, target_type="AnyEnemy")],
                 enemies=[dict(index=1, hp=10, id="MONSTER.B")], **kw)


def choose(lane, kind, **args):
    frame = lane.frame
    menu = encode_actions(frame.state, frame.actions, encode_public(frame.state))
    action, = [a for a in menu["bindings"] if a.kind == kind and a.args == args]
    return lane.step(action)


@pytest.mark.parametrize("message", [
    "Invalid card index 7, hand has 6 cards",
    "Cannot play card AscendersBane: HasUnplayableKeyword",
    "Combat turn timed out [combat_turn_timeout {'round': 4}]",
])
def test_play_error_preserves_failure_and_public_binding(monkeypatch, message):
    sent = []
    host = object.__new__(env._Fast18b)
    monkeypatch.setattr(host, "_send", sent.append)
    error = RuntimeError(message)

    def reject():
        raise error

    monkeypatch.setattr(host, "_receive", reject)
    lane = env.Lane(host)
    lane._history = []
    state = dict(fight(), hand=[dict(index=i, id=f"CARD.{i}") for i in range(8)])
    dispatch = lane._dispatch(state, env.Action("play_card", dict(card_index=7, target_index=1)))
    next(dispatch)
    with pytest.raises(RuntimeError) as caught:
        next(dispatch)
    assert caught.value is error and len(sent) == 1
    assert "card_index=7 card='CARD.7' public_hand_size=8" in error.__notes__[0]
    assert "enemies=('MONSTER.B',) target='MONSTER.B'" in error.__notes__[0]


def test_new_episode_map_combat_reward_resume_and_private_capture():
    first = state("event_choice", options=[dict(index=0, option_id="START")], seed="private", future_ids=[1])
    node = dict(row=1, col=2, type="Monster")
    route = state("map_select", choices=[node], map_rows=[[node]], map_boss=None)
    battle = fight(floor=2, player_powers=[dict(id="PRIVATE", visible=False)],
                   pile_order="unordered", draw_pile=[dict(id="Z"), dict(id="A")])
    battle["player"].update(potion_slots=[-1, 0], potions=[
        dict(id="POTION.FIRE_POTION", index=0, can_use=True, target_type="AnyEnemy")])
    battle["enemies"][0]["powers"] = [dict(id="HIDDEN", visible=False)]
    host = Host(first, route, battle, fight(floor=2), reward(floor=2), fight(floor=3),
                state("game_over", floor=3, victory=False))
    lane = env.Lane(host)
    start = lane.reset("S14_SAMPLE")
    assert start.steps == start.reward == 0 and not start.done
    assert "seed" not in start.state and "future_ids" not in start.state
    snap0 = lane.snapshot()
    assert lane.initial_save() == dict(schema_version=22, private="unseen")
    assert "unseen" not in repr(start) and "unseen" not in repr(lane.snapshot())
    with pytest.raises(ValueError):
        lane.initial_save()
    assert lane.restore(snap0) == start
    with pytest.raises(ValueError):
        lane.initial_save()
    choose(lane, "choose_option", option_index=0)
    frame = choose(lane, "select_map_node", row=1, col=2)
    assert frame.reward == 0.02 and frame.state["draw_pile"] == [dict(id="A"), dict(id="Z")]
    assert "HIDDEN" not in repr(frame) and "PRIVATE" not in repr(frame)
    assert battle["draw_pile"][0]["id"] == "Z"
    choose(lane, "use_potion", potion_index=0, target_index=1)
    cut = json.loads(json.dumps(lane.snapshot()))
    after = choose(lane, "play_card", card_index=0, target_index=1)
    assert after.steps == 4 and after.state["observed_history"][-1][1]["target_id"] == "MONSTER.B"
    assert host.commands[-1] == dict(cmd="action", action="play_card", args=dict(card_index=0, target_index=1))
    other = env.Lane(Host(*host.states))
    other.restore(cut)
    assert choose(other, "play_card", card_index=0, target_index=1) == after
    assert choose(other, "select_card_reward", card_index=1).reward == 0.02
    final = choose(other, "end_turn")
    assert final.done and not final.won and not final.step_limit and final.reward == 0 and not final.actions
    assert final.steps == 6
    assert lane.restore(other.snapshot()) == final
    assert sum(r["cmd"] == "write_continue_save" for r in host.requests) == 1
    lane.close()
    assert host.closed


def test_reject_unknown_pile_visibility_stale_map_and_missing_private_capture():
    with pytest.raises(ValueError, match="pile visibility"):
        env.Lane(Host(fight(draw_pile=[dict(id="CARD.A")]))).reset("X")
    host = Host(state("map_select", choices=[]))
    host.request = lambda _: dict(type="map", context=dict(act=2), rows=[])
    with pytest.raises(ValueError, match="context"):
        env.Lane(host).reset("X")
    host = Host(reward())
    host.request = lambda _: dict(success=True, path="never-read")
    lane = env.Lane(host)
    lane.reset("X")
    with pytest.raises(ValueError, match="inline"):
        lane.initial_save()


def test_snapshot_detaches_long_choice_history_in_both_directions():
    count = env._MAX_STEPS - 1
    lane = env.Lane(Host(*([reward()] * (count + 1))))
    lane.reset("FAKE")
    expected = []
    for i in range(count):
        index = i % len(lane.frame.actions)
        expected.append([lane._digest, index])
        lane.step(lane.frame.actions[index])

    snap = lane.snapshot()
    assert snap == dict(version=env._SNAPSHOT, seed="FAKE", choices=expected, digest=lane._digest)
    assert all(type(pair) is list and type(pair[0]) is str and type(pair[1]) is int
               for pair in lane._choices)
    assert all(a is not b for a, b in zip(snap["choices"], lane._choices))
    snap["choices"][0][0] = "changed"
    snap["choices"].pop()
    assert lane._choices == expected

    saved = lane.snapshot()
    lane._choices[-1][1] = -1
    lane._choices.clear()
    assert saved["choices"] == expected


def test_snapshot_rejects_missing_or_modified_frame():
    lane = env.Lane(Host(reward()))
    with pytest.raises(ValueError, match="Missing or modified frame"):
        lane.snapshot()
    lane.reset("FAKE")
    lane.frame.state["cards"][0]["id"] = "CARD.CHANGED"
    with pytest.raises(ValueError, match="Missing or modified frame"):
        lane.snapshot()


def test_stale_commands_mutation_and_divergent_replay():
    host = Host(reward(), reward(), reward())
    lane = env.Lane(host)
    start = lane.reset("A")
    with pytest.raises(ValueError):
        lane.step(deepcopy(start.actions[0]))
    lane.step(start.actions[0])
    with pytest.raises(ValueError):
        lane.initial_save()
    with pytest.raises(ValueError):
        lane.step(start.actions[0])
    snap = lane.snapshot()
    lane.frame.actions[0].args["card_index"] = 1
    with pytest.raises(ValueError):
        lane.step(lane.frame.actions[0])
    assert len(host.commands) == 1
    for bad in (dict(snap, version="13"), dict(snap, digest="bad"), dict(snap, seed="B"),
                dict(snap, choices=[[snap["choices"][0][0], True]])):
        with pytest.raises(ValueError):
            lane.restore(bad)
    with pytest.raises(ValueError, match=r"prefix at step 0 of 1 \(index\)"):
        lane.restore(dict(snap, choices=[[snap["choices"][0][0], True]]))
    assert lane.frame is None and not host.commands
    host.states[0]["cards"][0]["id"] = "CARD.CHANGED"
    with pytest.raises(ValueError, match=r"prefix at step 0 of 1 \(digest\)"):
        lane.restore(snap)
    assert lane.frame is None and not host.commands
    with pytest.raises(ValueError):
        lane.initial_save()


def test_boss_credit_once_act_transitions_win_and_terminal_precedence(monkeypatch):
    monkeypatch.setattr(env, "_MAX_STEPS", 6)
    lane = env.Lane(Host(fight(room="Boss"), fight(act=2, room="Boss"), fight(act=3, room="Boss"),
                         reward(act=3, act3_boss1_cleared=True), reward(act=3, act3_boss1_cleared=True),
                         fight(act=3, floor=2, room="Boss"), state("game_over", act=3, floor=2, victory=True)))
    lane.reset("B")
    assert choose(lane, "end_turn").reward == pytest.approx(0.12)
    assert choose(lane, "end_turn").reward == pytest.approx(0.52)
    assert choose(lane, "end_turn").reward == 1.5
    assert choose(lane, "skip_card_reward").reward == 0
    assert choose(lane, "skip_card_reward").reward == 0.02
    final = choose(lane, "end_turn")
    assert final.won and final.done and not final.step_limit and final.reward == 4


def test_cap_and_unverified_terminal(monkeypatch):
    assert env._MAX_STEPS == 3000
    monkeypatch.setattr(env, "_MAX_STEPS", 1)
    lane = env.Lane(Host(fight(room="Elite"), reward(room="Elite")))
    lane.reset("A")
    final = choose(lane, "end_turn")
    assert final.step_limit and final.done and not final.won and not final.actions and final.reward == -1
    assert lane.terminal_report()["status"] == "step_limit"
    for invalid in (state("game_over"), state("game_over", victory=True),
                    state("game_over", victory=False, abandoned=True), fight(act=2)):
        lane = env.Lane(Host(fight(), invalid))
        lane.reset("A")
        with pytest.raises(ValueError):
            choose(lane, "end_turn")
        assert lane.frame is None


def test_subset_prefix_and_committed_smith():
    options = state("rest_site", room="RestSite", can_leave=True, options=[dict(index=1, option_id="SMITH")])
    cards = [dict(index=i, id="CARD.A") for i in (0, 1, 2)]
    prompt = state("card_select", room="RestSite", min_select=1, max_select=1, cards=cards,
                   can_skip=True, card_selection=dict(kind="smith"))
    select = state("card_select", cards=cards, min_select=1, max_select=3)
    host = Host(options, prompt, select, reward())
    lane = env.Lane(host)
    assert len(lane.reset("X").actions) == 2
    smith = choose(lane, "choose_option", option_index=1)
    assert len(smith.actions) == 3 and all(a.kind == "select_cards" for a in smith.actions)
    choose(lane, "select_cards", indices="1")
    choose(lane, "include_card", card_index=0)
    lane.restore(lane.snapshot())
    choose(lane, "omit_card", card_index=1)
    assert len(host.commands) == 2
    assert choose(lane, "include_card", card_index=2).steps == 5
    assert host.commands[-1] == dict(cmd="action", action="select_cards", args=dict(indices="0,2"))



@pytest.mark.parametrize("minimum", [0, 1])
def test_shop_removal_commit_and_legacy_prefix(minimum):
    shop = state("shop", room="Shop", card_removal_available=True, card_removal_cost=75)
    shop["player"].update(gold=75)
    prompt = state("card_select", room="Shop", min_select=minimum, max_select=1,
                   cards=[dict(index=i, id="CARD.A") for i in range(2)],
                   can_skip=True, card_selection=dict(kind="remove"))
    lane = env.Lane(Host(shop, prompt, shop, prompt, reward()))
    assert [a.kind for a in lane.reset("X").actions] == ["leave_room", "remove_card"]
    lane._snapshot_version = env._LEGACY_SNAPSHOT
    choose(lane, "remove_card")
    choose(lane, "skip_select")
    legacy = choose(lane, "remove_card")
    snap = lane.snapshot()
    assert lane.restore(snap) == legacy and lane.snapshot() == snap
    assert any(a.kind == "skip_select" for a in legacy.actions)
    with pytest.raises(ValueError, match="Divergent replay"):
        lane.restore(dict(snap, version=env._SNAPSHOT))

    lane.reset("Y")
    current = choose(lane, "remove_card")
    assert current.actions == tuple(a for a in legacy.actions if a.kind == "select_cards")
    assert len(current.actions) == 2
    assert lane.restore(lane.snapshot()) == current
    after = choose(lane, "select_cards", indices="1")
    assert lane.restore(lane.snapshot()) == after
    # Other sources, unrelated prompts and empty menus retain cancellation.
    assert any(a.kind == "skip_select" for a in env.Lane(Host(prompt)).reset("Z").actions)
    for other in (dict(prompt, in_combat=True), dict(prompt, card_selection=dict(kind="transform")),
                  dict(prompt, cards=[], min_select=0), dict(prompt, max_select=2)):
        untouched = env.Lane(Host(shop, other))
        untouched.reset("Z")
        assert any(a.kind == "skip_select" for a in choose(untouched, "remove_card").actions)


def test_pending_purchase_cannot_be_bought_twice():
    relic = dict(index=2, id="RELIC.A", name="A", cost=20, is_stocked=True)
    shop = state("shop", relics=[relic])
    shop["player"].update(gold=60, relics=[])
    prompt = state("card_select", min_select=1, max_select=1, cards=[dict(index=1, id="CARD.A")])
    prompt["player"].update(gold=40, relics=[relic])
    lane = env.Lane(Host(shop, prompt, dict(shop, player=prompt["player"])))
    lane.reset("X")
    choose(lane, "buy_relic", relic_index=2)
    result = choose(lane, "select_cards", indices="1")
    assert [a.kind for a in result.actions] == ["leave_room"]
    assert lane.restore(lane.snapshot()) == result


def test_fast18b_request_shape_and_child_only_environment(tmp_path, monkeypatch):
    # No Popen or host initialization, even on a workstation with the real DLL.
    def forbidden(*args, **kwargs):
        pytest.fail("A process must not be started")

    monkeypatch.setattr(env.subprocess, "Popen", forbidden)
    calls = []

    def request(cmd):
        calls.append(cmd)
        return dict(act_list="seeded")

    env._Fast18b.reset(SimpleNamespace(request=request), "S14_TEST")
    assert calls == [dict(cmd="training_restore", seed="S14_TEST", ascension=10, act_list="seeded", history=[])]
    if not env._RUNTIME.is_dir():
        pytest.skip("Requires the local fast18b manifest and files")
    monkeypatch.setenv("STS2_OBSERVATION_SCHEMA", "other")
    monkeypatch.setenv("PUBLIC_MODEL_SCHEMA", "13")
    argv, child = env._launch(tmp_path)
    assert os.environ["STS2_OBSERVATION_SCHEMA"] == "other" and "PUBLIC_MODEL_SCHEMA" not in child
    assert child["STS2_OBSERVATION_SCHEMA"] == "12" and child["STS2_TRAINING"] == "1"
    assert child["APPDATA"] == child["LOCALAPPDATA"] == str(tmp_path)
    assert argv[0].endswith("dotnet.exe") and argv[1].endswith("Sts2Headless.dll")


def test_archive_legal_order_and_arguments():
    from audit_schema13 import ROOT, CACHE_SHA

    path = ROOT / "pimc-tuning-v16916/inputs.pkl"
    if not path.exists():
        pytest.skip("Requires local v16916 inputs")

    class Archive(pickle.Unpickler):
        def find_class(self, module, name):
            return {("sts2rl.native", "Action"): SimpleNamespace, ("collections", "deque"): deque,
                    ("schema12_features", "CommandHistory"): SimpleNamespace}[module, name]

    count = 0
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == CACHE_SHA
        stream.seek(0)
        for _ in range(500):
            (state, expected), _ = Archive(stream).load()
            actual = env.legal_actions(state)
            assert [a.command() for a in actual] == [dict(cmd="action", action=a.kind, args=a.args)
                                                     for a in expected]
            count += len(actual)
        assert not stream.read(1)
    assert count == 3099


def test_row_wire_lifetime_and_validation():
    package = env._codec()
    if package is None:
        pytest.skip("Optional msgspec unavailable")
    cache = env._RowCache()
    first = {"id": 9, "items": [{"x": -0.0}]}
    data = dict(_public_rows_v1=[1, 0], player=dict(deck=[[0, first]], relics=[0]),
                combat_state=dict(public_combat_history=[0]), hand=[0])
    cache.consume(data)
    assert "_public_rows_v1" not in data and data["hand"] == [0]
    data["player"]["deck"][0]["items"][0].clear()
    data["player"]["relics"][0].clear()
    assert data["combat_state"]["public_combat_history"][0]["items"] == [{"x": -0.0}]
    more = dict(_public_rows_v1=[2, 1], draw_pile=[0] + [[i, {"id": i}] for i in range(1, 1024)])
    cache.consume(more)
    assert more["draw_pile"][0]["items"] == [{"x": -0.0}]
    cache.consume(dict(_public_rows_v1=[3, 0], draw_pile=[[0, {"id": 88}]]))
    with pytest.raises(ValueError, match="reference"):
        cache.consume(dict(_public_rows_v1=[4, 1], draw_pile=[1]))
    with pytest.raises(ValueError, match="Invalidated"):
        cache.consume(dict(_public_rows_v1=[4, 1]))


def test_private_writer_matches_original_canonical_bytes():
    factory = env._writer()
    if factory is None:
        pytest.skip("Optional private CPython writer unavailable")
    writer = factory()
    for data in ([{"id": "A", "field": [-0.0, 1e-10, 4e26]}, "é", "🐍", True, None],
                 [{"b": -9001, "x": ["abc", "x"*6000], "a": dict(action="play")}]):
        assert writer.encode(data) == env._canonical(data)
    assert writer.encode([float("inf")]) is None


def test_structural_argument_key_agrees_with_sorted_json():
    values = [{"nested": [1, {"b": True, "a": None}]}, {"nested": (1, {"a": None, "b": True})},
              {"x": False}, {"x": 0}, {"x": 0.0}, {"x": -0.0}, {"x": "0"}, {"x": []}, {"x": {}}]
    for x in values:
        for y in values:
            assert (env._argument_key(x) == env._argument_key(y)) == (env._canonical(x) == env._canonical(y))
    with pytest.raises(ValueError):
        env._argument_key({"x": float("nan")})


def test_pile_template_stays_detached_and_keeps_canonical_key():
    from schema14_env import _RowCache, _canonical
    cache = _RowCache()
    card = {"z": [{"n": 1}], "a": "x"}
    key = _canonical(card)
    cache.consume({"_public_rows_v1": [1, 0], "draw_pile": [[0, card]]})
    card["z"][0]["n"] = 0
    reply = {"_public_rows_v1": [2, 1], "draw_pile": [0, 0]}
    cache.consume(reply)
    left, right = reply["draw_pile"]
    assert cache.pile_key(left) == _canonical(left) == key
    left["z"][0]["n"] = 2
    assert _canonical(right) == key
    assert _canonical(cache.entries[0]) == key


def test_pile_cache_bound_to_current_host_rows():
    from schema14_env import _RowCache
    from schema14_public import _pile
    cache = _RowCache()
    card = dict(id="CARD.A", cost=1)
    reply = dict(_public_rows_v1=[1, 0], draw_pile=[[0, card], 0])
    cache.consume(reply)
    pile = reply["draw_pile"]
    assert list(_pile(pile, cache.pile_record)) == list(_pile(pile))
    original = cache._projected[0]
    assert original
    pile[0]["cost"] = 2
    assert list(_pile(pile, cache.pile_record)) == list(_pile(pile))
    cache.consume(dict(_public_rows_v1=[2, 1], draw_pile=[0]))
    assert cache._projected[0] is original
    cache.consume(dict(_public_rows_v1=[3, 1], draw_pile=[
        [i, dict(id="CARD.A")] for i in range(1, 1024)]))
    cache.consume(dict(_public_rows_v1=[4, 0], draw_pile=[[0, dict(id="CARD.B")]]))
    assert cache._projected == [None]
    assert list(_pile(pile, cache.pile_record)) == list(_pile(pile))


def test_row_cache_relic_deck_history_parity_and_mutation_safety():
    from schema14_env import _RowCache
    from schema14_public import encode_public

    cache = _RowCache()
    relic = dict(id="RELIC.RING_OF_THE_SNAKE", status="Normal")
    deck_card = dict(id="CARD.STRIKE_SILENT", cost=1, upgraded=False)
    turn = dict(round=1, enemies=[dict(id="MONSTER.JAW_WORM", hp=40, max_hp=44,
                                       intents=[dict(type="Attack", damage=11, hits=1, total_damage=11)])])
    reply = dict(
        _public_rows_v1=[1, 0],
        decision="combat_play", observation_version=2, in_combat=True,
        context=dict(act=1, floor=1, room_type="Monster"),
        player=dict(hp=60, max_hp=70, deck=[[0, deck_card], 0], relics=[[1, relic]], potions=[]),
        hand=[dict(id="CARD.STRIKE_SILENT", index=0, can_play=True, target_type="AnyEnemy")],
        enemies=[dict(id="MONSTER.JAW_WORM", index=0, hp=40, max_hp=44)],
        public_combat_history=[[2, turn]],
    )
    cache.consume(reply)
    expected = encode_public(reply)
    actual = encode_public(reply, pile_record=cache.pile_record, row_cache=cache)
    assert actual == expected
    # Second call hits cached relic, deck_pool, and history_enemies.
    assert encode_public(reply, pile_record=cache.pile_record, row_cache=cache) == expected
    assert cache._relic_proj[1] is not None
    assert cache._hist_proj[2] is not None
    assert len(cache._deck_pool_cache) == 1
    # Mutating a cached row must fall back to uncached projection.
    reply["player"]["relics"][0]["status"] = "Active"
    reply["player"]["deck"][0]["upgraded"] = True
    reply["public_combat_history"][0]["enemies"][0]["hp"] = 12
    assert encode_public(reply, pile_record=cache.pile_record, row_cache=cache) == encode_public(reply)


def test_fingerprint_cached_parity_with_invisible_powers():
    from schema14_env import _RowCache, _writer, _public, _canonical
    import hashlib

    writer_cls = _writer()
    writer = writer_cls() if writer_cls is not None else None
    cache = _RowCache(writer=writer)
    relic = dict(id="RELIC.RING_OF_THE_SNAKE", status="Normal")
    deck_card = dict(id="CARD.STRIKE_SILENT", cost=1, upgraded=False)
    turn_clean = dict(round=1, enemies=[dict(id="MONSTER.JAW_WORM", hp=40, max_hp=44,
                                             powers=[dict(id="POWER.STRENGTH", amount=2, visible=True)])])
    turn_hidden = dict(round=2, enemies=[dict(id="MONSTER.JAW_WORM", hp=30, max_hp=44,
                                              powers=[dict(id="POWER.HIDDEN", amount=1, visible=False)])])
    reply = dict(
        _public_rows_v1=[1, 0],
        decision="combat_play", observation_version=2, in_combat=True,
        context=dict(act=1, floor=1, room_type="Monster"),
        player=dict(hp=60, max_hp=70, deck=[[0, deck_card], 0], relics=[[1, relic]], potions=[]),
        hand=[dict(id="CARD.STRIKE_SILENT", index=0, can_play=True, target_type="AnyEnemy")],
        enemies=[dict(id="MONSTER.JAW_WORM", index=0, hp=30, max_hp=44)],
        public_combat_history=[[2, turn_clean], [3, turn_hidden]],
    )
    cache.consume(reply)
    pub = _public(reply, owned=True, canon_by_id=cache._canon_by_id)
    # Invisible power turn must have been popped from _canon_by_id, clean turn & deck/relic retained.
    assert id(reply["public_combat_history"][1]) not in cache._canon_by_id
    assert len(cache._canon_by_id) > 0
    raw_cached = writer.encode(pub, cache._canon_by_id) if writer is not None else _canonical(pub)
    raw_plain = _canonical(pub)
    assert raw_cached == raw_plain
    assert hashlib.sha256(raw_cached).hexdigest() == hashlib.sha256(raw_plain).hexdigest()
