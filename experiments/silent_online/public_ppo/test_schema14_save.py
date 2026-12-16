"""PERF-06 private save validation and fallback. Never launches any engine."""
from dataclasses import replace
import json
from types import SimpleNamespace
import pytest

from schema14_env import Action
from schema14_practice import Practice
from schema14_save import SaveCache, SavedPractice, ODDS, TURN_COUNTERS, target, validate


MODEL = "RELIC.ORNAMENTAL_FAN"
MOVE = Action("select_map_node", {"row": 1, "col": 2})


def reply(seed="TEST", model=MODEL):
    save = dict(schema_version=22, ascension=10, current_act_index=0,
                rng=dict(seed=seed), pre_finished_room={"room_type": "map"},
                odds=dict(zip(ODDS, [.12, -6, .04, .2], strict=True)),
                players=[dict(character_id="CHARACTER.SILENT", relics=[dict(
                    id=model, props=dict(bools=[dict(name="IsMelted", value=True)]))])])
    return dict(success=True, save_json=json.dumps(save), melted_counters=[4])


def frame(model=MODEL):
    return SimpleNamespace(state=dict(decision="map_select", context=dict(act=1),
        choices=[dict(row=1, col=2, type="Unknown")],
        player=dict(relics=[dict(id=model, status="Normal", counter=1)])))


@pytest.mark.parametrize("model", sorted(TURN_COUNTERS))
def test_preserve_private_counters_and_odds(model):
    source = reply(model=model)
    saved = validate(source, frame(model), "TEST", MOVE.command(), 9)
    request = saved.request()
    assert request["map_relics"] == ((model, "Normal", 4),)
    assert request["prefix"] == [MOVE.command()]
    assert request["load"]["json"] == source["save_json"]
    assert request["act_list"] == "seeded"


def test_invalid_or_uncertain_map():
    f = frame()
    assert target(f.state, MOVE)
    assert not target(f.state, Action("use_potion", {"potion_index": 0}))
    assert not target(dict(f.state, choices=[dict(row=1, col=2, type="Shop")]), MOVE)
    assert not target(dict(f.state, choices=f.state["choices"]*2), MOVE)
    for proposal in (dict(success=False), dict(reply(), melted_counters=None),
                     dict(reply(), melted_counters=[None])):
        assert validate(proposal, f, "TEST", MOVE.command(), 8) is None
    for proposal in (reply("wrong"), reply(model="RELIC.KUNAI"), dict(reply(), melted_counters=[]),
                     dict(reply(), melted_counters=[True]), dict(reply(), melted_counters=[-1])):
        with pytest.raises(ValueError):
            validate(proposal, f, "TEST", MOVE.command(), 8)


def test_limited_worker_cache_and_changed_tickets():
    cache = SaveCache()
    saved = validate(reply(), frame(), "TEST", MOVE.command(), 1)
    queue = [dict(seed="TEST", prefix=[{}, MOVE.command()]) for _ in range(25)]
    for ticket in queue:
        cache.put(ticket, saved)
    assert len(cache.items) == 24 and cache.take(queue[0]) is None
    assert cache.take(queue[1]) is saved and cache.take(queue[1]) is None
    assert cache.take(dict(queue[2])) is None
    queue[2]["prefix"][-1] = {}
    with pytest.raises(ValueError, match="changed"):
        cache.take(queue[2])
    with pytest.raises(ValueError, match="dispatch"):
        cache.put(queue[3], replace(saved, position=5))


@pytest.mark.parametrize("matches", [False, True])
def test_divergence_requires_verified_same_ticket_prefix(monkeypatch, matches):
    cache = SaveCache()
    entry = dict(seed="TEST", prefix=[{}, MOVE.command()])
    cache.put(entry, validate(reply(), frame(), "TEST", MOVE.command(), 1))
    other = dict(entry)
    practice = SavedPractice(SimpleNamespace(lane=0, env=SimpleNamespace()), [other], cache=cache)
    assert practice.request(entry)["cmd"] == "save_restore"
    requests = []
    practice.c.env._host = SimpleNamespace(request=lambda r: requests.append(r) or {"full": True})
    monkeypatch.setattr(Practice, "start", lambda self, item, result: bool(result.get("full") and matches))
    assert practice.start(entry, {}) is matches
    assert requests == [Practice.request(entry)]
    assert practice.loading is None and cache.stats["map_mismatches"] == 1
    assert cache.stats["prefix_verified" if matches else "prefix_mismatches"] == 1
    assert practice.queue == [other]
    assert practice.request(other) == Practice.request(other)


@pytest.mark.parametrize("sync", [False, True])
def test_save_bundle_pins(monkeypatch, tmp_path, sync):
    import schema14_save_bundle as bundle
    import schema14_cpu
    monkeypatch.setattr(schema14_cpu, "ART", tmp_path)
    root = tmp_path/(bundle.SYNC_DIR if sync else "perf06-tests")
    host = root/"host"
    host.mkdir(parents=True)
    monkeypatch.setattr(bundle, "identity", lambda selected: dict(host="test", sync=selected))
    for name in bundle.FILES:
        (host/name).write_bytes(b"fixture")
    manifest = dict(host="test", sync=sync, files={name: bundle.sha(host/name) for name in bundle.FILES})
    (root/"save-helper.json").write_text(json.dumps(manifest))
    assert bundle.verify(root) == host/bundle.BINARY
    (host/bundle.BINARY).write_bytes(b"changed")
    with pytest.raises(ValueError):
        bundle.verify(root)


def boss_ticket(*, legacy=False):
    """Record a real selector key in a fresh lane, without inventing a second-boss flag."""
    from schema14_env import Lane
    from schema14_private import from_initial_save
    from schema14_selection import Selection
    from test_schema14_env import fight, Host, state

    node = dict(row=1, col=2, type="Boss")
    route = state("map_select", act=3, floor=15, act3_boss1_cleared=True,
                  choices=[node], map_rows=[[node]], map_boss=None)
    second = fight(act=3, floor=16, room="Boss")
    second["enemies"][0]["max_hp"] = 10
    lane = Lane(Host(fight(room="Boss"), fight(act=2, room="Boss"),
                     fight(act=3, floor=15, room="Boss"), route, second))
    record = from_initial_save(None, lane=8, trajectory=2, vocab=())
    offer = Practice(SimpleNamespace(env=lane, lane=8, _record=record), [], Selection(), openings=not legacy)
    lane.reset("TEST")
    for kind in ("end_turn", "end_turn", "end_turn", "select_map_node"):
        before = lane.frame
        after = lane.step(next(a for a in before.actions if a.kind == kind))
    offer.transition(before, after)
    ticket, = offer.queue
    assert ticket["group"][:3] == [3, "Boss", 2]
    assert "act3_boss1_cleared" not in second
    return ticket, second


def boss_lane(opening, *, cached_path=True, win=True):
    from schema14_env import Lane
    from schema14_selection import Selection
    from test_schema14_env import Host, state
    victory = state("game_over", act=3, floor=16, room="Boss", victory=win)
    host = Host(opening, opening, victory)
    cmds = []

    def request(data):
        cmds.append(data["cmd"])
        host.commands = []
        return opening

    host.request = request
    c = SimpleNamespace(env=Lane(host), lane=0, _trajectory=32, private_vocab=())
    if cached_path:
        return SavedPractice(c, [], Selection(), cache=SaveCache(), openings=True), c.env, cmds
    return Practice(c, [], Selection(), openings=True), c.env, cmds


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("cached", [True, False, None])
def test_second_boss_opening_and_resumed_victory(cached, legacy):
    ticket, opening = boss_ticket(legacy=legacy)
    p, lane, cmds = boss_lane(opening, cached_path=cached is not None)
    if cached:
        p.cache.put(ticket, validate(reply(), frame(), "TEST", MOVE.command(), len(ticket["prefix"])-1))
    assert p.start(ticket)
    assert cmds == ["save_restore" if cached else "training_restore"]
    assert lane._progress.paid_first and sum(a == 3 for a, _ in lane._progress.bosses) == 2
    if not legacy:
        assert lane._progress.bosses == {(1, 1), (2, 1), (3, 15), (3, 16)}
    assert not lane.frame.state.get("act3_boss1_cleared")
    before = lane.frame
    p.c._frame = p.transition(before, lane.step(next(a for a in before.actions if a.kind == "end_turn")))
    snapshot = lane.snapshot()
    resumed, lane2, cmds2 = boss_lane(opening, cached_path=False)
    assert resumed.restore(json.loads(json.dumps(p.checkpoint())), snapshot)
    assert cmds2 == ["training_restore"]
    assert lane2.snapshot() == snapshot
    for practice, env in ((p, lane), (resumed, lane2)):
        current = env.frame
        terminal = env.step(next(a for a in current.actions if a.kind == "end_turn"))
        assert terminal.done and terminal.won and terminal.reward == 4.0
        result = practice.transition(current, terminal)
        assert result.reward == 1.5 and result.won
        assert env.terminal_report()["act3_boss1_clear"] is True


@pytest.mark.parametrize("key", [None, [3, "Boss", 1, "MONSTER.B", 3]])
def test_single_boss_cannot_claim_terminal_win(key):
    ticket, opening = boss_ticket(legacy=True)
    ticket.pop("group")
    if key is not None:
        ticket["group"] = key
    p, lane, _ = boss_lane(opening)
    assert p.start(ticket)
    assert not lane._progress.paid_first
    lane.step(next(a for a in lane.frame.actions if a.kind == "end_turn"))
    with pytest.raises(ValueError, match="Missing A10 double boss proof"):
        lane.step(next(a for a in lane.frame.actions if a.kind == "end_turn"))


def test_reject_inconsistent_boss_claim():
    ticket, opening = boss_ticket()
    p, _, _ = boss_lane(opening)
    ticket["group"][3] = "MONSTER.OTHER"
    with pytest.raises(ValueError, match="Boss ticket"):
        p.start(ticket)


def test_second_boss_bad_history_and_defeat():
    ticket, opening = boss_ticket()
    p, lane, _ = boss_lane(opening, win=False)
    assert p.start(ticket)
    lane.step(next(a for a in lane.frame.actions if a.kind == "end_turn"))
    current = lane.frame
    result = p.transition(current, lane.step(next(a for a in current.actions if a.kind == "end_turn")))
    assert result.done and not result.won and result.reward < 0
    for invalid in ([[3, 16]], [[3, 15], [3, 15]], [[3, 15], [3, 17]], [[3, True]]):
        ticket["boss_progress"]["bosses"] = invalid
        q, _, _ = boss_lane(opening)
        with pytest.raises(ValueError, match="boss"):
            q.start(ticket)


def prompt_host(*, count=4):
    from schema14_env import Lane
    from test_schema14_env import fight, Host, state, reward
    node = dict(row=1, col=2, type="Monster")
    route = state("map_select", choices=[node], map_rows=[[node]], map_boss=None)
    board = fight(floor=2)
    board["enemies"][0]["max_hp"] = 10
    prompt = state("card_select", floor=2, in_combat=True, combat_state=board,
                   cards=[dict(index=i, id="CARD.A") for i in range(count)],
                   min_select=0, max_select=count)
    return Lane(Host(route, prompt, board, reward(floor=2)))


def collector(lane):
    from schema14_private import from_initial_save
    rec = from_initial_save(None, lane=8, trajectory=2, vocab=())
    return SimpleNamespace(env=lane, lane=8, _record=rec, _trajectory=2, private_vocab=())


@pytest.mark.parametrize("count", [2, 4])
def test_first_choice_exact_menu_one_ticket_and_fresh_only_history(count):
    from schema14_practice import signature
    from schema14_selection import Selection

    lane = prompt_host(count=count)
    selection = Selection()
    p = Practice(collector(lane), [], selection, openings=True)
    before = lane.reset("TEST")
    frame = p.transition(before, lane.step(before.actions[0]))
    ticket, = p.queue
    assert ticket["prefix"] == [MOVE.command()]
    assert ticket["digest"] == signature(frame)
    assert ticket["history"] == frame.state["observed_history"]
    assert ticket["hp"] == 60 and ticket["group"] == [1, "Monster", 0, "MONSTER.B", 3]
    assert frame.state["decision"] == "card_select"
    expected = [a.command() for a in frame.actions]
    replay = prompt_host(count=count)
    replay._host.commands = [MOVE.command()]
    c = collector(replay)
    c.lane = 0
    q = Practice(c, [], selection, openings=True)
    assert q.start(ticket, replay._host.states[1])
    assert [a.command() for a in replay.frame.actions] == expected
    assert replay.frame.state == frame.state
    for current, practice in ((lane, p), (replay, q)):
        actions = ["omit_card", "include_card", "omit_card", "include_card"] if count == 4 else ["select_cards"]
        for kind in actions + ["end_turn"]:
            previous = current.frame
            action = next(a for a in previous.actions if a.kind == kind)
            end = practice.transition(previous, current.step(action))
        assert current._host.commands[1]["action"] == "select_cards"
        assert current._host.commands[1]["args"] == {"indices": "1,3" if count == 4 else "0"}
        assert len(current._host.commands) == 3
    assert end.done and end.won and end.reward == 1
    assert p.queue == [ticket] and not q.queue
    assert list(selection.history) == [["TEST", ticket["group"], True, 0]]


def test_reject_out_of_combat_or_noninitial_prompts_and_unmarked_rollback():
    from schema14_selection import Selection
    lane = prompt_host()
    p = Practice(collector(lane), [], Selection(), openings=True)
    legacy = Practice(p.c, [], p.selection)
    start = lane.reset("TEST")
    opening = lane.step(start.actions[0])
    legacy.offer(opening)
    assert not legacy.queue
    for change in (dict(combat_state=None), dict(in_combat=False),
                   dict(subset_progress={"cursor": 1, "selected": []}),
                   dict(combat_state=dict(opening.state["combat_state"], context={"act": 2}))):
        p.offer(replace(opening, state=dict(opening.state, **change)))
    assert not p.queue
    with pytest.raises(ValueError, match="matching opening rules"):
        legacy.restore(p.checkpoint(), None)
    with pytest.raises(ValueError, match="selector"):
        Practice(p.c, [], openings=True)


def test_first_boss_practice_stops_on_map_and_pays_only_fight_reward():
    from schema14_env import Lane
    from schema14_selection import Selection
    from test_schema14_env import fight, Host, state
    first = fight(act=3, floor=15, room="Boss")
    first["enemies"][0]["max_hp"] = 10
    node = dict(row=1, col=2, type="Boss")
    route = state("map_select", act=3, floor=15, act3_boss1_cleared=True,
                  choices=[node], map_rows=[[node]], map_boss=None)
    lane = Lane(Host(fight(room="Boss"), fight(act=2, room="Boss"), first, route))
    p = Practice(collector(lane), [], Selection(), openings=True)
    lane.reset("TEST")
    for _ in range(2):
        lane.step(next(a for a in lane.frame.actions if a.kind == "end_turn"))
    p.offer(lane.frame)
    ticket, = p.queue
    assert not ticket["boss_progress"]["paid_first"]
    assert ticket["group"][:3] == [3, "Boss", 1]
    other = Lane(Host(first, route))
    other._host.commands = []
    q = Practice(collector(other), [], Selection(), openings=True)
    assert q.start(ticket, first)
    initial = other.frame
    result = q.transition(initial, other.step(next(a for a in initial.actions if a.kind == "end_turn")))
    assert result.won and result.done and result.reward == 1.5
    assert not q.active and other._progress.paid_first and (3, -1) not in other._progress.bosses
