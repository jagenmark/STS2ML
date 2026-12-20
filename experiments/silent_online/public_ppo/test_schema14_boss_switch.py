"""Small synthetic controls for the paired endgame diagnostic."""
from types import SimpleNamespace

import pytest

import schema14_boss_switch as s


@pytest.mark.parametrize("event,extra,slot", [
    ("combat_play", {}, 1), ("card_select", {"combat_state": {"round": 1}}, 1),
    ("card_select", {"in_combat": True}, 1), ("map_select", {}, 0),
    ("card_reward", {}, 0), ("game_over", {}, 0)])
def test_combat_routing(event, extra, slot):
    ctx = dict(act=3, room_type="Boss", floor=15)
    state = dict(decision=event, context=ctx, **extra)
    assert s.role(state) == slot
    ctx["floor"] = 16
    assert s.role(state) == 2 * slot
    ctx["room_type"] = "Elite"
    assert s.role(state) == 0
    ctx.update(act=2, room_type="Boss")
    assert s.role(state) == 0


class Toy:
    """Choice 0 loses to this boss. Choice 1 wins. Each interlude is outside combat."""

    def __init__(self):
        self._seed = "test"
        self.macro_memory = SimpleNamespace(known=True)
        self.enter("")

    def enter(self, prefix):
        self._digest = prefix
        n = len(prefix)
        done = n == 4 or (n == 2 and prefix[-1] == "0")
        ctx = dict(act=3, floor=15 if n < 3 else 16, room_type="Boss")
        combat = n in (1, 3) and not done
        state = dict(decision="combat_play" if combat else "map_select", context=ctx, hand=[],
                     player=dict(hp=0 if done and prefix.endswith("0") else 30, max_hp=50, deck_size=10))
        self.frame = SimpleNamespace(done=done, steps=n, state=state,
                                     actions=[SimpleNamespace(kind="end_turn", args={}) for _ in range(2)])
        self._progress = SimpleNamespace(bosses={(2, 15), (3, 15)})
        return self.frame

    def sequence_state(self, state):
        return state

    def snapshot(self):
        return self._digest

    def restore(self, prefix):
        self.enter(prefix)

    def step(self, action):
        return self.enter(self._digest + str(int(action is self.frame.actions[1])))

    def terminal_report(self):
        return dict(win=self.frame.state["player"]["hp"] > 0, act3_boss1_clear=self.frame.steps == 4)


class Fixed:
    def __init__(self, value):
        self.value = value

    def pick(self, lane, practice):
        assert not practice or s.role(lane.frame.state)
        return 0 if practice else self.value


def collect(lane):
    rows, splits = {}, []
    players = {"A": Fixed(0), "B": Fixed(1)}
    for who in ("A", "B"):
        lane.enter("")
        s.walk(lane, players, [a for a in s.ARMS if a[0] == who], lambda: None, rows, splits, [])
    return rows, splits


def test_full_grid_and_shared_prefixes_include_all_deaths():
    rows, splits = collect(Toy())
    assert set(rows) == set(s.ARMS)
    assert set(k for k, row in rows.items() if row["receipt"]["win"]) == {"ABB", "BBB"}
    assert rows["BBB"]["final"] == "1111"
    assert rows["ABB"]["final"] == "0101"
    assert rows["BBA"]["final"] == rows["BBP"]["final"] == "1110"
    assert rows["BAB"] == rows["BAA"] == rows["BPB"] == rows["BPP"]
    assert len(rows["BAB"]["fights"]) == 1
    assert rows["BBA"]["fights"][1]["proof"] == rows["BBB"]["fights"][1]["proof"]
    assert rows["BBA"]["fights"][1]["exit_hp"] == 0
    assert rows["BBB"]["fights"][1]["exit_hp"] == 30
    assert {d["slot"] for d in splits} == {1, 2}


def test_restore_includes_detached_hand_and_map_memory():
    class Different(Toy):
        def restore(self, prefix):
            super().restore(prefix)
            self.frame.state["hand"] = [{"sequence": 1}]

    with pytest.raises(ValueError, match="Changed combat"):
        collect(Different())


def test_branch_or_receipt_change_cannot_resume(tmp_path):
    path = tmp_path / "row.json"
    row = {"index": 1}
    s.write_once(path, {"game": row, "digest": s.digest(["original", row])})
    assert s.read_game(path, "original", 1) == row
    with pytest.raises(FileExistsError):
        s.write_once(path, {})
    with pytest.raises(ValueError):
        s.read_game(path, "retired", 1)
    with pytest.raises(ValueError):
        s.read_game(path, "original", 2)


def test_complete_records_need_no_simulator_or_lock(monkeypatch, tmp_path):
    import schema14_eval as ev

    monkeypatch.setattr(s, "RUN", tmp_path)
    monkeypatch.setattr(s, "PANELS", tmp_path)
    monkeypatch.setattr(s, "os", SimpleNamespace(name="nt", getenv=lambda key: None, link=s.os.link))
    monkeypatch.setattr(ev, "budget", lambda: dict(ram=10))
    (tmp_path / "watch-state.json").write_text('{"status":"healthy"}')
    identity = {"version": 1}
    row = {"index": 4}
    s.write_once(tmp_path / "004.json", {"game": row, "digest": s.digest([s.digest(identity), row])})
    until = s.time.time() + 10
    s.collect(tmp_path, until, {}, identity, [4], None)
    with pytest.raises(ValueError, match="Different study"):
        s.collect(tmp_path, until, {}, {}, [4], None)
    with pytest.raises(ValueError, match="seed IDs"):
        s.collect(tmp_path, until, {}, identity, [4, 4], None)
    with pytest.raises(ValueError, match="budget"):
        s.collect(tmp_path, until - 11, {}, identity, [4], None)


def test_identity_checks_both_hp_and_belt():
    expected = {"win": True}
    result = dict(receipt=expected, fights=[dict(hp=70, exit_hp=61, next_hp=61, next_belt=1),
                                           dict(hp=65, exit_hp=40, belt=0)])
    order = ["QUEEN_BOSS", "AEONGLASS_BOSS"]
    visits = [dict(fights=[dict(start_hp=70, end_hp=61, name=s.BOSSES[order[0]])], next=dict(hp=61, potions=["P"])),
              dict(fights=[dict(start_hp=65, end_hp=40, name=s.BOSSES[order[1]])],
                   inventory=[dict(potions=["P"])], hp_in=61)]
    s.verify_baseline(result, expected, order, visits)
    with pytest.raises(ValueError, match="Reference"):
        s.verify_baseline(result, {"win": False}, order, visits)
    result["fights"][0]["next_belt"] = 0
    with pytest.raises(ValueError, match="Potion"):
        s.verify_baseline(result, expected, order, visits)
    result["fights"][0].update(next_belt=1, next_hp=65)
    with pytest.raises(ValueError, match="Map HP"):
        s.verify_baseline(result, expected, order, visits)
    result["fights"][0]["exit_hp"] = 60
    with pytest.raises(ValueError, match="Combat HP"):
        s.verify_baseline(result, expected, order, visits)


@pytest.mark.parametrize("events", [False, True])
def test_event_projection_and_transfer_only_on_new_actor(monkeypatch, events):
    import numpy as np
    import schema14_actions
    import schema14_event_probe
    import schema14_sequence_lane

    calls = []

    class Encoder:
        compiled = SimpleNamespace(encode_public=lambda *a, **k: dict(macro=True))

        def __call__(self, public, menu):
            assert public["mode"] == 1
            return {}

    player = s.Player.__new__(s.Player)
    player.encoder = Encoder()
    player.actor = SimpleNamespace(forward=lambda x: dict(logits=np.array([0.])))
    player.events = events
    if events:
        player.mapping, player.marker, player.gain = 1, 2, 112 / 256
    lane = Toy()
    lane.pile_record = None
    lane.macro_memory.project = lambda state, public, menu: menu
    lane.frame.state["decision"] = "event_choice"
    monkeypatch.setattr(schema14_actions, "encode_actions", lambda *a: dict(bindings=lane.frame.actions[:1]))
    monkeypatch.setattr(schema14_sequence_lane, "project", lambda *a, **k: calls.append("project"))
    monkeypatch.setattr(schema14_event_probe, "share", lambda *a: calls.append(a[1:]) or {})
    assert player.pick(lane, False) == 0
    assert calls == (["project", (1, 2, 112 / 256)] if events else [])
