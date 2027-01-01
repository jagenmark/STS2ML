import pytest


def test_optional_shiv_prefix_only():
    from schema14_env import _Fast18b
    message = ("Action 'play_card' failed: InvalidOperationException: "
               "Card CARD.SHIV (46914441) could not be found in combat ID database!")
    host = object.__new__(_Fast18b)
    closed = []
    host.close = lambda: closed.append(True)
    host._pending = False
    host._read = lambda: dict(type="error", message=message)
    assert host._receive(optional_opening=True) is None
    assert host._pending is None and not closed
    for optional, pending, kind, text in [
            (False, False, "error", message),
            (True, True, "error", message),
            (True, False, "save_error", message),
            (True, False, "error", message.replace("SHIV", "UNKNOWN")),
            (True, False, "error", message.replace("SHIV", "DISCOVERY")),
            (True, False, "error", message.replace("SHIV", "FRANTIC_ESCAPE")),
            (True, False, "error", message.replace("SHIV", "ABRASIVE")),
            (True, False, "error", message.replace("SHIV", "LEADING_STRIKE")),
            (True, False, "error", message + " integrity failure")]:
        host._pending = pending
        host._read = lambda: dict(type=kind, message=text)
        with pytest.raises(RuntimeError):
            host._receive(optional_opening=optional)
        assert closed.pop()


@pytest.mark.parametrize("card_id", [
    "CARD.DISCOVERY", "CARD.FRANTIC_ESCAPE", "CARD.ABRASIVE", "CARD.LEADING_STRIKE",
])
@pytest.mark.parametrize("case", [
    "valid", "bad_stack", "missing_stack", "bad_identity", "save_error",
    "non_play_action", "none_pending_action", "missing_pending_action", "wrong_error",
])
def test_missing_combat_id_receive_classification(card_id, case):
    import schema14_env as env
    host = object.__new__(env._Fast18b)
    closed = []
    host.close = lambda: closed.append(True)
    host._pending = True
    if case == "non_play_action":
        host._pending_action = "end_turn"
    elif case == "none_pending_action":
        host._pending_action = None
    elif case != "missing_pending_action":
        host._pending_action = "play_card"
    message = (
        f"Action 'play_card' failed: InvalidOperationException: "
        f"Card {card_id} (52105800) could not be found in combat ID database!"
    )
    if case == "wrong_error":
        message = message + " extra"
    trace = "\r\n   ".join(env._MISSING_COMBAT_ID_STACK)
    if case == "bad_stack":
        trace = "\r\n   ".join(env._MISSING_COMBAT_ID_STACK[:-1])
    elif case == "missing_stack":
        trace = None
    host._read = lambda: dict(
        type="save_error" if case == "save_error" else "error",
        message=message,
        stack_trace=trace,
        runtime_identity=None if case == "bad_identity" else env._IDENTITY,
    )
    if case == "valid":
        with pytest.raises(env.MissingShiv) as exc:
            host._receive()
        assert exc.value.card_id == card_id and closed == [True]
    else:
        with pytest.raises(RuntimeError) as exc:
            host._receive()
        assert type(exc.value) is RuntimeError and closed == [True]


@pytest.mark.parametrize("source", [
    "shiv", "shiv_practice", "hand", "practice", "pile", "pile_practice", "not_played", "not_played_practice",
])
@pytest.mark.parametrize("failure", ["once", "twice", "divergent", "identity", "wrong_card"])
def test_play_replay_requires_identical_prefix_menu_and_host(monkeypatch, tmp_path, failure, source):
    from types import SimpleNamespace
    import schema14_env as env
    from test_schema14_env import fight, reward

    calls = []
    is_shiv = source.startswith("shiv")
    is_not_played = source.startswith("not_played")
    export = not is_shiv and not is_not_played
    message = ("Action 'play_card' failed: InvalidOperationException: "
               "Card CARD.SHIV (63919007) could not be found in combat ID database!")

    trace = None
    if export:
        message = env._PILE_ERROR if source.startswith("pile") else env._HAND_ERROR
        trace = "\r\n   ".join(env._EXPORT_STACKS[message])
        if failure == "wrong_card":
            trace = trace.replace("CombatPlayState", "OtherState")
    elif is_not_played:
        message = "Card could not be played (still in hand after action): DefendSilent [CARD.DEFEND_SILENT]"
        if failure == "wrong_card":
            message = "Cannot play card DefendSilent: NotEnoughEnergy"

    def init(self, parent, **options):
        assert options["combat_v2"]
        self._options = options
        self._proc = SimpleNamespace(stdin=SimpleNamespace(closed=False))
        self.folder = parent / "lane"
        self._rows = env._RowCache()
        self.writer = None
        self._pending = None
        self.retry = bool(calls)

    def reset(self, seed):
        calls.append(seed)
        return reward(floor=2 if self.retry and failure == "divergent" else 1)

    def send(self, command):
        calls.append(command)
        self._pending = True
        self.command = command

    def read(self):
        identity = env._IDENTITY
        if self.command["action"] != "play_card":
            state = fight(runtime_identity=identity, _public_rows_v1=[1, 0])
            if is_shiv and failure != "wrong_card":
                state["hand"][0]["id"] = "CARD.SHIV"
            return state
        if self.retry and failure != "twice":
            return reward(runtime_identity=identity, _public_rows_v1=[2, 0])
        return dict(type="error", message=message, stack_trace=trace, runtime_identity=None if failure == "identity" else identity)

    def close(self):
        self._proc.stdin.closed = True

    for name, fn in (("__init__", init), ("reset", reset), ("_send", send), ("_read", read), ("close", close)):
        monkeypatch.setattr(env._Fast18b, name, fn)
    lane = env.Lane.fast18b(tmp_path, combat_v2=True)
    lane.track_prefix = True
    first = lane.reset("seed-A")
    before = lane.step(first.actions[0])
    action = next(a for a in before.actions if a.kind == "play_card")
    if failure == "identity" or ((export or is_not_played) and failure == "wrong_card"):
        with pytest.raises(RuntimeError) as err:
            lane.step(action)
        assert not isinstance(err.value, (env.MissingShiv, env.CardExportFailure, env.CardNotPlayedFailure))
        return
    if is_shiv:
        replay = lane.replay_shiv
        expected_exc = env.MissingShiv
    elif is_not_played:
        replay = lane.replay_card_not_played
        expected_exc = env.CardNotPlayedFailure
    else:
        replay = lane.replay_card_export
        expected_exc = env.CardExportFailure
    if source.endswith("practice"):
        from functools import partial
        from schema14_practice import Practice
        collector = SimpleNamespace(lane=0, env=lane, _record=SimpleNamespace(checkpoint=lambda: {}))
        practice = Practice(collector, [])
        practice.active = {"seed": "seed-A"}
        practice.start = lambda entry: bool(lane.reset(entry["seed"]))
        replay = partial(replay, practice=practice)
    with pytest.raises(expected_exc):
        lane.step(action)
    assert lane.frame is None
    if failure == "once":
        after = replay(before, action)
        assert after.steps == 2 and after.state["decision"] == "card_reward"
        assert lane.commands == calls[1:3] == calls[4:6]
    else:
        with pytest.raises((ValueError, RuntimeError)):
            replay(before, action)
        assert lane.frame is None
    assert calls.count("seed-A") == (1 if failure == "wrong_card" else 2)


@pytest.mark.parametrize("case", ["restore", "short", "wrong_error", "save_error"])
def test_pile_replay_requires_live_action_and_exact_pair(case):
    import schema14_env as env
    host = object.__new__(env._Fast18b)
    closed = []
    host.close = lambda: closed.append(True)
    host._pending = case != "restore"
    host._read = lambda: dict(
        type="save_error" if case == "save_error" else "error",
        message=env._HAND_ERROR if case == "wrong_error" else env._PILE_ERROR,
        runtime_identity=env._IDENTITY,
        stack_trace="\n".join(env._PILE_STACK[:-1] if case == "short" else env._PILE_STACK))
    with pytest.raises(RuntimeError) as exc:
        host._receive(optional_opening=True)
    assert type(exc.value) is RuntimeError and closed == [True]


def test_active_play_failure_retains_host_stack_and_stops():
    from schema14_env import _Fast18b
    host = object.__new__(_Fast18b)
    closed = []
    host.close = lambda: closed.append(True)
    host._pending = True
    message = "Action 'play_card' failed: InvalidOperationException: Collection was modified"
    trace = "at Enumerator.MoveNext()\r\n   at Engine.Play()"
    host._read = lambda: dict(type="error", message=message, stack_trace=trace)
    with pytest.raises(RuntimeError) as exc:
        host._receive(optional_opening=True)
    assert closed == [True]
    assert str(exc.value).splitlines() == [f"{message} [host stack: {trace!r}]"]


def test_combat_timeout_preserves_phase_and_stops_without_replay():
    from schema14_env import _Fast18b
    host = object.__new__(_Fast18b)
    closed = []
    host.close = lambda: closed.append(True)
    host._pending = True
    host._read = lambda: dict(type="error", error_code="combat_turn_timeout",
                              message="Combat turn timed out", round=7, player_phase="Enemy",
                              player=dict(hp=12, deck="private"), combat_in_progress=True,
                              action_executor_running=False)
    with pytest.raises(RuntimeError, match="combat_turn_timeout") as exc:
        host._receive()
    assert type(exc.value) is RuntimeError and closed == [True]
    assert "'round': 7" in str(exc.value) and "'player_phase': 'Enemy'" in str(exc.value)
    assert "'action_executor_running': False" in str(exc.value) and "private" not in str(exc.value)


@pytest.mark.parametrize("kind", ["choose_option", "select_map_node", "select_map_node_pending"])
@pytest.mark.parametrize("failure", ["once", "twice", "divergent", "identity", "short_stack", "save_error", "practice"])
def test_room_action_timeout_replay_requires_identical_prefix_and_exact_stack(monkeypatch, tmp_path, kind, failure):
    from types import SimpleNamespace
    import schema14_env as env
    from test_schema14_env import reward, state

    calls = []
    if kind == "choose_option":
        error_msg = env._ROOM_TIMEOUT_ERROR
        expected_stack = env._ROOM_TIMEOUT_STACK
        action_kind = "choose_option"
    elif kind == "select_map_node":
        error_msg = env._MAP_TIMEOUT_ERROR
        expected_stack = env._MAP_TIMEOUT_STACK
        action_kind = "select_map_node"
    else:
        error_msg = env._MAP_TIMEOUT_ERROR
        expected_stack = env._MAP_PENDING_TIMEOUT_STACK
        action_kind = "select_map_node"
    trace = "\r\n   ".join(expected_stack[:-1] if failure == "short_stack" else expected_stack)

    def rest(**kw):
        return state("rest_site", room="RestSite", options=[dict(id="HEAL", label="Rest", enabled=True)], **kw)

    def map_choice(**kw):
        return state("map_select", room="Map", choices=[dict(col=0, row=1, type="Monster")], **kw)

    def init(self, parent, **options):
        assert options["combat_v2"]
        self._options = options
        self._proc = SimpleNamespace(stdin=SimpleNamespace(closed=False))
        self.folder = parent / "lane"
        self._rows = env._RowCache()
        self.writer = None
        self._pending = None
        self.retry = bool(calls)

    def reset(self, seed):
        calls.append(seed)
        return reward(floor=2 if self.retry and failure == "divergent" else 1)

    def send(self, command):
        if command.get("cmd") != "get_map":
            calls.append(command)
        self._pending = command.get("cmd") == "action"
        self.command = command

    def read(self):
        identity = env._IDENTITY
        if self.command.get("cmd") == "get_map":
            return dict(
                type="map",
                runtime_identity=identity,
                context=dict(act=1, floor=1, room_type="Map"),
                rows=[[dict(col=0, row=1, type="Monster", children=[])]],
                boss="MONSTER.SLIME_BOSS",
            )
        if self.command["action"] != action_kind:
            return (rest if action_kind == "choose_option" else map_choice)(
                runtime_identity=identity, _public_rows_v1=[1, 0])
        if self.retry and failure != "twice":
            return reward(runtime_identity=identity, _public_rows_v1=[2, 0])
        return dict(
            type="save_error" if failure == "save_error" else "error",
            message=error_msg,
            stack_trace=trace,
            runtime_identity=None if failure == "identity" else identity,
        )

    def close(self):
        self._proc.stdin.closed = True

    for name, fn in (("__init__", init), ("reset", reset), ("_send", send), ("_read", read), ("close", close)):
        monkeypatch.setattr(env._Fast18b, name, fn)
    lane = env.Lane.fast18b(tmp_path, combat_v2=True)
    lane.track_prefix = True
    first = lane.reset("seed-R")
    before = lane.step(first.actions[0])
    action = next(a for a in before.actions if a.kind == action_kind)
    if failure in ("identity", "short_stack", "save_error"):
        with pytest.raises(RuntimeError) as err:
            lane.step(action)
        assert type(err.value) is RuntimeError
        return
    with pytest.raises(env.RoomActionTimeout):
        lane.step(action)
    assert lane.frame is None
    if failure == "once":
        after = lane.replay_room_timeout(before, action)
        assert after.steps == 2 and after.state["decision"] == "card_reward"
        assert lane.commands == calls[1:3] == calls[4:6]
    elif failure == "practice":
        from schema14_practice import Practice
        collector = SimpleNamespace(lane=0, env=lane, _record=SimpleNamespace(checkpoint=lambda: {}))
        practice = Practice(collector, [])
        practice.active = {"seed": "seed-R"}
        with pytest.raises(RuntimeError, match="Not a recoverable play dispatch"):
            lane.replay_room_timeout(before, action, practice=practice)
        assert lane.frame is None
    else:
        with pytest.raises((ValueError, RuntimeError)):
            lane.replay_room_timeout(before, action)
        assert lane.frame is None
    assert calls.count("seed-R") == (1 if failure == "practice" else 2)
