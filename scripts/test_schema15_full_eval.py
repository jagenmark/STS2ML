"""CPU checks. S15_FULL_EVAL_SMOKE points to an isolated temporary artifacts root."""

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import schema15_full_eval as full
from schema15.native_actor import Prepared, Staged
from schema15.tests.fixtures import commands, fight, macro_states


def test_full_combat_trace_matches_legacy_export(tmp_path):
    state = fight()
    state["context"].update(act=2, floor=2, room_type="Boss")
    player = state["player"]
    player.update(gold=24, deck_size=4)
    player["deck"].append(dict(id="CARD.INJURY", type="Curse", upgrades=0))
    actions = commands(state)
    d = full.panel.cross.project_student(
        state, actions, calculate=True, cache=full.FastRows(json.dumps)
    )
    combat = SimpleNamespace(state=state, actions=d.bindings)
    route = macro_states()[2]
    route.update(
        player=dict(player, deck=[], deck_size=0),
        context=dict(state["context"], act_name="Test"),
        map_boss=route["map_rows"].pop()[0],
    )
    start = SimpleNamespace(state=route, actions=commands(route))
    terminal = dict(
        state, decision="game_over", victory=False, player=dict(player, hp=0, deck=[], deck_size=0)
    )
    lane = SimpleNamespace(
        frame=SimpleNamespace(state=terminal, step_limit=False),
        terminal_report=lambda: dict(status="terminal", win=False),
    )

    def export(trace):
        trace.step(start, 0, state, full.np.zeros(len(start.actions)), 0.25)
        end = next(i for i, a in enumerate(d.bindings) if a.kind == "end_turn")
        for after in (state, terminal):
            trace.step(combat, end, after, full.np.zeros(len(d.bindings)), None)
        receipt, episode = trace.finish(lane)
        assert receipt["reached_a2_boss"] and episode.encounters[0]["end_turns"] == 2
        assert ("CARD.INJURY", 0) in episode.removable_curses
        full.legacy.publish_routes(tmp_path, [(receipt, episode)])
        payload = (tmp_path / "routes/test.json").read_bytes()
        assert json.loads(payload)["acts"]["2"]["visits"][-1]["fights"]
        return receipt, full.telemetry(episode, []), payload, episode.cards

    assert export(full.Trace("test")) == export(
        full.Trace("test", episode_factory=full._FullEpisode)
    )


@pytest.mark.parametrize(
    "bad", [None, {"id": 7}, {"id": "CARD.X", "upgrades": None}, {"id": "CARD.X", "upgrades": "invalid"}]
)
def test_combat_inventory_preserves_errors(bad):
    state = fight()
    state["play_pile"] = [dict(id="CARD.X"), bad]
    with pytest.raises((AttributeError, TypeError, ValueError)) as expected:
        full.legacy.EpisodeTrace().observe_card_state(state, state)
    with pytest.raises(type(expected.value)) as actual:
        full._FullEpisode().observe_card_state(state, state)
    assert actual.value.args == expected.value.args


def test_combat_inventory_preserves_later_shop_validation():
    state = fight()
    state["player"]["deck"] = [dict(id="CARD.X", upgrades=0, enchantment="A")]
    state["discard_pile"] = [dict(id="CARD.X", upgrades=0)]
    for episode in (full.legacy.EpisodeTrace(), full._FullEpisode()):
        episode.observe_card_state(state, state)
        # A better pile entry suppresses the shop payload read at this level only.
        episode.observe_cards([dict(id="CARD.X", upgrades=0)], "shop")
        with pytest.raises(KeyError, match="card_cost"):
            episode.observe_cards([dict(id="CARD.X", upgrades=1)], "shop")


def test_native_prediction_uses_episode_cache_and_preserves_inputs():
    cache = full.FastRows(json.dumps)
    state = fight()
    d = full.panel.cross.project_student(state, commands(state), calculate=True, cache=cache)
    # Equal but distinct priors may be interned into different slots.
    row = next(r for r in d.board if r.prior is not None)
    d = replace(d, board=(*d.board, row, replace(row, prior=replace(row.prior))))
    native = Mock(spec=full.NativeActor)
    native.predict.side_effect = Prepared
    expected = Staged(d)
    actual, = full._predict(native, d, cache).rows
    assert isinstance(native.predict.call_args.args[0][0], Staged)

    def priors(staged):
        table = staged.arrays[7].view("float32").reshape(-1, 128)
        return [None if i == -1 else table[i].tobytes() for i in staged.nodes["prior"]]

    assert priors(actual) == priors(expected)
    for field in expected.nodes.dtype.names:
        if field != "prior":
            assert actual.nodes[field].tobytes() == expected.nodes[field].tobytes()
    for i in (1, 2, 3, 4, 5, 6, 8, 9):
        assert actual.arrays[i].tobytes() == expected.arrays[i].tobytes()
    with pytest.raises(ValueError):
        full._predict(native, replace(d, refs=d.refs[:-1]), cache)
    native.predict.assert_called_once()


def test_prediction_without_fast_rows_keeps_decision():
    native = Mock(spec=full.NativeActor)
    decision = object()
    full._predict(native, decision, None)
    native.predict.assert_called_once_with([decision])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"workers": 2, "idle": True},
        {"workers": 0},
        {"limit": 0},
        {"limit": 193},
        {"weight_key": "other"},
    ],
)
def test_bad_arguments_need_no_checkpoint(kwargs):
    with pytest.raises(ValueError):
        full.evaluate(768, **kwargs)


def test_refuse_substituted_panel(monkeypatch, tmp_path):
    monkeypatch.setattr(full, "check", lambda: None)
    monkeypatch.setattr(full, "verify_native_parity", lambda shape: None)
    monkeypatch.setattr(full, "block1", lambda: ["invalid"] * 192)
    with pytest.raises(ValueError, match="development seeds"):
        full.evaluate(768, output=tmp_path)
    assert not list(tmp_path.iterdir())


def test_value_contrasts_keep_acts_and_levels_separate():
    def offer(level, act, delta):
        return dict(id="CARD.X", name="X", upgrades=level, act=act, delta=delta)

    upgraded, base = full.card_values(
        [
            SimpleNamespace(values=[offer(0, 1, -0.5), offer(1, 1, 1)]),
            SimpleNamespace(values=[offer(0, 3, 0.5)]),
        ]
    )
    assert upgraded["name"] == "X+" and upgraded["base_n"] == 1
    assert base["delta_v"] == 0 and base["base_n"] == 2
    assert base["by_act"]["3"]["delta_v"] == 0.5


def test_resume_rejects_changed_route_and_actor(tmp_path, monkeypatch):
    monkeypatch.setattr(full, "LIVE", tmp_path)
    seed = "S15_BLOCK1_0000000"
    identity = dict(weights="ema", checkpoint="v1")
    for folder in ("routes", "games"):
        (tmp_path / folder).mkdir()
    route = tmp_path / "routes" / f"{seed}.json"
    row = dict(seed=seed, status="terminal", steps=10, win=True)
    full.legacy.write(route, dict(seed=seed, checkpoint=tmp_path.name, receipt=row))
    t = full.legacy.EpisodeTrace()
    t.removable_curses["CARD.X", 0] = "X"
    cache = dict(route=full.digest(route), telemetry=full.telemetry(t, []), identity=identity)
    full.legacy.write(
        tmp_path / "games" / f"{seed}.json", dict(cache, checksum=full.checksum(cache))
    )
    receipt, trace = full.load_game(tmp_path, seed, identity, 0)
    assert receipt == row and trace.removable_curses == t.removable_curses
    with pytest.raises(ValueError, match="Stale"):
        full.load_game(tmp_path, seed, dict(identity, weights="raw"), 0)
    route.write_text("{}")
    with pytest.raises(ValueError, match="Route changed"):
        full.load_game(tmp_path, seed, identity, 0)


def test_interrupted_export_only_publishes_complete_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(full, "LIVE", tmp_path)
    monkeypatch.setattr(full, "check", lambda: None)
    monkeypatch.setattr(full, "init", lambda *args, **kwargs: None)
    monkeypatch.setattr(full, "verify_native_parity", lambda shape: None)
    seeds = [f"S15_BLOCK1_{i:07d}" for i in range(192)]
    monkeypatch.setattr(full, "block1", lambda: seeds)
    meta = dict(sha256="a" * 64, contract=dict(clock=dict(version=1), hashes=dict(raw="b" * 64)))
    monkeypatch.setattr(full, "pinned", lambda version: (tmp_path / "v1.pt", meta))
    calls = []

    def fixture(seed):
        calls.append(seed)
        if len(calls) == 2:
            raise InterruptedError()
        row = dict(
            seed=seed,
            status="terminal",
            steps=10,
            win=False,
            floor=1,
            act=1,
            a1=False,
            a2=False,
            deck_size=10,
            reached_a1_boss=False,
            reached_a2_boss=False,
            reached_a3_boss=False,
        )
        trace = full.Trace(seed).t
        trace.rewards.append(
            dict(
                act=1,
                skip=True,
                max_probability=0.8,
                cards=[dict(id="CARD.X", name="X", picked=False)],
            )
        )
        return row, trace, []

    monkeypatch.setattr(full, "play", fixture)
    folder = full.evaluate(1, "raw", limit=1)
    with pytest.raises(InterruptedError):
        full.evaluate(1, "raw", limit=2)
    assert json.loads((folder / "summary.json").read_bytes())["seeds"] == 1
    full.evaluate(1, "raw", limit=2)
    report = json.loads((folder / "summary.json").read_bytes())
    assert report["seeds"] == 2 and report["card_reward"]["all_cards"][0]["skip_rate_pct"] == 100
    assert calls == [seeds[0], seeds[1], seeds[1]]
    with pytest.raises(ValueError, match="shrink"):
        full.evaluate(1, "raw", limit=1)


@pytest.mark.skipif(not os.getenv("S15_FULL_EVAL_SMOKE"), reason="opt-in one-seed evaluation")
def test_v768_ema5m_smoke():
    root = Path(os.environ["S15_FULL_EVAL_SMOKE"]).resolve()
    assert root != full.LIVE.parent.resolve()
    run = root / full.LIVE.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "segments.jsonl").touch()
    full.idle_process(full.psutil.Process())
    folder = full.evaluate(768, limit=1, idle=True, output=run / "ema-eval")
    with patch.object(full, "init", side_effect=AssertionError("unexpected host")):
        assert full.evaluate(768, limit=1, idle=True, output=run / "ema-eval") == folder
    data = json.loads((folder / "summary.json").read_bytes())
    (row,) = json.loads((folder / "receipts.json").read_bytes())
    route = json.loads((folder / "routes/S15_BLOCK1_0000000.json").read_bytes())
    assert row == route["receipt"] and (row["steps"], row["act"], row["win"]) == (566, 3, False)
    assert len(route["acts"]) == 3 and any(m["phase"] == "card_reward" for m in route["menus"])
    assert data["card_reward"]["decisions"] == 15 and data["card_reward"]["skips"] == 3
    assert data["card_values"] and data["value_calibration"]
    assert data["shop"]["visits"] == 4 and data["rest_site"]["smith_chosen"] == 6
    assert data["combat_profile"]["by_room"]["Elite"]["fights"] == 2


def test_inventory_resume_and_eligible_states():
    inv = full.inventory.Inventory()
    relic, potion = {"id": "RELIC.A"}, {"id": "POTION.A"}
    resumed = full.inventory.Inventory()
    for i in range(18):
        t = SimpleNamespace(samples={}, relics={"RELIC.A": ("equipped", relic)},
                            potions={"POTION.A": ("belt", potion)})
        player = dict(relics=[relic] if i == 0 else [], potion_slots=[0 if i == 1 else -1])
        act = 2 if i == 17 else 1
        frame = SimpleNamespace(steps=1, actions=[], state=dict(context=dict(act=act), player=player))
        full.inventory.observe(t, str(i), frame, 0)
        t.inventory_probe = inv.save(t)
        resumed.extend(*full.inventory.unpack(t))
    assert resumed.samples == inv.samples and resumed.items == inv.items
    assert resumed.counts == {1: 16, 2: 1}

    def infer(state, actions):
        player = state["player"]
        if player.get("potions"):
            return state["context"]["act"]
        return 0

    result = full.inventory.score(resumed, infer, lambda: None, str)
    r, p = result["relic_values"][0], result["potion_values"][0]
    assert r["base_n"] == p["base_n"] == 16
    assert p["by_act"]["2"] == dict(delta_v=2, base_n=1, stderr=None)
    assert p["stderr"] == pytest.approx(1 / 16)
    assert resumed.samples[0]["state"]["player"]["potion_slots"] == [-1]
    with pytest.raises(ValueError, match="baseline"):
        full.inventory.score(resumed, lambda *_: 1, lambda: None, str)
    with pytest.raises(ValueError, match="Nonfinite"):
        full.inventory.score(resumed, lambda s, a: float("nan") if infer(s, a) else 0,
                             lambda: None, str)
