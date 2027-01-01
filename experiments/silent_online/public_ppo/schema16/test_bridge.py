"""Fixture-only S15 dispatch, digest replay, practice and S16 evaluation."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from . import bridge, greedy, inference, model, offline
from .observation import ACTION_INDEX, Frame, commands
from .reward_capture import ENV, isolated_trace
from .test_inventory import merchant
from .test_lane import battle, frame, prize


@pytest.fixture(autouse=True)
def original_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))


class Script:
    """Standalone public fixture. No binary, subprocess, saves or host RNG."""

    def __init__(self, path=None, *, first_combat=False):
        self.map = frame()
        self.map["choices"] = self.map["choices"][:1]
        self.opening = battle(self.map)
        self.reward = prize(self.opening)
        self.terminal = dict(decision="game_over", context=self.opening["context"], victory=False)
        self.path = path
        self.first_combat = first_combat
        self.offered = 1
        self.sent = []
        self.reads = 0

    def reset(self, *args):
        self.sent.clear()
        if self.first_combat:
            return deepcopy(self.opening)
        return deepcopy(self.map)

    def request(self, data):
        assert data == dict(cmd="get_map")
        self.reads += 1
        return dict(type="map", context=self.map["context"], rows=deepcopy(self.map["map_rows"]))

    def step(self, cmd):
        assert cmd["cmd"] == "action"
        self.sent.append(cmd["action"])
        if cmd["action"] == "select_map_node":
            assert cmd["args"] == dict(row=1, col=0)
            return deepcopy(self.opening)
        if cmd["action"] == "end_turn":
            if self.path:
                with self.path.open("a", encoding="utf-8") as file:
                    file.write(
                        json.dumps(
                            dict(version=1, act=1, floor=2, room="Monster", potions=self.offered)
                        )
                        + "\n"
                    )
            return deepcopy(self.reward)
        assert cmd["action"] in ("select_card_reward", "skip_card_reward", "choose_card_reward")
        return deepcopy(self.terminal)

    def close(self):
        pass


def test_default_map_reader_on_macro_start_and_mid_act_regeneration():
    class Replacement(Script):
        def reset(self, *args):
            self.sent.clear()
            return deepcopy(self.reward)

        def request(self, data):
            assert data == dict(cmd="get_map")
            self.reads += 1
            rows = deepcopy(self.map["map_rows"])
            if self.sent:
                # The public replacement no longer forces an elite on this arm.
                rows[3][0]["type"] = rows[3][1]["type"] = "RestSite"
            return dict(
                type="map",
                context=self.reward["context"],
                rows=rows,
                current_coord=dict(row=1, col=0),
            )

        def step(self, cmd):
            self.sent.append(cmd["action"])
            result = deepcopy(self.reward)
            result["player"]["relics"] = [dict(id="RELIC.GOLDEN_COMPASS")]
            return result

    script = Replacement()
    session = bridge.make_lane(script, audit=True)
    session.reset("opaque")
    assert script.reads == 1 and session.public_decision.context["path.forced_elite"] == 1
    session.step(session.frame.actions[0])
    assert script.reads == 2 and session.public_decision.context["path.possible_elite"] == 0
    assert session.student.lane.history.map.compass
    session.step(session.frame.actions[0])
    assert script.reads == 2
    assert session.restore_verified(session.snapshot(), session.public_proof()) is session.frame
    assert script.reads == 4 and session.public_decision.context["path.possible_elite"] == 0
    session.close()


def test_s15_digest_replay_refreshes_prefix_and_rejects_bad_transcript():
    with isolated_trace() as (env, reader):
        script = Script(Path(env[ENV]))
        session = bridge.make_lane(script, fresh=True, reader=reader)
        session.reset("fixture")
        assert session.public_decision.actions[0]["path.forced_elite"] == 1
        session.step(session.frame.actions[0])
        assert session.student.lane.history.pools.hallway == ["NIBBITS_WEAK"]
        session.step(session.frame.actions[0])
        public = session.public_snapshot()
        saved = session.snapshot()
        current = session.public_decision
        assert session.teacher_target(current.base.bindings, (0.0, 1.0)) == (current, (0.0, 1.0))
        assert current.context["drop.raw"] == pytest.approx(0.3)
        assert current.context["path.Elite.nearest"] == 3
        assert "fixture" not in json.dumps(public)
        session.restore(saved)
        assert session.public_snapshot() == public
        assert session.public_decision == current
        assert script.reads == 2
        bad = deepcopy(saved)
        bad["choices"][1][0] = "changed"
        with pytest.raises(ValueError, match="Divergent replay"):
            session.restore(bad)
        assert script.sent == ["select_map_node"]
        with pytest.raises(ValueError, match="published"):
            session.public_snapshot()
        with pytest.raises(ValueError, match="Missing"):
            session.teacher_target(current.base.bindings, (0.0, 1.0))
        session.close()


def test_optional_public_proof_checks_every_frame_and_offer_before_further_commands():
    with isolated_trace() as (env, reader):
        script = Script(Path(env[ENV]))
        lane = bridge.make_lane(script, fresh=True, reader=reader, audit=True)
        lane.reset("private-fixture")
        for _ in range(3):
            lane.step(lane.frame.actions[0])
        proof = json.loads(json.dumps(lane.public_proof()))
        assert len(proof["steps"]) == 4 and "private-fixture" not in json.dumps(proof)
        saved = lane.snapshot()
        assert lane.restore_verified(saved, proof).done and lane.public_proof() == proof
        with pytest.raises(ValueError, match="public replay receipt"):
            lane.restore_verified(saved, dict(proof, version="unrelated"))
        with pytest.raises(ValueError, match="length differs"):
            lane.restore_verified(saved, dict(proof, steps=proof["steps"] + ["extra"]))
        assert lane.frame is None
        bad = deepcopy(proof)
        bad["steps"][1] = "incorrect"
        with pytest.raises(ValueError, match="diverged at step 1"):
            lane.restore_verified(saved, bad)
        assert lane.frame is None and script.sent == ["select_map_node"]
        script.offered = 0
        with pytest.raises(ValueError, match="diverged at step 2"):
            lane.restore_verified(saved, proof)
        assert lane.frame is None and script.sent == ["select_map_node", "end_turn"]
        with pytest.raises(ValueError, match="published"):
            lane.public_snapshot()
        script.offered = 1
        assert lane.restore_verified(saved, proof).done
        lane.reset("different-private-fixture")
        assert lane.public_proof()["steps"] == proof["steps"][:1]
        lane.public_decision.context["travel.hp"] = 11
        with pytest.raises(ValueError, match="unmodified"):
            lane.public_proof()
        with pytest.raises(ValueError, match="Modified S16"):
            lane.step(lane.frame.actions[0])
        assert not script.sent
        lane.close()


def test_practice_authenticates_original_before_mode_change():
    script = Script()
    initial = Frame(script.opening)
    observed = offline.Lane().observe(initial)
    step = offline.recorded(initial, observed, 0)
    _, (first, _) = offline.practice(Frame(script.reward), steps=[step])
    assert first.base.mode == 0 and observed.base.mode == 1
    with pytest.raises(ValueError, match="projection diverged"):
        offline.practice(Frame(script.reward), steps=[replace(step, proof="invalid")])


def test_restore_boundaries_validate_and_consume_historical_offers():
    with isolated_trace() as (env, reader):
        script = Script(Path(env[ENV]), first_combat=True)
        lane = bridge.make_lane(script, reader=reader, mode=0, read_map=lambda: None)
        for floor in (1, 2):
            with script.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(dict(version=1, act=1, floor=floor,
                                           room="Monster", potions=1)) + "\n")
        lane.reset("historical")
        assert reader.drain() == ()
        before = reader.offset
        lane.step(lane.frame.actions[0])
        assert reader.offset > before and reader.drain() == ()
        lane.close()


def test_recorded_step_binds_public_inputs_even_when_commands_match():
    script = Script()
    initial = Frame(script.map)
    observed = offline.Lane.new_game().observe(initial)
    step = offline.recorded(initial, observed, 0)
    lane, records = offline.replay([step], Frame(script.opening), fresh=True)
    assert records[0] == observed and lane.history.pools.hallway == ["NIBBITS_WEAK"]
    changed = deepcopy(initial.state)
    changed["player"]["hp"] += 1
    with pytest.raises(ValueError, match="projection diverged"):
        offline.replay([replace(step, frame=Frame(changed))], Frame(script.opening), fresh=True)
    with pytest.raises(ValueError):
        offline.recorded(initial, observed, True)
    with pytest.raises(ValueError, match="Invalid public replay index"):
        offline.replay([replace(step, index=False)], Frame(script.opening), fresh=True)
    with pytest.raises(ValueError, match="Choose an existing lane"):
        offline.replay([], initial, fresh=True, lane=lane)
    with pytest.raises(ValueError, match="legal logits only"):
        offline.evaluate(initial, observed, [], grouped=True)
    with pytest.raises(ValueError, match="mode"):
        bridge.make_lane(script, mode=True)
    with pytest.raises(ValueError, match="fresh game"):
        bridge.make_lane(script, prefix={}, fresh=True)
    with pytest.raises(ValueError, match="current public boundary"):
        offline.start_prefix(offline.Lane())


def test_original_event_preview_and_selector_bind_the_previous_option(tmp_path):
    class Carving(Script):
        serial = 0
        side = tmp_path / "carving-selector.jsonl"

        def step(self, cmd):
            self.sent.append(cmd["action"])
            if cmd["action"] == "select_map_node":
                return deepcopy(prompt)
            if cmd["action"] == "choose_option":
                assert cmd["args"] == {"option_index": 1}
                self.serial += 1
                trace = dict(
                    serial=self.serial,
                    caller="WoodCarvings",
                    entry="FromDeckGeneric",
                    amounts={},
                    family="EVENT",
                    id=prompt["event_id"],
                    min=1,
                    max=1,
                    options=[card["id"]],
                )
                with self.side.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(trace) + "\n")
                return deepcopy(chooser)
            assert cmd["action"] == "select_cards"
            return deepcopy(self.terminal)

    script = Carving()
    card = dict(id="CARD.STRIKE_SILENT")
    script.map["choices"][0]["type"] = "Unknown"
    player = script.map["player"]
    player.update(
        deck=[card],
        relics=[dict(id="RELIC." + key) for key in ("BING_BONG", "LUCKY_FYSH", "TOXIC_EGG")],
    )
    prompt = dict(
        decision="event_choice",
        event_id="EVENT.WOOD_CARVINGS",
        player=player,
        context=dict(script.map["context"], floor=2),
        options=[
            dict(
                text_key="WOOD_CARVINGS.pages.INITIAL.options.BIRD", vars={"BirdCard": "PECK.title"}
            ),
            dict(
                text_key="WOOD_CARVINGS.pages.INITIAL.options.TORUS",
                vars={"ToricCard": "TORIC_TOUGHNESS.title"},
            ),
        ],
        targets=[dict(tags=[], type="Attack", cost=1, upgraded=False, enchanted=False)],
    )
    chooser = dict(
        decision="card_select",
        min_select=1,
        max_select=1,
        player=player,
        cards=[card],
        context=prompt["context"],
    )
    session = bridge.make_lane(script, fresh=True, audit=True)
    session.reset("fixture")
    session.step(session.frame.actions[0])
    assert "targets" not in session.frame.state
    assert session.student.lane.last[0].state["targets"] == prompt["targets"]
    assert session.public_decision.context["event.seen.WOOD_CARVINGS"] == 1
    session.step(session.frame.actions[1])
    d = session.public_decision
    assert d.actions[0]["add.gold"] == 30 and d.actions[0]["delta.upgraded"] == 2
    assert d.context["path.forced_elite"] == 1 and d.actions[0]["add.unrevealed"] == 0
    session.restore_verified(session.snapshot(), session.public_proof())
    assert session.public_decision == d
    assert session.step(session.frame.actions[0]).done
    session.close()


def test_original_shop_selector_receipt_across_replay_and_dispatch(tmp_path):
    class MerchantScript(Script):
        serial = 0
        side = tmp_path / "selectors.jsonl"

        def step(self, cmd):
            self.sent.append(cmd["action"])
            if cmd["action"] == "select_map_node":
                return deepcopy(stock)
            if cmd["action"] == "remove_card":
                self.serial += 1
                trace = dict(
                    serial=self.serial,
                    caller="MerchantCardRemovalEntry",
                    entry="FromDeckForRemoval",
                    amounts={},
                    family="HOOK",
                    id="HOOK.MERCHANT_CARD_REMOVAL_ENTRY",
                    min=0,
                    max=1,
                    options=[c["id"] for c in deck],
                )
                with self.side.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(trace) + "\n")
                return deepcopy(selector)
            assert cmd["action"] == "select_cards"
            assert cmd["args"] == dict(indices="0")
            return deepcopy(self.terminal)

    script = MerchantScript()
    script.map["choices"][0]["type"] = "Unknown"
    stock = merchant(dict(id="RELIC.MAW_BANK", is_used_up=False))
    stock["context"] = dict(script.map["context"], floor=2, room_type="Shop")
    deck = [dict(id="CARD.STRIKE_SILENT")] * 2 + [dict(id="CARD.SURVIVOR")]
    stock["player"]["deck"] = deck
    script.map["player"] = stock["player"]
    selector = dict(
        decision="card_select",
        player=stock["player"],
        cards=deck,
        min_select=0,
        max_select=1,
        context=stock["context"],
        can_skip=True,
        card_selection=dict(kind="remove"),
    )
    session = bridge.make_lane(script, fresh=True)
    session.reset("fixture")
    session.step(session.frame.actions[0])
    assert session.public_decision.context["path.forced_elite"] == 1
    session.step(next(c for c in session.frame.actions if c.kind == "remove_card"))
    pick = session.public_decision
    saved = session.snapshot()
    prefix = session.public_snapshot()
    assert session.source["entry"] == "FromDeckForRemoval"
    assert pick.actions[0]["shop.gold_after"] == 70 and pick.actions[0]["shop.maw_breaks"]
    assert pick.context["path.forced_elite"] == 1 and pick.context["deck.size"] == 3
    assert all(c.kind == "select_cards" for c in session.frame.actions)
    assert tuple(pick.base.bindings) == session.frame.actions
    session.restore(saved)
    assert session.public_snapshot() == prefix and session.public_decision == pick
    assert session.serial == 2
    selected, receipt = offline.evaluate(*session.student.lane.last, [0, 0, 0.3], grouped=True)
    assert receipt.groups == ((0, 1), (2,)) and selected == 0
    session.step(session.public_decision.base.bindings[selected])
    assert session.frame.done and session.student.lane.history.merchant is None
    session.close()


@pytest.mark.parametrize("nonzero,grouped", [(False, False), (True, True)])
def test_end_to_end_macro_combat_reward_and_terminal(tmp_path, nonzero, grouped):
    with isolated_trace() as (env, reader):
        script = Script(Path(env[ENV]))
        lane = bridge.make_lane(script, reader=reader, fresh=True)
        lane.reset("fixture")
        actor = model.Actor()
        if nonzero:
            with torch.no_grad():
                actor.s16.action[ACTION_INDEX["add.skip"], -1] = 50
        frozen = inference.Frozen(actor)
        result = lane.evaluate(
            frozen, max_steps=3, grouped=grouped, receipts_directory=tmp_path if grouped else None
        )
        assert result.steps == 3 and result.grouped == grouped
        assert result.prefix == lane.public_snapshot()
        assert lane.public_decision is None and lane.frame.done
        assert lane.student.lane.history.pools.hallway == ["NIBBITS_WEAK"]
        assert lane.student.lane.history.drops.rolled == 1
        assert script.sent[:2] == ["select_map_node", "end_turn"]
        if grouped:
            assert script.sent[-1] == "skip_card_reward"
            lines = (tmp_path / (greedy.VERSION + ".jsonl")).read_text().splitlines()
            assert len(lines) == len(result.receipts) == 3
            assert all(json.loads(row)["rule"] == greedy.VERSION for row in lines)
        else:
            assert result.receipts == () and not list(tmp_path.iterdir())
        lane.close()


def test_grouped_receipt_failure_is_detected_before_dispatch(tmp_path):
    script = Script()
    lane = bridge.make_lane(script, fresh=True)
    lane.reset("fixture")
    public, decision = lane.student.lane.last
    scores = (1.0,) * len(decision.base.bindings)
    index, receipt = offline.evaluate(public, decision, scores, grouped=True)
    invalid = inference.Pick(
        index, decision.base.bindings[index], replace(receipt, public_sha256="bad"), scores
    )
    policy = SimpleNamespace(choose=lambda *args, **kwargs: [invalid])
    with pytest.raises(ValueError, match="Grouped receipt"):
        lane.evaluate(policy, max_steps=1, grouped=True)
    with pytest.raises(NotADirectoryError):
        lane.evaluate(policy, max_steps=1, grouped=True, receipts_directory=tmp_path / "absent")
    prior = greedy.save_receipts(tmp_path, [receipt])
    with pytest.raises(FileExistsError):
        lane.evaluate(policy, max_steps=1, grouped=True, receipts_directory=tmp_path)
    assert (
        not script.sent and json.loads(prior.read_text())["public_sha256"] == receipt.public_sha256
    )
    lane.close()


def test_bounded_and_practice_starts_without_hidden_prefix():
    script = Script(first_combat=True)
    lane = bridge.make_lane(script, fresh=True, mode=0, read_map=lambda: None)
    lane.reset("fixture")
    assert lane.public_decision.base.mode == 0
    assert lane.student.lane.history.pools.hallway == ["NIBBITS_WEAK"]
    actor = inference.Frozen(model.Actor())
    with pytest.raises(RuntimeError, match="budget"):
        lane.evaluate(actor, max_steps=1)
    assert script.sent == ["end_turn"]
    assert lane.public_decision.base.mode == 0
    ctx = lane.public_decision.context
    assert ctx["fight.seen.NIBBITS_WEAK"] == 1
    assert not {"drop.raw", "path.paths", "hallway.count"} & ctx.keys()
    with pytest.raises(ValueError, match="positive"):
        lane.evaluate(actor, max_steps=0)
    fake = SimpleNamespace(
        choose=lambda *args, **kwargs: [
            inference.Pick(0, deepcopy(lane.frame.actions[0]), None, (0.0, 0.0))
        ]
    )
    with pytest.raises(ValueError, match="unbound"):
        lane.evaluate(fake, max_steps=1)
    assert script.sent == ["end_turn"]
    lane.close()


def test_bound_practice_prefix_matches_current_public_position_and_history():
    script = Script()
    original = bridge.make_lane(script, fresh=True)
    original.reset("unpublished")
    original.step(original.frame.actions[0])
    prefix = json.loads(json.dumps(original.practice_prefix()))
    assert "unpublished" not in json.dumps(prefix)
    original.close()

    practice = bridge.make_lane(Script(first_combat=True), mode=0, prefix=prefix)
    practice.reset("other-opaque-save")
    assert practice.practice_prefix() == prefix
    assert practice.public_decision.base.mode == 0
    practice.step(practice.frame.actions[0])
    ctx = practice.public_decision.context
    assert ctx["path.Elite.nearest"] == 3 and ctx["hallway.count"] == 1
    assert "drop.raw" not in ctx  # no capture in this replay
    practice.close()

    current = Frame(script.opening)
    lane, series = offline.practice(current, prefix=prefix)
    assert lane.history.pools.hallway == ["NIBBITS_WEAK"] and series[0].base.mode == 0
    changed = deepcopy(script.opening)
    changed["player"]["hp"] += 1
    with pytest.raises(ValueError, match="starting position"):
        offline.practice(Frame(changed), prefix=prefix)
    with pytest.raises(ValueError, match="decision-bound"):
        offline.practice(current, prefix=lane.snapshot())
    with pytest.raises(ValueError, match="starting position"):
        offline.distill_replay((), Frame(changed), (), prefix=prefix)
    bad = deepcopy(prefix)
    bad["anchor"] = ""
    with pytest.raises(ValueError, match="starting position"):
        offline.practice(current, prefix=bad)
    practice = bridge.make_lane(Script(first_combat=True), mode=0, prefix=bad)
    with pytest.raises(ValueError, match="starting position"):
        practice.reset("other-opaque-save")
    assert practice.frame is practice.public_decision is None
    with pytest.raises(ValueError, match="published"):
        practice.public_snapshot()
    practice.close()


def test_teacher_chronology_exact_command_types_and_coverage():
    script = Script()
    states = [script.map, script.opening, script.reward]
    actions = [commands(s) for s in states]
    steps = [
        offline.Step(Frame(state, menu), 0, menu[0].kind, menu[0].args)
        for state, menu in zip(states, actions, strict=True)
    ]
    targets = [(menu, (0.0,) * len(menu)) for menu in actions]
    lane, pairs = offline.distill_replay(steps, Frame(script.terminal), targets, fresh=True)
    assert len(pairs) == 3 and pairs[2][0].context["path.Elite.nearest"] == 3
    assert lane.history.pools.hallway == ["NIBBITS_WEAK"]
    with pytest.raises(ValueError):
        offline.distill_replay(steps, Frame(script.terminal), targets[:-1], fresh=True)
    bad = replace(steps[0], args=dict(row=True, col=0))
    with pytest.raises(ValueError, match="diverged"):
        offline.distill_replay([bad, *steps[1:]], Frame(script.terminal), targets, fresh=True)
    with pytest.raises(ValueError, match="Distillation"):
        offline.distill(pairs[0][0], (SimpleNamespace(kind=bad.kind, args=bad.args),), (0.0,))


def test_paired_follows_original_dual_observe_align_and_step():
    from schema15 import distill_collect as source

    class Addresses(dict):
        # A false-y mapping selects S15 reference projections in this CPU fixture.
        local = None

    class Owner(source.Dual):
        def __init__(self, path):
            self.env = source.Lane(Script(path))
            self.env.reset("opaque")
            self.cache = Addresses()
            self.teacher = SimpleNamespace(encoder=object())
            self.control = SimpleNamespace(
                practice=SimpleNamespace(active=None), _observe=self.fixture
            )
            self.facts = source.Facts()
            self.bad = False

        def fixture(self, encoder):
            frame = self.env.frame
            d = source.project_student(
                frame.state, frame.actions, calculate=True, facts=self.env.route_facts(self.facts)
            )
            self.cache.local = {("test", i): i for i in range(len(d.board))}
            obs = SimpleNamespace(
                actions=dict(bindings=d.bindings, refs=d.refs),
                public=dict(macro=d.macro, mode=d.mode, refs=self.cache.local),
            )
            batch = dict(
                refs=d.refs,
                macro=[d.macro],
                mode=[d.mode],
                event_bias=d.event_bias,
                private=object(),
                legal=[not self.bad] * len(d.menu),
            )
            return obs, batch, None

        def observe(self, frame):
            obs, batch, self.original = super().observe(frame)
            return obs, batch, self.original

    with isolated_trace() as (env, reader):
        owner = Owner(Path(env[ENV]))
        paired = bridge.Paired(owner, fresh=True, reader=reader)
        actor = inference.Frozen(model.Actor())
        with pytest.raises(ValueError, match="stale paired"):
            paired.step(owner.env.frame.actions[0])
        records = []
        while not paired.frame.done:
            obs, batch, decision = paired.observe()
            assert decision.base is owner.original and "private" in batch
            records.append(decision)
            with pytest.raises(ValueError, match="repeated"):
                paired.observe()
            view, _ = paired.student.lane.last
            (pick,) = actor.choose((view,), (decision,))
            assert offline.distill(decision, obs.actions["bindings"], pick.logits)[0] is decision
            with pytest.raises(ValueError, match="current paired"):
                paired.step(deepcopy(pick.command))
            assert paired.step(pick.command) is owner.env.frame
        assert len(records) == 3 and records[-1].context["path.Elite.nearest"] == 3
        assert records[-1].context["drop.raw"] == pytest.approx(0.3)
        assert "opaque" not in json.dumps(paired.student.snapshot())
        with pytest.raises(ValueError, match="starting frame"):
            bridge.Paired(owner)
        owner.env.reset("opaque")
        owner.bad = True
        with pytest.raises(ValueError, match="mask"):
            bridge.Paired(owner, fresh=True).observe()
        owner.env.close()
