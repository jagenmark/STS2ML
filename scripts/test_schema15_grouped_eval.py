from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

import schema15_grouped_eval as runner
from schema15_grouped_greedy import Selector, choose, groups_for
from schema15.tests.fixtures import fight, view

panel = runner.scratch.panel


@pytest.mark.parametrize("fail", [False, True])
def test_one_time_followup(tmp_path, monkeypatch, fail):
    scratch = runner.scratch
    monkeypatch.setattr(scratch, "LIVE", tmp_path / "live")
    monkeypatch.setattr(scratch, "check", lambda: None)
    monkeypatch.setattr(panel, "checkpoint", lambda root, v: None)
    calls = []

    def compare(*args):
        calls.append(args)
        if fail:
            raise ValueError("private panel failure")
        scratch.write_json(tmp_path / "comparison.json", {})
        return tmp_path

    monkeypatch.setattr(runner, "evaluate", compare)
    scratch.grouped_followup(7168, 6)
    assert not calls
    folder = tmp_path / "s15-two-stage-v2-v7168-request"
    folder.mkdir()
    scratch.write_json(folder / "pending.json", dict(
        version=7168, policy=runner.POLICY, seeds=192, actors=list(scratch.KEYS)
    ))
    scratch.grouped_followup(6656, 6)
    assert not calls
    scratch.grouped_followup(7168, 6)
    scratch.grouped_followup(7168, 6)
    assert calls == [(7168, 6, 192)]
    assert (folder / ("failed.json" if fail else "completed.json")).is_file()


def combat():
    state = fight()
    state["player"]["relics"] = []
    state["player_powers"] = []
    for enemy in state["enemies"]:
        enemy["powers"] = []
    card = dict(
        id="CARD.STRIKE_SILENT",
        type="Attack",
        cost=1,
        upgrades=0,
        can_play=True,
        target_type="AnyEnemy",
        stats={"damage": 6},
        damage_by_target=[dict(target_index=i, damage=6) for i in (10, 20)],
        sequence=dict(
            cost_without_free=1, target_plays=[dict(target_index=i, play_count=1) for i in (10, 20)]
        ),
    )
    state["hand"] = [dict(deepcopy(card), index=i) for i in range(3)]
    return state


def test_target_and_mass():
    s = combat()
    d = view(s, calculate=True)
    groups = groups_for(s, d)
    assert tuple(groups) == ((0, 2, 4), (1, 3, 5))
    logits = np.log([0.15, 0.12, 0.15, 0.12, 0.15, 0.11, 0.20])
    assert choose(logits, groups, 6) == 0
    assert choose([0, 0, 1, 0, 2, 0, -1], groups, 4) == 4
    assert choose([1e30] * 7, groups, 0) == 0
    assert choose([1e30] * 7, ((1, 3, 5),), 0) == 1
    assert choose([0, 0, 0, 0, 0, 0, 10000], groups, 6) == 6


@pytest.mark.parametrize(
    "change",
    [
        dict(upgrades=1),
        dict(cost=0),
        dict(retain_this_turn=True),
        dict(sequence=dict(cost_without_free=2, play_count=1)),
        dict(stats={"damage": 9}),
    ],
)
def test_nonadjacent_matching_copies_only(change):
    s = combat()
    s["hand"][1].update(change)
    assert tuple(groups_for(s, view(s))) == ((0, 4), (1, 5))


def test_uncertain_and_ambiguous():
    s = combat()
    d = view(s)
    for card in s["hand"]:
        card["affliction_state"] = {"unknown": True}
    assert not groups_for(s, d)
    s = combat()
    s["hand"][1]["index"] = 0
    assert not groups_for(s, d)
    s = combat()
    assert not groups_for(s, replace(d, refs=(d.refs[2], *d.refs[1:])))
    d.bindings[0].args["target_index"] = 20
    assert not groups_for(s, d)
    d = view(s)
    menu = (replace(d.menu[0], reasons=("hidden",)), *d.menu[1:])
    assert tuple(groups_for(s, replace(d, menu=menu))) == ((1, 3, 5), (2, 4))


def test_panel_uses_original_binding_and_checks(monkeypatch, tmp_path):
    s = combat()
    d = view(s, calculate=True)
    chosen = []
    env = NS(sequence_state=lambda st: st)
    trace = NS(
        start=lambda *a, **kw: NS(state=s, steps=0, done=False),
        observe=lambda frame: (None, None, d),
        step=lambda action: (
            chosen.append(action)
            or NS(state=dict(decision="game_over"), step_limit=False, won=False, done=True, steps=1)
        ),
        fights=[],
        last=None,
        choices=[],
    )
    result = NS(legal=np.ones(len(d.menu), dtype=bool), logits=np.full((1, len(d.menu)), -100.0))
    result.logits[0, [0, 2, 4, -1]] = np.log([0.15, 0.15, 0.15, 0.20])
    monkeypatch.setattr(panel, "ARM", tmp_path)
    monkeypatch.setattr(panel, "session", NS(env=env), raising=False)
    monkeypatch.setattr(panel, "actors", {"ema": NS(predict=lambda ds: result)}, raising=False)
    monkeypatch.setattr(panel.cross, "Trace", lambda game: trace)
    monkeypatch.setattr(panel, "guard", lambda: None)
    monkeypatch.setitem(panel.run_game.__globals__, "guard", lambda: None)
    job = ("seed", 0, "ema")
    assert "grouping" not in panel.play(job)
    assert chosen[-1] is d.bindings[-1]
    row = runner.play(job)
    assert chosen[-1] is d.bindings[0]
    assert row["grouping"]["changed_to_play_card"] == 1
    assert row["grouping"]["gameplay_changed"] == 1
    result.logits[0, 4] = 0
    stats = runner.play(job)["grouping"]
    assert stats["copy_only"] == 0 and stats["baseline_group_preserved"] == 1
    assert chosen[-1] is d.bindings[4]
    result.legal[0] = False
    with pytest.raises(ValueError, match="mask drift"):
        runner.play(job)
    result.legal[0] = True
    result.logits[0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid greedy"):
        runner.play(job)


def test_fast_projection_with_detached_sequence():
    from schema14_sequence_lane import _detach_hand
    from schema15.tests.fixtures import commands

    s = combat()
    hand = _detach_hand(s)
    env = NS(sequence_state=lambda state: dict(state, hand=hand), source=None)
    dual = NS(
        env=env,
        start=None,
        cache=panel.FastRows(panel._codec().json.encode),
        facts=panel.Facts(search=panel.Native(solve=panel.kernels().solve)),
    )
    _, _, d = panel.cross.Trace(dual).observe(NS(state=s, actions=commands(s)))
    selector = Selector(env)
    logits = [-1.0] * len(d.menu)
    logits[-1] = 0.0
    assert selector(s, d, logits, len(logits) - 1) == 0
    assert selector.stats["grouped"] == 1
    assert not groups_for(s, d)


def test_private_prefix_is_paired_and_cannot_reuse_baseline(monkeypatch, tmp_path):
    import json
    from contextlib import nullcontext

    scratch = runner.scratch
    live = tmp_path / "live"
    folder = live / "paired-v7"
    folder.mkdir(parents=True)
    (tmp_path / "artifacts").mkdir()
    seeds = ["first", "second"]
    report = dict(version=7, checkpoint="sha", seeds=seeds, summary={})
    for key in scratch.KEYS:
        report[key] = [dict(seed=s, won=False) for s in seeds]
        report["summary"][key] = dict(wins=0)
        for i, seed in enumerate(seeds):
            row = dict(
                seed=seed,
                index=i,
                actor=key,
                checkpoint="sha",
                won=False,
                capped=False,
                steps=1,
                routed=dict(combat=1),
            )
            scratch.write_json(folder / f"block1-{key}-{i:03}.json", row)
    dashboard = live / "eval_v7_192.json"
    scratch.write_json(dashboard, report)
    original = dashboard.read_bytes()
    monkeypatch.setattr(scratch, "LIVE", live)
    monkeypatch.setattr(scratch, "REPO", tmp_path)
    monkeypatch.setattr(scratch, "check", lambda: None)
    monkeypatch.setattr(scratch, "verify_native_parity", lambda shape: None)
    monkeypatch.setattr(scratch, "block1", lambda: seeds)
    monkeypatch.setattr(scratch, "digest", lambda ck: "sha")
    monkeypatch.setattr(scratch, "torch", NS(set_num_threads=lambda n: None))
    monkeypatch.setattr(panel, "checkpoint", lambda root, v: "ck")
    monkeypatch.setattr(panel, "extract_actor_blob", lambda ck, k: k)
    monkeypatch.setattr(runner, "ProcessPoolExecutor", lambda *a, **kw: nullcontext(NS(map=map)))

    def fake(job, *, selector_factory):
        assert selector_factory is Selector and job[:2] == ("first", 0)
        return dict(
            seed=job[0],
            won=True,
            capped=False,
            steps=1,
            routed=dict(combat=1),
            act2_entry=None,
            act3_entry=None,
            rest_smith=0,
            rest_heal=0,
            card_reward_skip=0,
            card_reward_total=0,
            map_elite=0,
            grouping=dict(decisions=1, grouped=1, gameplay_changed=1, copy_only=0),
        )

    monkeypatch.setattr(panel, "play", fake)
    out = runner.evaluate(7, 1, 1)
    result = json.loads((out / "comparison.json").read_bytes())
    assert result["seeds"] == ["first"] and result["policy"] == runner.POLICY
    assert set(result["summary"]) == set(scratch.KEYS)
    assert all(v["grouped_vs_greedy"]["a_only"] == 1 for v in result["summary"].values())
    assert dashboard.read_bytes() == original and out.parent == tmp_path / "artifacts"
    report["ema"][1]["seed"] = "substitute"
    scratch.write_json(dashboard, report)
    with pytest.raises(ValueError, match="dashboard mismatch"):
        runner.evaluate(7, 1, 1)


def test_middle_strike_wins_and_ties_prefer_vanilla():
    s = combat()
    s["enemies"] = s["enemies"][:1]
    s["player"]["potions"] = []
    s["player"]["potion_slots"] = []
    strike = s["hand"][0]
    strike["damage_by_target"] = strike["damage_by_target"][:1]
    strike["sequence"]["target_plays"] = strike["sequence"]["target_plays"][:1]
    defend = dict(
        id="CARD.DEFEND_SILENT",
        type="Skill",
        upgrades=0,
        target_type="Self",
        cost=1,
        can_play=True,
        sequence=dict(cost_without_free=1, play_count=1),
        stats={"block": 5},
    )
    survivor = dict(defend, id="CARD.SURVIVOR", stats={"block": 8})
    s["hand"] = [dict(c, index=i) for i, c in enumerate([strike, defend, strike, survivor, strike])]
    d = view(s, calculate=True)
    logits = np.log([0.12, 0.25, 0.18, 0.20, 0.15, 0.10])
    groups = groups_for(s, d)
    assert groups == {(0, 2, 4): "play_card"}
    picked = choose(logits, groups, 1)
    assert picked == 2 and d.bindings[picked].args == dict(card_index=2, target_index=10)
    selector = Selector(NS(sequence_state=lambda state: state))
    assert selector(s, d, logits, 1) == 2
    assert selector.stats["nonadjacent_play_menus"] == 1
    assert choose([0.0, 0.0, 0.0, 0.0], ((1, 2), (0, 3)), 0) == 0
    assert choose([0.0, 0.0, 0.0], ((0, 1),), 1) == 1
    assert choose([0.0, -np.log(2), -np.log(2)], ((1, 2),), 0) == 0
    assert choose(logits, (), 1) == 1


def test_other_cards_and_position_sensitive_effects():
    s = combat()
    for c in s["hand"]:
        c.update(id="CARD.DAGGER_THROW", stats={"damage": 9})
    assert groups_for(s, view(s, calculate=True))
    s["player_powers"] = [dict(id="POWER.SIMPLETON_POWER", amount=1)]
    assert not groups_for(s, view(s))
    s["player_powers"] = []
    for c in s["hand"]:
        c.update(id="CARD.RAMPAGE")
    assert not groups_for(s, view(s))


def test_matching_static_modifier_only():
    s = combat()
    for i, c in enumerate(s["hand"]):
        c.update(enchantment_state=dict(id="ENCHANTMENT.SHARP", amount=1 + (i == 1)))
    assert tuple(groups_for(s, view(s))) == ((0, 4), (1, 5))
    for c in s["hand"]:
        c.update(enchantment_state=dict(id="ENCHANTMENT.GLAM", amount=1))
    assert not groups_for(s, view(s))


def prompt(purpose):
    entry, ident = {
        "discard": ("FromHandForDiscard", "CARD.SURVIVOR"),
        "exhaust": ("FromHand", "CARD.BURNING_PACT"),
        "combat_upgrade": ("FromHandForUpgrade", "CARD.ARMAMENTS"),
        "remove": ("FromDeckForRemoval", None),
        "upgrade": ("FromDeckForUpgrade", None),
    }[purpose]
    src = dict(entry=entry, purpose=purpose, amounts=dict(count=1))
    if ident:
        src.update(id=ident, family="CARD", level=0)
    cards = [
        dict(
            id="CARD.STRIKE_SILENT", cost=1, type="Attack", upgrades=0, index=i, stats={"damage": 6}
        )
        for i in range(2)
    ]
    s = dict(
        decision="card_select",
        min_select=1,
        max_select=1,
        cards=cards,
        selection_source=src,
        card_selection=dict(kind="upgrade" if purpose == "combat_upgrade" else purpose),
    )
    if ident:
        fight_state = combat()
        fight_state["hand"] = fight_state["hand"][:2]
        s.update(in_combat=True, combat_state=fight_state, player=fight_state["player"])
    else:
        s.update(player=dict(deck=deepcopy(cards), deck_size=2))
    return s


@pytest.mark.parametrize("purpose", ["discard", "exhaust", "combat_upgrade", "upgrade", "remove"])
def test_single_selection_only_with_provenance(purpose):
    s = prompt(purpose)
    d = view(s, calculate=True)
    expected = "upgrade" if purpose == "combat_upgrade" else purpose
    assert groups_for(s, d) == {(0, 1): expected}
    assert not groups_for(s, d, dict(s["selection_source"], purpose="transform"))
    assert not groups_for(dict(s, selection_source=None), d)
    assert not groups_for(dict(s, max_select=2), view(dict(s, max_select=2)))
    assert not groups_for(dict(s, subset_progress=dict(cursor=0, selected=[])), d)
    s["cards"][1]["cost"] = 0
    assert not groups_for(s, view(s, calculate=True))


def test_source_and_order_ambiguity():
    s = prompt("discard")
    src = s.pop("selection_source")
    s["selection_source"] = dict(id="CARD.SURVIVOR", kind="play_card")
    d = view(s, selection_source=src, calculate=True)
    assert groups_for(s, d, src)
    s["combat_state"]["hand"][1]["damage_by_target"][0]["damage"] = 5
    assert not groups_for(s, d, src)
    s = prompt("remove")
    s["player"]["deck"].insert(1, dict(id="CARD.DEFEND_SILENT", upgrades=0, cost=1))
    s["player"]["deck_size"] = 3
    assert not groups_for(s, view(s, calculate=True))
    s = prompt("upgrade")
    s["player"]["relics"] = [dict(id="RELIC.FRESNEL_LENS")]
    assert not groups_for(s, view(s, calculate=True))


def test_potions_respect_target_and_physical_slots():
    s = combat()
    s["hand"] = []
    player = s["player"]
    for potion in player["potions"]:
        potion.update(can_discard=True)
    player["potion_slots"] = [3, 0, -1]
    d = view(s, calculate=True)
    assert groups_for(s, d) == {
        (0, 2): "use_potion",
        (1, 3): "use_potion",
        (5, 6): "discard_potion",
    }
    assert choose([0, -3, 0.1, -3, 0.5, -2, -2], groups_for(s, d), 4) == 2
    for slots in ([3, -1, 0], [3, 3], None):
        player["potion_slots"] = slots
        assert not groups_for(s, d)
    player["potion_slots"] = [3, 0]
    player["potions"][0]["vars"] = {"damage": 40}
    assert not groups_for(s, view(s))


def test_preserve_equal_singleton_after_log_roundoff():
    assert choose(np.log([0.2, 0.1, 0.1]), ((1, 2),), 0) == 0


def test_optional_sorted_removal_and_unverified_hook():
    s = prompt("remove")
    s["min_select"] = 0
    s["cards"].reverse()
    d = view(s, calculate=True)
    assert groups_for(s, d) == {(1, 2): "remove"}
    assert choose([2, 0, 0], groups_for(s, d), 0) == 0
    for extra in (
        dict(level=1),
        dict(family="EVENT"),
        dict(id="RELIC.PAELS_TOOTH", family="RELIC"),
    ):
        stale = dict(s, selection_source=dict(s["selection_source"], **extra))
        assert not groups_for(stale, view(stale))


def test_unrelated_event_and_macro_potion_bindings():
    from schema15.tests.fixtures import macro_states

    reward, _, _, _, event, *_ = macro_states()
    player = dict(
        potion_slots=[8, 2],
        potions=[
            dict(id="POTION.BLOOD_POTION", index=i, can_use=True, target_type="AnyPlayer")
            for i in [8, 2]
        ],
    )
    for s in (reward, event):
        s["player"].update(player)
    d = view(reward)
    groups = groups_for(reward, d)
    assert groups == {(len(d.menu) - 2, len(d.menu) - 1): "use_potion"}
    assert not groups_for(event, view(event))
    assert not groups_for(dict(reward, from_event=True), d)
    assert not groups_for(dict(reward, options=[dict(option_id="POTION_KEEP")]), d)


@pytest.mark.parametrize("purpose", ["discard", "exhaust", "combat_upgrade", "remove", "upgrade"])
def test_selection_in_fast_evaluator_and_diagnostics(purpose):
    from schema15.tests.fixtures import commands

    s = prompt(purpose)
    s["min_select"] = 0
    source = s.pop("selection_source")
    env = NS(sequence_state=lambda state: state, source=source)
    dual = NS(
        env=env,
        start=None,
        cache=panel.FastRows(panel._codec().json.encode),
        facts=panel.Facts(search=panel.Native(solve=panel.kernels().solve)),
    )
    _, _, d = panel.cross.Trace(dual).observe(NS(state=s, actions=commands(s)))
    selector = Selector(env)
    assert selector(s, d, np.log([0.4, 0.25, 0.35]), 0) == 2
    family = "upgrade" if purpose == "combat_upgrade" else purpose
    assert selector.stats["grouped_" + family] == 1
    assert selector.stats["changed_to_" + family] == 1
    assert d.bindings[2].args == {"indices": "1"}
