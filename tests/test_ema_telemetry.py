"""Verify denominators and boundaries in the frozen panel's reporting."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace


repo = Path(__file__).resolve().parents[1]
path = repo / "artifacts/public-ppo-schema10-v114-main/ema-eval/telemetry.py"
ppo = repo / "experiments/silent_online/public_ppo"
spec = importlib.util.spec_from_file_location("ema_telemetry", path)
telemetry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(telemetry)


def test_ema_strength_counts_second_act3_boss_and_wins_across_panel(monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    from evaluate import summarize
    from observations import EpisodeTrace

    act3 = dict(status="terminal", act=3, reached_a1_boss=True, reached_a2_boss=True,
                reached_a3_boss=True, a1=True, a2=True, win=False, deck_size=25)
    receipts = [
        dict(act3, floor=48, act_floor=15, floors=[17, 16, 15]),
        dict(act3, floor=50, act_floor=15, floors=[17, 18, 15]),
        dict(act3, floor=49, act_floor=16),
        dict(act3, floor=51, floors=[17, 18, 16]),
        dict(act3, floor=49, win=True),
        dict(act3, status="step_limit", floor=49, act_floor=16),
    ]
    strength = summarize([(row, EpisodeTrace()) for row in receipts])["strength"]
    assert strength["act3_boss1_clear"] == dict(count=3, total=192, percent=1.5625)
    assert strength["act3_boss"]["count"] == 5
    assert strength["wins"]["count"] == 1


def test_burst_valuation_uses_deck_payload_for_both_levels(monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    from observations import card_valuation_items

    burst = dict(id="CARD.BURST", name="Burst", type="Skill", cost=1, max_upgrades=1,
                 stats={"skills": 1}, after_upgrade=dict(stats={"skills": 2}))
    pile = dict(burst, stats={"Skills": 2}, rarity="Rare", target_type="Self",
                stats_mode="base", keywords=[], can_play=True)
    del pile["after_upgrade"]
    items = list(card_valuation_items({(burst["id"], 0): (None, "deck", burst),
                                      (burst["id"], 1): (None, "pile", pile)}))
    base, upgraded = (item for _, _, item in items)
    assert base.keys() == upgraded.keys()
    assert {key for key in base if base[key] != upgraded[key]} == {
        "stats", "after_upgrade", "upgrades", "upgraded",
    }
    assert upgraded["stats"] == {"skills": 2}


def test_removals_include_unpicked_cards_and_deduplicate_curse_opportunities(monkeypatch):
    monkeypatch.syspath_prepend(str(ppo))
    monkeypatch.syspath_prepend(str(path.parent))
    from observations import EpisodeTrace, summarize_card_modifications, summarize_removals, summarize_shop

    strike = dict(id="CARD.STRIKE_SILENT", name="Strike", type="Attack")
    decay = dict(id="CARD.DECAY", name="Decay", type="Curse")
    regret = dict(id="CARD.REGRET", name="Regret", type="curse")
    deck = [strike, strike, dict(strike, upgrades=1), decay, regret]

    def select(trace, offers, selected="", *, source=None, kind=None, maximum=1):
        state = dict(decision="card_select", max_select=maximum,
                     cards=[dict(card, index=i) for i, card in enumerate(offers)],
                     card_selection=dict(kind=kind))
        action = SimpleNamespace(kind="select_cards" if selected else "skip_select", args={"indices": selected})
        trace.removal_action(state, action, source)

    first, second, third = (EpisodeTrace() for _ in range(3))
    first.shop_action({}, SimpleNamespace(kind="remove_card"))
    select(first, deck, "3", source=["remove_card", {}, {"price": 0}])
    select(first, [strike, decay, regret], "1,2", kind="remove", maximum=2)
    select(second, [strike, regret], source=["choose_option", {}, {"option": {"option_id": "REMOVE_CARD"}}])
    select(third, [strike], "0", kind="remove")
    select(third, [regret], "0", kind="transform")
    select(third, [strike, regret], "1", kind="discard")

    traces = first, second, third
    changes = summarize_card_modifications(traces)
    groups = changes["removals"]
    assert {key: group["opportunities"] for key, group in groups.items()} == dict(total=4, shop=1, other=3)
    for source, picked, offered in (("shop", 0, 1), ("other", 1, 3), ("total", 1, 4)):
        row = next(c for c in groups[source]["cards"] if c["name"] == "Strike")
        assert (row["picked"], row["offered"]) == (picked, offered)
        assert row["rate_pct"] == row["remove_rate_pct"]
    assert changes["transforms"]["cards"][0]["id"] == "CARD.REGRET"
    rows, curses = summarize_removals(traces, groups["total"])
    assert (rows, curses) == summarize_removals(traces)
    by_card = {(card["id"], card["upgrades"]): card for card in rows}
    assert by_card["CARD.STRIKE_SILENT", 0] == dict(
        id="CARD.STRIKE_SILENT", name="Strike", upgrades=0, is_curse=False, picked=1, offered=4, remove_rate_pct=25,
    )
    assert by_card["CARD.STRIKE_SILENT", 1]["picked"] == 0
    assert by_card["CARD.STRIKE_SILENT", 1]["offered"] == 1
    assert by_card["CARD.DECAY", 0]["remove_rate_pct"] == 100
    assert by_card["CARD.REGRET", 0]["remove_rate_pct"] == 33.33333
    assert curses == dict(runs_with_removable_curse=2, cards=[by_card["CARD.DECAY", 0], by_card["CARD.REGRET", 0]],
                          picked=2, offered=3, opportunities=4, remove_rate_pct=66.66667, all_remove_rate_pct=50)
    shop = summarize_shop(traces)
    assert (shop["remove_card"], shop["removals"], shop["gold_spent"], shop["unknown_prices"]) == (1, 1, 0, 0)
    assert summarize_removals([EpisodeTrace()])[1]["remove_rate_pct"] is None


def test_campfire_retries_count_once_per_visit_and_card_offers_require_a_completed_smith(monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    from evaluate import summarize_rest_site, summarize_smith

    choice = dict(act=1, floor=5, hp=40, max_hp=70, offered=["HEAL", "SMITH"], chosen="SMITH")
    skip = dict(act=1, floor=5, max_select=1, cards=[dict(id="a", name="A", picked=False)])
    pick = dict(skip, cards=[dict(id="a", name="A", picked=True)])
    first = SimpleNamespace(rest_site=[choice, choice, dict(choice, chosen="HEAL")], smith=[skip, skip])
    second = SimpleNamespace(rest_site=[choice, dict(choice, hp=65, chosen="HEAL")], smith=[pick])
    result = summarize_rest_site([first, second])
    assert (result["smith_offered"], result["smith_chosen"], result["smith_cancelled"]) == (2, 1, 2)
    assert result["heal_chosen"] == 2 and result["smith_rate_pct"] == 50
    row = next(r for r in result["hp_bins"] if r["decisions"])
    assert row["decisions"] == 2 and row["smith"]["pct"] == 50 and row["heal"]["pct"] == 100
    assert summarize_smith([skip, skip, pick])[0]["offered"] == 1


def test_campfire_bins_use_entry_hp_and_include_all_visits():
    bins = telemetry.hp_bins([
        dict(hp=24, max_hp=100, completed={"HEAL"}),
        dict(hp=25, max_hp=100, completed={"SMITH"}),
        dict(hp=39, max_hp=100, completed={"LIFT"}),
        dict(hp=94, max_hp=100, completed={"DIG"}),
        dict(hp=95, max_hp=100, completed={"HEAL"}),
        dict(hp=100, max_hp=100, completed={"SMITH"}),
        dict(completed={"SMITH"}),
    ])
    assert [row["decisions"] for row in bins] == [1, 2, 0, 0, 0, 1, 2]
    assert bins[0]["heal"] == {"count": 1, "pct": 100}
    assert bins[1]["special"]["lift"] == {"count": 1, "pct": 50}
    assert bins[2]["smith"]["pct"] is None
    assert bins[-2]["special"]["dig"]["pct"] == 100
    assert bins[-1]["heal"]["pct"] == 50


def test_route_uses_first_boss_per_act_and_energy_uses_observed_turns():
    def fight(room, **extra):
        return dict(act=3, room_type=room, start_hp=25, **extra)

    route_trace = SimpleNamespace(encounters=[
        fight("Elite", rounds=2, end_turns=1, unused_energy=2),
        fight("Boss", rounds=5, deck_size=30),
        fight("Boss", rounds=6, deck_size=31),
    ])
    failed_trace = SimpleNamespace(encounters=[fight("Elite", rounds=4, end_turns=3, unused_energy=0)])
    combat, route = telemetry.combat_and_route([route_trace, failed_trace])
    assert route["by_act"]["3"] == {"runs_reached_boss": 1, "avg_elites": 1, "avg_boss_deck_size": 30}
    assert combat["boss_entry_hp"] == {"1": None, "2": None, "3": 25}
    assert combat["by_room"]["Boss"]["fights"] == 2
    assert combat["by_room"]["Elite"]["avg_unused_energy"] == 0.5


def test_potion_room_matrix_and_discard_context():
    potion = dict(id="POTION.FIRE_POTION", name="Fire Potion")
    trace = SimpleNamespace(
        encounters=[dict(act=1, floor=8, room_type="Elite"), dict(act=1, floor=10, room_type="Elite")],
        potion_actions=[
            dict(potion, kind="obtained"),
            dict(potion, kind="used", act=1, floor=8, room_type="Elite", combat=True, rooms_held=2, turn=3),
            dict(potion, kind="used", combat=False, rooms_held=0),
            dict(potion, kind="discarded", context="full_belt_out_of_combat"),
        ],
    )
    potions = telemetry.potion_behavior([trace])
    assert potions["by_act_room"]["1"]["Elite"] == {"fights": 2, "used": 1, "avg_used": 0.5}
    assert potions["discarded"] == {"total": 1, "by_context": {"full_belt_out_of_combat": 1}}
    assert potions["items"][0] == dict(potion, obtained=1, used=2, discarded=1, avg_rooms_held=1, avg_turn=3)


def test_event_choice_denominators_use_opportunities_and_encounters():
    event = dict(id="EVENT.TEST", name="Test", act=1, options={"a": "A", "b": "B"})
    first = SimpleNamespace(event_visits={1: dict(event, offered={"a", "b"}, chosen={"a"})})
    second = SimpleNamespace(event_visits={1: dict(event, offered={"b"}, chosen={"b"})})
    for ancient, expected in [(False, 50), (True, 100)]:
        for trace in (first, second):
            trace.event_visits[1]["ancient"] = ancient
        summary = telemetry.event_summary([first, second], ancient)[0]
        assert summary["encounters"] == 2
        assert summary["options"][0]["pct"] == expected


def test_headless_event_room_still_classifies_later_act_ancients():
    assert telemetry.is_ancient("EVENT.PAEL", "Event")
    assert telemetry.is_ancient("EVENT.NONUPEIPE", "Event")
    assert not telemetry.is_ancient("EVENT.AMALGAMATOR", "Event")


def test_potion_replacement_is_a_discard_not_an_event_or_fairy_trigger(monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    from observations import EpisodeTrace

    trace = EpisodeTrace()
    context = dict(act=1, floor=8, room_type="Elite")
    fairy = dict(index=2, id="POTION.FAIRY_IN_A_BOTTLE")
    state = dict(decision="event_choice", context=context,
                 player=dict(potions=[fairy], potion_slots=[2]),
                 options=[dict(index=0, option_id="POTION_KEEP"),
                          dict(index=1, option_id="POTION_REPLACE", physical_slot=0)])
    trace.observe_potions(state)
    trace.decision_value(state, 0.6, False)
    trace.action(state, SimpleNamespace(kind="choose_option", args={"option_index": 0}), state)
    assert len(trace.potion_actions) == 1
    after = dict(state, decision="map_select", player=dict(potions=[dict(index=2, id="POTION.NEW")],
                                                           potion_slots=[2]))
    trace.action(state, SimpleNamespace(kind="choose_option", args={"option_index": 1}), after)
    assert not trace.event_visits
    assert [(a["kind"], a["id"]) for a in trace.potion_actions] == [
        ("obtained", fairy["id"]), ("discarded", fairy["id"]), ("obtained", "POTION.NEW")]


def test_calibration_captures_first_macro_decision_at_each_point(monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    from observations import EpisodeTrace

    trace = EpisodeTrace()
    for act, floor, value, combat in [
        (1, 8, 1, False), (1, 9, 2, True), (1, 9, 3, False), (1, 9, 4, False),
        (1, 10, 5, False), (2, 1, 6, True), (2, 1, 7, False), (2, 2, 8, False),
    ]:
        trace.decision_value(dict(decision="map_select", context=dict(act=act, floor=floor)), value, combat)
    assert trace.calibration_values == {"act1_mid": 3, "act2_start": 7}


def test_calibration_uses_terminal_runs_and_average_ranks_for_ties():
    results = [
        (dict(seed=seed, status=status, floor=floor, a1=floor >= 18, a2=floor >= 34),
         SimpleNamespace(calibration_values=values))
        for seed, status, floor, values in [
            ("a", "terminal", 10, {"act1_mid": 1}),
            ("b", "terminal", 20, {"act1_mid": 1, "act2_start": 2}),
            ("c", "terminal", 35, {"act1_mid": 2, "act2_start": 2}),
            ("d", "host_error", 50, {"act1_mid": 3, "act2_start": 3}),
            ("e", "terminal", 7, {}),
        ]
    ]
    summary = telemetry.value_calibration(results)
    act1, act2 = summary["act1_mid"], summary["act2_start"]
    assert act1["runs"] == 3
    assert act1["spearman_rho"] == 0.86603
    assert [row["bucket"] for row in act1["buckets"]] == ["T1", "T2", "T3"]
    assert [row["mean_final_floor"] for row in act1["buckets"]] == [10, 20, 35]
    assert [row["act1_clear_pct"] for row in act1["buckets"]] == [0, 100, 100]
    assert act2["runs"] == 2
    assert act2["spearman_rho"] is None
    assert [row["act2_clear_pct"] for row in act2["buckets"]] == [0, 100]


def test_calibration_balances_quartiles_for_larger_cohorts():
    results = [
        (dict(seed=str(i), status="terminal", floor=60 - i, a2=i < 24, reached_a3_boss=i < 11),
         SimpleNamespace(calibration_values={"act2_start": i}))
        for i in reversed(range(41))
    ]
    summary = telemetry.value_calibration(results)
    assert summary["act1_mid"] == dict(runs=0, spearman_rho=None, win_auc=None,
                                       win_rank_biserial=None, buckets=[])
    act2 = summary["act2_start"]
    assert act2["spearman_rho"] == -1
    assert [row["runs"] for row in act2["buckets"]] == [11, 10, 10, 10]
    assert [row["bucket"] for row in act2["buckets"]] == ["Q1", "Q2", "Q3", "Q4"]
    assert act2["buckets"][0] == dict(bucket="Q1", runs=11, mean_v_macro=5, mean_final_floor=55,
                                     act2_clear_pct=100, act3_boss_pct=100, win_pct=None)

def test_event_deltas_pair_map_entry_and_next_macro_after_each_option(monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    from observations import EpisodeTrace
    event = dict(decision="event_choice", context=dict(act=1, floor=5, room_type="Event"),
                 event_id="EVENT.EXAMPLE", event_name="Example",
                 options=[dict(index=0, title="First"), dict(index=1, title="Second")])
    trace = EpisodeTrace()
    trace.decision_value({"decision": "map_select"}, 1, False)
    trace.decision_value(event, 3, False)
    trace.event_action(event, 0)
    trace.decision_value(event, 2, False)
    trace.event_action(event, 1)
    trace.decision_value({"decision": "combat_play"}, -15, True)
    trace.decision_value({"decision": "card_reward"}, 6, False)
    row, = telemetry.event_summary([trace], False)
    assert (row["encounters"], row["roll_delta_v"], row["roll_delta_n"]) == (1, 2, 1)
    assert [(o["delta_v"], o["delta_n"]) for o in row["options"]] == [(-1, 1), (4, 1)]
    # An event without an immediately preceding map or observed successor contributes no pair.
    second = EpisodeTrace()
    second.decision_value(event, 10, False)
    second.event_action(event, 1)
    row, = telemetry.event_summary([trace, second], False)
    assert (row["roll_delta_n"], row["options"][1]["delta_n"], row["encounters"]) == (1, 1, 2)


def test_modification_targets_count_completed_selections_by_type(monkeypatch):
    monkeypatch.syspath_prepend(str(ppo))
    monkeypatch.syspath_prepend(str(path.parent))
    from observations import EpisodeTrace, summarize_card_modifications

    trace = EpisodeTrace()
    state = dict(decision="card_select", max_select=2,
                 cards=[dict(index=i, id="CARD.STRIKE", upgrades=1) for i in range(3)],
                 card_selection=dict(kind="transform"))
    pick = SimpleNamespace(kind="select_cards", args=dict(indices="1"))
    trace.removal_action(state, pick, None)
    trace.removal_action(dict(state, in_combat=True), pick, None)
    for ident in ("A", "B", "A"):
        selection = dict(kind="enchant", enchantment_id="ENCHANTMENT." + ident, enchantment_name="Type " + ident)
        for i in range(3):
            action = SimpleNamespace(kind="include_card" if i == 2 else "omit_card", args=dict(card_index=i))
            trace.removal_action(dict(state, card_selection=selection, subset_progress=dict(cursor=i, selected=[])),
                                 action, None)
    changes = summarize_card_modifications([trace])
    assert changes["transforms"] == dict(opportunities=1, cards=[
        dict(id="CARD.STRIKE", name="Strike+", upgrades=1, is_curse=False, picked=1, offered=2, rate_pct=50)])
    assert changes["enchants"]["opportunities"] == 3
    a, b = changes["enchants"]["by_enchantment"]
    for entry, ident, n in ((a, "A", 2), (b, "B", 1)):
        assert (entry["id"], entry["name"], entry["opportunities"]) == ("ENCHANTMENT." + ident, "Type " + ident, n)
        row, = entry["cards"]
        assert (row["picked"], row["offered"], row["rate_pct"]) == (n, 2 * n, 50)
    assert changes["removals"]["total"]["opportunities"] == 0
