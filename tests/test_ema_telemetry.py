"""Verify denominators and boundaries in the frozen panel's reporting."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace


path = Path(__file__).resolve().parents[1] / "artifacts/public-ppo-schema10-v114-main/ema-eval/telemetry.py"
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


def test_campfire_bins_use_entry_hp_and_include_all_decisions():
    bins = telemetry.hp_bins([
        dict(hp=24, max_hp=100, chosen="HEAL"),
        dict(hp=25, max_hp=100, chosen="SMITH"),
        dict(hp=39, max_hp=100, chosen="LIFT"),
        dict(hp=94, max_hp=100, chosen="DIG"),
        dict(hp=95, max_hp=100, chosen="HEAL"),
        dict(hp=100, max_hp=100, chosen="SMITH"),
        dict(chosen="SMITH"),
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


def test_calibration_sorts_states_and_joins_each_terminal_outcome():
    receipts = [
        dict(seed="low", status="terminal", floor=10, floors=[10, 0, 0], a1=False, a2=False),
        dict(seed="high", status="terminal", floor=35, floors=[17, 16, 2], a1=True, a2=True),
        dict(seed="error", status="host_error", floor=20),
    ]
    samples = [dict(seed=seed, base_macro_value=score, priority=str(score), act=2 if seed == "high" else 1,
                    state={"context": {"floor": 5}}) for seed, score in
               [("high", 0.8), ("low", 0.1), ("error", 0.9), ("low", 0.2), ("high", 0.6), ("high", 0.7)]]
    summary = telemetry.value_calibration(receipts, samples)
    assert summary["states"] == 5
    assert [row["avg_final_floor"] for row in summary["quintiles"]] == [10, 10, 35, 35, 35]
    assert [row["avg_remaining_floors"] for row in summary["quintiles"]] == [5, 5, 13, 13, 13]
    assert summary["quintiles"][-1]["act2_clear_pct"] == 100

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
