"""Verify denominators and boundaries in the frozen panel's reporting."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace


path = Path(__file__).resolve().parents[1] / "artifacts/public-ppo-schema10-v114-main/ema-eval/telemetry.py"
spec = importlib.util.spec_from_file_location("ema_telemetry", path)
telemetry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(telemetry)


def test_campfire_bins_use_entry_hp_and_include_all_decisions():
    bins = telemetry.hp_bins([
        dict(hp=24, max_hp=100, chosen="HEAL"),
        dict(hp=25, max_hp=100, chosen="SMITH"),
        dict(hp=39, max_hp=100, chosen="LIFT"),
        dict(hp=100, max_hp=100, chosen="SMITH"),
        dict(chosen="SMITH"),
    ])
    assert [row["decisions"] for row in bins] == [1, 2, 0, 0, 0, 1]
    assert bins[0]["heal"] == {"count": 1, "pct": 100}
    assert bins[1]["other"] == {"count": 1, "pct": 50}
    assert bins[2]["smith"]["pct"] is None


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
        dict(seed="low", status="terminal", floor=10, a1=False, a2=False),
        dict(seed="high", status="terminal", floor=35, a1=True, a2=True),
        dict(seed="error", status="host_error", floor=20),
    ]
    samples = [dict(seed=seed, base_macro_value=score, priority=str(score)) for seed, score in
               [("high", 0.8), ("low", 0.1), ("error", 0.9), ("low", 0.2), ("high", 0.6), ("high", 0.7)]]
    summary = telemetry.value_calibration(receipts, samples)
    assert summary["states"] == 5
    assert [row["avg_final_floor"] for row in summary["quintiles"]] == [10, 10, 35, 35, 35]
    assert summary["quintiles"][-1]["act2_clear_pct"] == 100
