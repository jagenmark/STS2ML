"""Private record checks using synthetic save fields, without an engine or Torch."""

from copy import deepcopy
import json

import pytest

from schema14_private import SLOTS, from_initial_save, restore


KEY = dict(lane=1, trajectory=9)
VOCAB = ("ENCOUNTER.A", "ENCOUNTER.B", "EVENT.C", "EVENT.D")


@pytest.fixture
def save():
    rooms = dict(normal_encounter_ids=["ENCOUNTER.B", "ENCOUNTER.A", "ENCOUNTER.B"],
                 elite_encounter_ids=[], event_ids=["EVENT.D"], ancient_id="EVENT.C",
                 boss_id="ENCOUNTER.B", second_boss_id=None,
                 normal_encounters_visited=0, elite_encounters_visited=0,
                 events_visited=0, boss_encounters_visited=0)
    return dict(schema_version=22, current_act_index=0, visited_map_coords=[],
                map_point_history=[], events_seen=[], acts=[dict(rooms=rooms), {}, {}])


def test_frozen_episode_restore_and_no_unapproved_fields(save):
    record = from_initial_save(save, **KEY, vocab=VOCAB)
    assert record.future_ids == (2, 1, 2, 4, 3, 2)
    assert sorted(set(record.future_slots)) == list(record.future_slots)
    assert record.future_slots[-1] < SLOTS
    assert "acts[0].rooms.second_boss_id" in record.missing
    assert "acts[0].rooms.elite_encounter_ids" not in record.missing
    assert "acts[1].rooms.boss_id" in record.missing and "draw_order" in record.missing
    save.update(rng={"seed": 8}, players=[{"draw_order": [1, 2]}], reward=99)
    save["acts"][0]["rooms"]["future_actions"] = ["EVENT.C"]
    assert from_initial_save(save, **KEY, vocab=VOCAB) == record
    save["acts"][0]["rooms"]["normal_encounter_ids"].clear()
    restored = restore(json.loads(json.dumps(record.checkpoint())), **KEY, vocab=VOCAB)
    assert restored == record
    assert restored.inputs(**KEY) == dict(future_ids=record.future_ids, future_slots=record.future_slots)
    with pytest.raises(ValueError):
        restored.inputs(lane=1, trajectory=10)


def test_missing_is_explicit_and_never_renumbers_slots(save):
    empty = from_initial_save(None, **KEY, vocab=())
    assert empty.future_ids == empty.future_slots == ()
    assert len(empty.missing) == 19
    before = from_initial_save(save, **KEY, vocab=VOCAB)
    del save["acts"][0]["rooms"]["normal_encounter_ids"]
    after = from_initial_save(save, **KEY, vocab=VOCAB)
    assert after.future_slots == before.future_slots[3:]
    assert "acts[0].rooms.normal_encounter_ids" in after.missing


def test_reject_midrun_and_bad_fields(save):
    for changes in (dict(current_act_index=1), dict(visited_map_coords=[1]), dict(events_seen=["A"]),
                    dict(map_point_history=[[{}]]), dict(schema_version=21)):
        with pytest.raises(ValueError):
            from_initial_save(save | changes, **KEY, vocab=VOCAB)
    for changes in (dict(events_visited=1), dict(boss_id="EVENT.C"), dict(event_ids="EVENT.D"),
                    dict(ancient_id="EVENT.UNKNOWN"), dict(event_ids=["EVENT.C"] * 65)):
        edited = deepcopy(save)
        edited["acts"][0]["rooms"].update(changes)
        with pytest.raises(ValueError):
            from_initial_save(edited, **KEY, vocab=VOCAB)


def test_reject_incompatible_checkpoint(save):
    state = from_initial_save(save, **KEY, vocab=VOCAB).checkpoint()
    for changes in (dict(version=0), dict(lane=3), dict(trajectory=99), dict(reward=1),
                    dict(future_ids=state["future_ids"][:-1], future_slots=state["future_slots"][:-1]),
                    dict(future_ids=[]), dict(future_slots=[1] * 6), dict(missing=[]),
                    dict(future_ids=[0] * 6), dict(future_ids=[3] * 6)):
        with pytest.raises(ValueError):
            restore(state | changes, **KEY, vocab=VOCAB)
    with pytest.raises(ValueError):
        restore(state, **KEY, vocab=VOCAB[:-1] + ("EVENT.E",))
