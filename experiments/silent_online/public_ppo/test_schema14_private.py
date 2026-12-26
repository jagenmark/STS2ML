"""Synthetic boundary checks and optional read-only fast18b archive audit."""

import base64
from copy import deepcopy
import json
from pathlib import Path
import re
import zlib

import pytest

from schema14_private import SLOTS, _vocabulary, build_private_vocab, from_initial_save, restore


KEY = dict(lane=1, trajectory=9)
VOCAB = ("ENCOUNTER.A", "ENCOUNTER.B", "EVENT.C", "EVENT.D")
ARTIFACTS = Path(__file__).resolve().parents[3] / "artifacts"


@pytest.fixture
def save():
    rooms = dict(normal_encounter_ids=["ENCOUNTER.B", "ENCOUNTER.A", "ENCOUNTER.B"],
                 elite_encounter_ids=[], event_ids=["EVENT.D"], ancient_id="EVENT.C",
                 boss_id="ENCOUNTER.B", second_boss_id=None,
                 normal_encounters_visited=0, elite_encounters_visited=0,
                 events_visited=0, boss_encounters_visited=0)
    return dict(schema_version=22, current_act_index=0, visited_map_coords=[],
                map_point_history=[], events_seen=[], acts=[dict(rooms=rooms), {}, {}])


def test_vocabulary_cache_is_read_only_and_keyed_by_identity():
    first = _vocabulary(VOCAB)
    assert _vocabulary(VOCAB) is first
    with pytest.raises(TypeError):
        first[0]["EVENT.C"] = 99
    other = tuple(list(VOCAB))
    second = _vocabulary(other)
    assert second == first and second is not first
    assert _vocabulary(other) is second
    assert _vocabulary(VOCAB) is not first


def test_vocabulary_bypasses_mutable_inputs_and_subclasses(save):
    class Names(tuple):
        pass

    class Name(str):
        pass

    expected = from_initial_save(save, **KEY, vocab=VOCAB)
    state = expected.checkpoint()
    for vocab in (list(VOCAB), Names(VOCAB), tuple(map(Name, VOCAB))):
        first = _vocabulary(vocab)
        assert _vocabulary(vocab) is not first
        assert from_initial_save(save, **KEY, vocab=vocab) == expected
        assert restore(state, **KEY, vocab=vocab) == expected

    names = list(VOCAB)
    assert restore(state, **KEY, vocab=names) == expected
    names[-1] = "EVENT.E"
    with pytest.raises(ValueError, match="Incompatible private checkpoint"):
        restore(state, **KEY, vocab=names)
    with pytest.raises(ValueError, match="Unknown private content"):
        from_initial_save(save, **KEY, vocab=names)
    for bad in ("EVENT.C", "EVENT.A", "EVENT.lower", 1):
        names[-1] = bad
        for vocab in (names, tuple(names)):
            with pytest.raises(ValueError, match="sorted unique"):
                from_initial_save(None, **KEY, vocab=vocab)
            with pytest.raises(ValueError, match="sorted unique"):
                restore(state, **KEY, vocab=vocab)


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
                    dict(vocab_hash="0" * 64),
                    dict(future_ids=state["future_ids"][:-1], future_slots=state["future_slots"][:-1]),
                    dict(future_ids=[]), dict(future_slots=[1] * 6), dict(missing=[]),
                    dict(future_ids=[0] * 6), dict(future_ids=[3] * 6)):
        with pytest.raises(ValueError):
            restore(state | changes, **KEY, vocab=VOCAB)
    with pytest.raises(ValueError):
        restore(state, **KEY, vocab=VOCAB[:-1] + ("EVENT.E",))


@pytest.fixture
def neow(save):
    """Model the automatic Ancient entry before any externally selected option."""
    room = dict(model_id="EVENT.NEOW", room_type="event", turns_taken=0)
    point = dict(map_point_type="ancient", rooms=[room], player_stats=[dict(player_id=1)])
    save.update(extra_fields=dict(started_with_neow=True), pre_finished_room=None,
                map_point_history=[[point]], num_reloads=0)
    save["acts"][0]["rooms"].update(ancient_id="EVENT.NEOW", events_visited=1)
    return save


def test_automatic_entry_preserves_pre_generated_ids(neow):
    vocab = VOCAB + ("EVENT.NEOW",)
    initial = from_initial_save(neow, **KEY, vocab=vocab)
    assert initial.future_ids == (2, 1, 2, 4, 5, 2)
    pre_entry = deepcopy(neow)
    pre_entry["map_point_history"] = [[]]
    pre_entry["acts"][0]["rooms"]["events_visited"] = 0
    assert from_initial_save(pre_entry, **KEY, vocab=vocab) == initial
    # No history, options, RNG, player or reward fields are carried into the learner.
    neow.update(players=[{"draw_pile": ["secret"]}], rng={"seed": "secret"}, reward="secret")
    neow["acts"][0]["rooms"]["rewards"] = ["secret"]
    record = from_initial_save(neow, **KEY, vocab=vocab)
    assert record == initial
    wire = json.dumps(record.checkpoint())
    assert "secret" not in wire and "EVENT.NEOW" not in wire
    assert restore(json.loads(wire), **KEY, vocab=vocab) == initial
    assert set(record.inputs(**KEY)) == {"future_ids", "future_slots"}


def test_no_forgiving_rollback_of_a_later_room(neow):
    vocab = VOCAB + ("EVENT.NEOW",)
    point = neow["map_point_history"][0][0]
    bad_points = [dict(player_stats=[{"ancient_choice": [{"was_chosen": True}]}]),
                  dict(player_stats=[{"event_choices": ["secret"]}]),
                  dict(map_point_type="event"), dict(rooms=[]), dict(player_stats=[])]
    for fields in bad_points:
        with pytest.raises(ValueError):
            from_initial_save(neow | dict(map_point_history=[[point | fields]]), **KEY, vocab=vocab)
    for fields in (dict(map_point_history=[[point, point]]), dict(map_point_history=[None]),
                   dict(pre_finished_room={"room_type": "map"}), dict(extra_fields={}),
                   dict(num_reloads=1), dict(current_act_index=False)):
        with pytest.raises(ValueError):
            from_initial_save(neow | fields, **KEY, vocab=vocab)
    for fields in (dict(events_visited=2), dict(events_visited=True), dict(ancient_id="EVENT.C")):
        edited = deepcopy(neow)
        edited["acts"][0]["rooms"].update(fields)
        with pytest.raises(ValueError):
            from_initial_save(edited, **KEY, vocab=vocab)


def test_private_capture_is_outside_lane_and_public_encoding(neow):
    from schema14_actions import encode_actions
    from schema14_env import Lane
    from schema14_public import encode_public

    class Host:
        def reset(self, seed):
            return dict(decision="event_choice", event_id="EVENT.NEOW", player=dict(hp=68),
                        options=[dict(option_id="A"), dict(option_id="B")])

        def request(self, payload):
            assert payload == dict(cmd="write_continue_save", inline_save=True)
            return dict(success=True, save_json=json.dumps(neow))

    lane = Lane(Host())
    vocab = VOCAB + ("EVENT.NEOW",)

    def capture(boss):
        neow["acts"][0]["rooms"]["boss_id"] = boss
        frame = lane.reset("fixture")
        snapshot = lane.snapshot()
        record = from_initial_save(lane.initial_save(), **KEY, vocab=vocab)
        assert lane.snapshot() == snapshot
        public = encode_public(frame.state)
        actions = encode_actions(frame.state, frame.actions, public)
        lane.restore(snapshot)
        with pytest.raises(ValueError):
            lane.initial_save()
        return record, (public, actions, snapshot)

    first, a = capture("ENCOUNTER.A")
    second, b = capture("ENCOUNTER.B")
    assert first.future_ids != second.future_ids
    assert first.future_slots == second.future_slots
    assert a == b


def test_unpinned_runtime_rejected(tmp_path):
    (tmp_path / "runtime.json").write_text('{"patch":"v0.114.0","files":{}}', encoding="utf-8")
    with pytest.raises(ValueError, match="pinned fast18b"):
        build_private_vocab(tmp_path)


def test_fast18b_vocabulary_and_archived_room_content():
    """Use real room lists in a synthetic boundary, never relabel a later save as initial."""
    root = ARTIFACTS / "public-ppo-schema13-v114-fast18b"
    archive = ARTIFACTS / "public-ppo-schema13-v114-main/train/boundary-24596.json"
    if not (root / "runtime.json").is_file() or not archive.is_file():
        pytest.skip("Optional fast18b and v24596 archive are unavailable")
    vocab = build_private_vocab(root)
    assert len(vocab) == 167 and vocab == tuple(sorted(set(vocab)))
    assert {"EVENT.NEOW", "ENCOUNTER.TEST_SUBJECT_BOSS"} <= set(vocab)
    with archive.open("rb") as stream:
        records = re.findall(rb'"continue_save"\s*:\s*"([A-Za-z0-9+/=]+)"', stream.read(1 << 20))
    assert len(records) == 2
    for encoded in records:
        save = json.loads(zlib.decompress(base64.b64decode(encoded, validate=True)))
        with pytest.raises(ValueError):
            from_initial_save(save, **KEY, vocab=vocab)
        acts = []
        expected = []
        for act in save["acts"]:
            rooms = act["rooms"]
            items = (rooms["normal_encounter_ids"] + rooms["elite_encounter_ids"]
                     + rooms["event_ids"] + [rooms["ancient_id"], rooms["boss_id"],
                                             rooms["second_boss_id"]])
            expected.extend(item for item in items if item is not None)
            acts.append(dict(rooms={key: 0 if key.endswith("_visited") else value
                                    for key, value in rooms.items()}))
        fixture = dict(acts=acts, schema_version=22, current_act_index=0, events_seen=[],
                       map_point_history=[], visited_map_coords=[])
        record = from_initial_save(fixture, **KEY, vocab=vocab)
        assert [vocab[i - 1] for i in record.future_ids] == expected
        assert record.missing == ("acts[0].rooms.second_boss_id", "acts[1].rooms.second_boss_id",
                                  "draw_order")
        assert restore(record.checkpoint(), **KEY, vocab=vocab) == record


def test_omitted_empty_visit_lists_only_at_verified_neow(neow):
    vocab = VOCAB + ("EVENT.NEOW",)
    expected = from_initial_save(neow, **KEY, vocab=vocab)
    del neow["visited_map_coords"], neow["events_seen"]
    assert from_initial_save(neow, **KEY, vocab=vocab) == expected
    for changes in (dict(visited_map_coords=None), dict(events_seen=["EVENT.NEOW"]),
                    dict(map_point_history=[])):
        with pytest.raises(ValueError):
            from_initial_save(neow | changes, **KEY, vocab=vocab)
