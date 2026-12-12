"""Private lane recovery should stop on any substitution or fallback."""
from copy import deepcopy
from types import SimpleNamespace as Record

import numpy as np
import pytest

from resume_lanes import check_state, prepare, summarize, validate_runtime


def test_runtime_flags_cover_only_verified_origins():
    source, actual = dict(host="first", runtime_sha256="a"), dict(host="now", runtime_sha256="b")
    options = dict(encounter_replay={"pool_size": 5}, seed_replay={"window": 2})
    saved = dict(**options, seed_replay_state={"runtime": ["first", "a"]})
    current = dict(**options, **actual)
    assert not validate_runtime(saved, current, source)
    assert validate_runtime(saved, current, actual)
    with pytest.raises(ValueError, match="Unrelated"):
        validate_runtime(saved, current, dict(host="now", runtime_sha256="a"))
    with pytest.raises(ValueError, match="settings"):
        validate_runtime(saved, dict(current, seed_replay=None), actual)


def test_runtime_migration_invalidates_only_fresh_observations():
    fresh = dict(start_digest="original", active_fight=["boss"], steps=28)
    replay = dict(fresh, replayed=True)
    data = dict(actors=[dict(lanes=[None, dict(ep=fresh.copy()), dict(ep=replay.copy())])])
    before = deepcopy(data)
    assert prepare(data, False) == 0
    assert data == before
    assert prepare(data, True) == 1
    assert data["actors"][0]["lanes"] == [None, dict(ep={"steps": 28}), dict(ep=replay)]


def fixture(save=False):
    rng = np.random.default_rng(42)
    ep = Record(seed="game", steps=37, rng=rng, replayed=save)
    saved = dict(ep=dict(seed=ep.seed, steps=ep.steps, rng=rng.bit_generator.state, replayed=save))
    if save:
        saved.update(continue_save="payload", expected_digest="state")
    else:
        saved.update(fork=dict(expected_digest="state"))
    row = (b"board", [b"a", b"b"], b"12")
    game = Record(_game=Record(_observation_digest=lambda: "state"),
                  features=lambda include_teacher: (None, row))
    actor = Record(ordinal=[2, 3], generations=[1, 1], recovery_receipts=[], save_replay_failures=[{}, {}],
                   episodes=[ep, None], games=[game, None],
                   aux_backfill=[Record(seed="game", snapshot=list), Record(seed=None, snapshot=list)])
    return actor, dict(lanes=[saved, None], ordinal=actor.ordinal.copy())


@pytest.mark.parametrize("save", [False, True])
def test_receive_both_encodings_and_require_all_lanes(save):
    actor, saved = fixture(save)
    rows = check_state([1, 1], actor, saved)
    stats = summarize(rows, 2)
    assert stats["live"] == 1 and stats["choices"] == 2
    assert stats["replay"] == stats["save"] == int(save)
    assert stats["fingerprint"] != summarize(rows[::-1], 2)["fingerprint"]
    actor.games[0].features = lambda include_teacher: (None, (b"board", [b"b", b"a"], b"12"))
    changed = summarize(check_state([1, 1], actor, saved), 2)
    assert stats["fingerprint"] != changed["fingerprint"]
    with pytest.raises(ValueError, match="Missing"):
        summarize(rows[:1], 2)


@pytest.mark.parametrize("change", ["host", "ordinal", "receipt", "error", "lost", "extra", "seed",
                                    "steps", "rng", "digest", "empty", "wrong_width", "backfill", "replay"])
def test_any_intervention_rejects_recovery(change):
    actor, saved = fixture()
    if change == "host":
        actor.generations[0] += 1
    elif change == "ordinal":
        actor.ordinal[0] += 1
    elif change == "receipt":
        actor.recovery_receipts.append({"status": "host_error"})
    elif change == "error":
        actor.save_replay_failures[1]["restore"] = 1
    elif change == "lost":
        actor.episodes[0] = None
    elif change == "extra":
        actor.episodes[1] = actor.episodes[0]
    elif change == "seed":
        actor.episodes[0].seed = "replacement"
    elif change == "steps":
        actor.episodes[0].steps += 1
    elif change == "rng":
        actor.episodes[0].rng.random()
    elif change == "backfill":
        saved["lanes"][0]["aux_backfill"] = [None]
    elif change == "replay":
        actor.episodes[0].replayed = True
    elif change == "digest":
        actor.games[0]._game._observation_digest = lambda: "different"
    elif change == "empty":
        actor.games[0].features = lambda include_teacher: (None, (b"", [], b""))
    elif change == "wrong_width":
        actor.games[0].features = lambda include_teacher: (None, (b"", [b"a"], b""))
    with pytest.raises(ValueError):
        check_state([1, 1], actor, saved)
