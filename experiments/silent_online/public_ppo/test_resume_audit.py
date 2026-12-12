"""An incomplete overlap boundary must never be treated as an exact restart."""
from copy import deepcopy

import numpy as np
import pytest

from pipeline_state import LANES, EpisodeSteps, sha
from resume_audit import check_lanes, check_metadata, check_pins, moments


def pins(folder):
    state = dict(version=51, marks=[48, 51], weights={})
    for key, v in (("current", 51), ("previous", 50)):
        p = folder/f"v{v:03d}.npz"
        p.write_bytes(bytes([v]))
        state["weights"][key] = dict(version=v, sha256=sha(p))
    return state


def test_distinguish_missing_from_wrong_previous(tmp_path):
    boundary = pins(tmp_path)
    assert all(check_pins(tmp_path, boundary, 51).values())
    old = tmp_path/"v050.npz"
    old.write_bytes(b"other")
    with pytest.raises(ValueError, match="Wrong previous"):
        check_pins(tmp_path, boundary, 51)
    old.unlink()
    assert check_pins(tmp_path, boundary, 51) == {"current": True, "previous": False}
    assert not old.exists()
    boundary["weights"]["previous"]["version"] = 48
    with pytest.raises(ValueError, match="identity"):
        check_pins(tmp_path, boundary, 51)


def test_wrong_boundary_or_current_file_fails(tmp_path):
    boundary = pins(tmp_path)
    for wrong in (dict(version=50), dict(marks=[50]), dict(weights=None)):
        with pytest.raises(ValueError):
            check_pins(tmp_path, {**boundary, **wrong}, 51)
    (tmp_path/"v051.npz").unlink()
    with pytest.raises(ValueError, match="current"):
        check_pins(tmp_path, boundary, 51)


def test_missing_old_metadata_is_unknown_and_new_fields_are_verified():
    replay = dict(encounter_replay={"pool_size": 5}, seed_replay={"fraction": 0.05})
    protocol = dict(host="first", runtime_sha256="a", **replay)
    old = dict(seed_replay_state={"runtime": ["first", "a"]}, **replay)
    result = check_metadata(old, "sha", protocol)
    assert result["same_protocol"] is None and not result["optimizer_pinned"]
    new = dict(old, protocol_snapshot=protocol, optimizer_sha256="sha")
    assert check_metadata(new, "sha", protocol)["same_protocol"]
    assert not check_metadata(new, "sha", dict(protocol, gamma=1.))["same_protocol"]
    with pytest.raises(ValueError, match="optimizer"):
        check_metadata(new, "wrong", protocol)
    for snapshot in (None, dict(protocol, host="other"), dict(protocol, seed_replay={})):
        with pytest.raises(ValueError, match="historical"):
            check_metadata(dict(new, protocol_snapshot=snapshot), "sha", protocol)


def test_actor_positions_match_last_step_and_next_seed():
    rng = np.random.default_rng(42).bit_generator.state
    lanes = [dict(ep=dict(seed=f"TIME1129_TRAIN_{i:07d}", steps=1, rng=rng), fork={}) for i in range(LANES)]
    lanes[0] = None
    actors = [dict(lanes=lanes[i:i+2], ordinal=[1, 1]) for i in range(0, LANES, 2)]
    seen = EpisodeSteps.restore(dict(episode_steps=[(i, 1) for i in range(LANES)]))
    assert check_lanes(dict(actors=actors), seen)["open"] == LANES-1
    for change in ("ordinal", "position", "save", "actor"):
        bad = deepcopy(actors)
        if change == "ordinal":
            bad[0]["ordinal"][0] += 1
        elif change == "position":
            bad[1]["lanes"][0]["ep"]["steps"] += 1
        elif change == "save":
            bad[1]["lanes"][0]["continue_save"] = "invalid"
        else:
            bad.pop()
        with pytest.raises(ValueError):
            check_lanes(dict(actors=bad), seen)


def test_adam_state_with_wrong_shape_or_sign_is_not_ready():
    torch = pytest.importorskip("torch")
    p = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.Adam([p])
    with pytest.raises(ValueError):
        moments(opt)
    p.grad = torch.ones_like(p)
    opt.step()
    assert moments(opt) == dict(parameters=1, steps=[1, 1])
    opt.state[p]["exp_avg_sq"][0] = -1.
    with pytest.raises(ValueError):
        moments(opt)
    opt.state[p]["exp_avg_sq"] = torch.ones(3)
    with pytest.raises(ValueError):
        moments(opt)
