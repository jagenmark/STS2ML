"""Regression tests for the engine-free REG-07 screen."""
import copy
import json
from pathlib import Path

import pytest

from reg07_local import ARMS, exclusive
from reg07_local_report import decide, verify


def arms():
    rows = {}
    for arm, (factor, _) in ARMS.items():
        domain = dict(gap=.1, tv=.10 if factor == 1 else .05, retraced=.8 if factor == 1 else .65,
                      kl=.01, value_return=-.02, value_rms=.05, continuation_rms=.04)
        rows[arm] = dict(steps=48 // factor, combat=domain, macro=dict(domain))
    return rows


def test_lock_released_after_exception(tmp_path):
    lock = tmp_path / "offline.lock"
    with pytest.raises(RuntimeError):
        with exclusive(lock):
            assert lock.read_text().startswith("REG-07 local ")
            raise RuntimeError
    assert not lock.exists()


def test_rank_only_primary_arms():
    data = arms()
    data["ga4-3-beta"]["combat"]["retraced"] = .01
    data["ga4-2"]["combat"]["tv"] = .06
    assert decide(data)["private_candidate"] == "ga4-2"
    data["ga4-3"]["combat"]["retraced"] = .64
    assert decide(data)["private_candidate"] == "ga4-3"
    for row in data.values():
        row["combat"]["gap"] = .009
    assert decide(data)["private_candidate"] is None


@pytest.mark.parametrize("domain,key,value,gate", [
    ("combat", "tv", .049, "movement"),
    ("combat", "retraced", .701, "reversal"),
    ("combat", "kl", .011, "kl"),
    ("combat", "value_return", -.031, "value"),
    ("combat", "value_rms", .073, "stability"),
    ("macro", "value_rms", .073, "stability"),
    ("combat", "continuation_rms", .061, "stability"),
])
def test_one_failed_gate_rejects_all_primary_arms(domain, key, value, gate):
    data = arms()
    for arm in ("ga2", "ga4-2", "ga4-3", "ga4-4"):
        data[arm][domain][key] = value
    result = decide(data)
    assert not result["gates"]["ga2"][gate]
    assert result["private_candidate"] is None


def test_reject_incomplete_or_nonfinite():
    data = arms()
    data["ga2"]["steps"] = 23
    with pytest.raises(ValueError):
        decide(data)
    data = arms()
    data["ga4-2"]["combat"]["value_rms"] = float("nan")
    with pytest.raises(ValueError):
        decide(data)
    with pytest.raises(ValueError):
        decide({})


def test_recorded_decision():
    path = Path(__file__).resolve().parents[1] / "docs/evidence/reg07-local-18583.json"
    data = json.loads(path.read_bytes())
    original = copy.deepcopy(data)
    assert verify(data) == data["decision"]
    assert original == data
    assert data["decision"]["private_candidate"] is None
    for keys in (("info", "order"), ("results", "control", "end", "adam"),
                 ("results", "ga2", "decay"), ("results", "ga4-3", "betas"),
                 ("results", "control", "combat", "actor_tv"), ("decision", "private_candidate")):
        bad = copy.deepcopy(data)
        node = bad
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = 0
        with pytest.raises(ValueError):
            verify(bad)


def test_full_control_receipt():
    from reg07_local_report import verify_control
    fields = dict.fromkeys(("old", "action", "advantage", "combat", "aux_target", "aux_mask",
                            "local_target", "local_continuation"), "a")
    stage = dict(anchors=1568, successors=0, hashes=fields)
    measured = dict(stage, hashes=dict(fields, local_target="b", local_continuation="c"))
    info = dict(initial=dict(steps=1), start=dict(steps=49), reference=dict(adam="same"),
                max_error=0, warm=stage, measured=measured)
    rows = dict(control=dict(end=dict(adam="same")))
    verify_control(info, rows)
    with pytest.raises(ValueError):
        verify_control(dict(info, max_error=.001), rows)
    with pytest.raises(ValueError):
        verify_control(dict(info, reference=dict(adam="other")), rows)
    measured["hashes"]["advantage"] = "changed"
    with pytest.raises(ValueError):
        verify_control(info, rows)
