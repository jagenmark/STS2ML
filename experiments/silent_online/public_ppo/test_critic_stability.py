"""CPU-only tests for the publication/clock and fixed-input critic diagnostics."""

from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

import critic_stability as audit


def series():
    cfg = dict(first=4, count=5, domains=[False, True, True], lengths=[2, 1, 2])
    records = []
    for v in range(4, 9):
        x = float(v % 2)
        records.append(dict(version=v, sha=str(v), behavior=str(v-2),
                            raw=dict(values=[[x, x], [x, 1.], [x, 2.]],
                                     policies=[[.2 + .6*x, .8 - .6*x], [1.], [.6, .4]])))
    return cfg, records


def test_file_capture_and_incomplete_final_line(tmp_path):
    p = tmp_path / "weights.npz"
    p.write_bytes(b"fixture")
    assert hashlib.sha256(audit.published_bytes(p)).hexdigest() == audit.digest(p)
    with pytest.raises(FileNotFoundError):
        audit.published_bytes(tmp_path / "pruned")
    log = tmp_path / "metrics.jsonl"
    log.write_bytes(b'{"version":1}\r\n{"vers')
    assert audit.newest(log) == dict(version=1)
    log.write_bytes(b'{"vers')
    with pytest.raises(ValueError):
        audit.newest(log)


def test_one_batch_lag_follows_second_prior_publication():
    cfg, records = series()
    audit.check_sequence(records, cfg)
    for k in ("version", "behavior"):
        bad = deepcopy(records)
        bad[-1][k] = bad[-2][k]
        with pytest.raises(ValueError, match="behavior"):
            audit.check_sequence(bad, cfg)
    with pytest.raises(ValueError, match="Incomplete"):
        audit.check_sequence(records[:-1], cfg)


def test_alternation_centering_and_forced_actions():
    cfg, records = series()
    data = audit.describe(records, cfg, "raw")
    assert data["combat"]["states"] == 2
    assert data["combat"]["decisions"] == 1
    assert data["combat"]["policy"]["1"]["mean_tv"] == 0.
    assert data["macro"]["policy"]["1"]["mean_tv"] == pytest.approx(.6)
    assert data["macro"]["policy"]["1"]["top_changed"] == 1.
    assert data["macro"]["policy"]["2"]["top_changed"] == 0.
    for domain in ("macro", "combat"):
        v = data[domain]["value"]
        assert v["rms_one"] == 1.
        assert v["rms_one_centered"] == v["rms_two"] == 0.
        assert v["mean_step_reversals"] == 3
        assert v["parity_fraction"] == pytest.approx(1.)
        assert v["odd_mean"] == 1. and v["even_mean"] == 0.
    assert data["continuation"]["parity_fraction"] == data["continuation"]["rms_one"] == 0.


def test_distinguishes_linear_drift_and_state_order():
    v = np.arange(6)
    result = audit.oscillation(np.column_stack((v, -v)), v)
    assert result["rms_one"] == result["rms_one_centered"] == 1.
    assert result["rms_two"] == 2.
    assert result["parity_fraction"] < .1


def test_clipping_is_weighted_by_behavior_before_and_after_the_same_update():
    p = np.array([[[.9, .1, 0.]], [[.84, .16, 0.]], [[.9, .1, 0.]]])
    out = audit.ratio_diagnostics(p)
    assert out["before"]["expected_clip_fraction"] == pytest.approx(.1)
    assert out["before"]["kl"] == pytest.approx(.9*np.log(.9/.84)+.1*np.log(.1/.16))
    assert out["after"] == dict(kl=0., expected_clip_fraction=0.)
    p[1, 0] = [1., 0., 0.]
    assert audit.ratio_diagnostics(p)["before"]["kl"] is None


@pytest.mark.parametrize("key,substitute", [
    ("policies", [[1.], [1.], [.5, .5]]),
    ("policies", [[.5, .5], [1.], [1., .01]]),
    ("policies", [[-.1, 1.1], [1.], [.5, .5]]),
    ("values", [[0., np.nan], [1., 0.], [0., 0.]]),
    ("values", [[1., 0.], [1., 0.], [0., 0.]]),
])
def test_bad_publication_is_rejected(key, substitute):
    cfg, records = series()
    records[0]["raw"][key] = substitute
    with pytest.raises(ValueError):
        audit.describe(records, cfg, "raw")


def test_report_rechecks_the_training_log(tmp_path, monkeypatch):
    cfg, records = series()
    cfg.update(metrics="metrics-x.jsonl", max_archive_error=0, actor="fixture")
    monkeypatch.setattr(audit, "MAIN", tmp_path)
    audit.write(tmp_path / "manifest.json", cfg)
    metrics = []
    for ck in records:
        v = ck["version"]
        audit.write(tmp_path / f"v{v}.json", dict(ck, ema=ck["raw"]))
        metrics.append(dict(version=v-1, sha=str(v), behavior_version=v-2,
                            behavior_sha=ck["behavior"], unique=24576, optimizer_steps=48, gamma=1))
    log = tmp_path / cfg["metrics"]
    log.write_text("".join(json.dumps(m) + "\n" for m in metrics))
    out = audit.report(tmp_path)
    assert out["ema"] == out["raw"]
    metrics[1]["behavior_sha"] = "changed"
    log.write_text("".join(json.dumps(m) + "\n" for m in metrics))
    with pytest.raises(ValueError, match="main run"):
        audit.report(tmp_path)
