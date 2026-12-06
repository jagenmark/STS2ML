import numpy as np
import pytest

import numeric
import ppo_learner
import schema11_model


@pytest.fixture
def parity_inputs(monkeypatch):
    monkeypatch.setattr(ppo_learner, "SCHEMA", 11)
    recorded = dict(action=np.array([0, 0]), logp=np.full(2, -np.log(2)),
                    value=np.full(2, 0.25), macro_v=np.full(2, -0.5))
    observed = {head: recorded[head].copy() for head in ("logp", "value", "macro_v")}
    return recorded, observed


def check_parity(recorded, observed):
    return ppo_learner.behavior_parity(
        None, recorded, [None, None], recorded["action"],
        observed["logp"], observed["value"], [observed["macro_v"]], behavior_sha="a" * 64,
    )


@pytest.mark.parametrize("head", ["logp", "value", "macro_v"])
@pytest.mark.parametrize("source", [0, 1], ids=["actor", "learner"])
def test_behavior_parity_rejects_nonfinite_head(parity_inputs, head, source):
    parity_inputs[source][head][1] = np.nan
    with pytest.raises(ValueError, match="Non-finite behavior parity max errors"):
        check_parity(*parity_inputs)


@pytest.mark.parametrize("head", ["logp", "value"])
def test_legacy_cpu_recheck_rejects_nan(parity_inputs, monkeypatch, head):
    monkeypatch.setattr(ppo_learner, "SCHEMA", 8)
    monkeypatch.setattr(ppo_learner, "weights", lambda net: {})
    monkeypatch.setenv("SILENT_MATCH_C", "1")
    recorded, observed = parity_inputs
    observed["logp"][1] += 1.5e-4
    logits = np.array([np.nan if head == "logp" else 0.0, 0.0])
    values = np.array([np.nan if head == "value" else 0.25])
    monkeypatch.setattr(numeric, "infer_np", lambda *args, **kwargs: ([logits], values))

    with pytest.raises(ValueError, match="CPU behavior mismatch"):
        check_parity(recorded, observed)


@pytest.fixture
def numpy_reference(monkeypatch):
    monkeypatch.setattr(ppo_learner, "weights", lambda net: {})
    reference = [np.zeros(2, dtype=np.float32)], np.array([0.25]), np.array([-0.5])

    def infer(frozen, rows, *, with_value, all_values):
        return reference

    monkeypatch.setattr(schema11_model, "infer_numpy", infer)
    return reference


def test_behavior_parity_accepts_and_logs_borderline_row(parity_inputs, numpy_reference, caplog):
    recorded, observed = parity_inputs
    observed["logp"][1] += 0.00021660279114765757
    observed["value"][1] += 2.6226043701171875e-06
    observed["macro_v"][1] += 3.069639205932617e-06

    result = check_parity(recorded, observed)

    assert result["behavior_cpu_rechecked"] == 1
    assert result["behavior_logp_max_error"] == pytest.approx(0.00021660279114765757)
    assert [r.getMessage() for r in caplog.records] == [
        f"Schema 11 borderline behavior logp row=1 behavior_sha={'a' * 64} valid_choices=2 "
        "gpu_delta=+0.00021660279 numpy_delta=+0"
    ]


def test_behavior_parity_accepts_numpy_logp_inside_tolerance(parity_inputs, numpy_reference):
    recorded, observed = parity_inputs
    recorded["logp"][1] -= 1.49e-3
    observed["logp"][1] += 5e-4

    assert check_parity(recorded, observed)["behavior_cpu_rechecked"] == 1


@pytest.mark.parametrize("head, error", [("logp", 2.01e-3), ("value", 1.01e-4),
                                         ("macro_v", 1.01e-4)])
def test_behavior_parity_rejects_gpu_errors_before_recheck(parity_inputs, monkeypatch, head, error):
    recorded, observed = parity_inputs
    observed["logp"][1] += 3e-4
    observed[head][1] = recorded[head][1] + error
    monkeypatch.setattr(ppo_learner, "weights", lambda net: pytest.fail("GPU error must stop immediately"))

    with pytest.raises(ValueError):
        check_parity(recorded, observed)


def test_behavior_parity_rejects_corrupted_actor_logp(parity_inputs, numpy_reference):
    recorded, observed = parity_inputs
    recorded["logp"][1] -= 1.51e-3

    with pytest.raises(ValueError, match="Schema 11 CPU behavior mismatch"):
        check_parity(recorded, observed)


@pytest.mark.parametrize("head", ["value", "macro_v"])
@pytest.mark.parametrize("error", [1.01e-4, np.nan, np.inf])
def test_behavior_parity_rejects_bad_numpy_values(parity_inputs, numpy_reference, head, error):
    recorded, observed = parity_inputs
    observed["logp"][1] += 3e-4
    _, value, macro = numpy_reference
    (value if head == "value" else macro)[0] += error

    with pytest.raises(ValueError, match="Schema 11 CPU behavior mismatch"):
        check_parity(recorded, observed)


def test_behavior_parity_rejects_nonfinite_numpy_logp(parity_inputs, numpy_reference):
    recorded, observed = parity_inputs
    observed["logp"][1] += 3e-4
    logits, _, _ = numpy_reference
    logits[0][0] = -np.inf

    with pytest.raises(ValueError, match="Schema 11 CPU behavior mismatch"):
        check_parity(recorded, observed)
