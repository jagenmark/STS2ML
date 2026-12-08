from types import SimpleNamespace

import numpy as np
import pytest
import torch

import numeric
import ppo_learner
import schema10_features
import schema11_model


@pytest.fixture
def empty_deck_encoding(monkeypatch):
    # These decision-phase tests do not need the archived deck-role kernels.
    monkeypatch.setattr(schema10_features, "deck_group", lambda _: [schema10_features.record("deck", {})])
    monkeypatch.setattr(schema10_features, "deck_summary", lambda _: {})


@pytest.mark.parametrize("schema", [10, 11])
def test_entropy_uses_packed_decision_phase(monkeypatch, schema, empty_deck_encoding):
    from schema10_credit import entropy_weights

    monkeypatch.setattr(ppo_learner, "SCHEMA", schema)
    phases = ("combat_play", "map_select", "card_reward", "shop", "card_select", "rest_site", "event_choice")
    rows = [numeric.encode_fields(dict(decision=phase, player={}, map_rows=[]), [], schema=schema)
            for phase in phases]
    batch = ppo_learner.GenerationBatch10(rows, "cpu")
    combat = np.array([row[0][0] for row in rows], dtype=bool)
    np.testing.assert_array_equal(batch.map_select_mask(), [False, True, False, False, False, False, False])
    np.testing.assert_allclose(entropy_weights(combat, batch.map_select_mask()),
                               [0.01, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02])


def test_act3_boss_credit_signal_keeps_encoded_schema11_unchanged(empty_deck_encoding):
    state = dict(decision="card_reward", player={})
    state_with_signal = dict(state, act3_boss1_cleared=True)
    actions = [SimpleNamespace(kind="skip_card_reward", args={})]
    actual = numeric.encode_fields(state_with_signal, actions, schema=11)
    expected = numeric.encode_fields(state, actions, schema=11)
    assert actual[:2] == expected[:2]
    np.testing.assert_array_equal(actual[2], expected[2])
    assert state_with_signal["act3_boss1_cleared"]


def test_preclip_loss_grad_norm_does_not_accumulate_gradients():
    shared = torch.nn.Parameter(torch.tensor([2., 3.]))
    critic = torch.nn.Parameter(torch.tensor([7.]))
    parameters = (shared, critic)
    terms = (shared @ torch.tensor([3., 4.]), 0.5 * critic.square().sum(), 0.5 * shared[0].square())
    value, continuation = [ppo_learner.loss_gradients(term, parameters) for term in terms[1:]]
    assert all(parameter.grad is None for parameter in parameters)
    sum(terms).backward()
    norms = ppo_learner.term_grad_norms(parameters, value, continuation)
    torch.testing.assert_close(norms, torch.tensor([5., 7., 2.]))
    torch.testing.assert_close(shared.grad, torch.tensor([5., 4.]))
    torch.testing.assert_close(critic.grad, torch.tensor([7.]))


def test_macro_clip_fraction_uses_only_multichoice_actions():
    delta = np.log([1.3, 1, 0.7, 1.3, 1])
    combat = np.array([False, False, True, False, False])
    multi = np.array([True, True, True, False, False])
    diagnostics = ppo_learner.domain_diagnostics(delta, combat, multi)
    assert diagnostics["macro_clip_fraction"] == 0.5
    assert diagnostics["combat_clip_fraction"] == 1
    assert ppo_learner.domain_diagnostics(delta, combat, ~multi & combat)["macro_clip_fraction"] is None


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
@pytest.mark.parametrize("error", [np.nan, np.inf])
def test_behavior_parity_rejects_nonfinite_head(parity_inputs, head, source, error):
    parity_inputs[source][head][1] = error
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
    observed["logp"][1] += 2.786e-4
    observed["value"][1] += 1.0186e-4
    observed["macro_v"][1] += 1.0186e-4
    _, value, macro = numpy_reference
    value[0] += 4.99e-4
    macro[0] += 4.99e-4

    result = check_parity(recorded, observed)

    assert result["behavior_cpu_rechecked"] == 1
    assert result["behavior_logp_max_error"] == pytest.approx(2.786e-4)
    warning, = caplog.records
    assert warning.levelname == "WARNING"
    assert warning.getMessage().startswith(
        f"Schema 11 borderline behavior row=1 behavior_sha={'a' * 64} valid_choices=2 "
        "logp gpu_delta=+0.0002786 numpy_delta=+0 "
    )


@pytest.mark.parametrize("gpu_delta, numpy_delta", [(-0.00031055821, -1.8075793e-3), (0.008, -0.009)])
def test_behavior_parity_accepts_tail_logp_roundoff(parity_inputs, numpy_reference, gpu_delta, numpy_delta):
    recorded, observed = parity_inputs
    logits, value, macro = numpy_reference
    scores = np.array([-10., 0., 0., 0., 0.], dtype=np.float32)
    logits[0] = scores
    logp = scores[0] - np.logaddexp.reduce(scores.astype(np.float64))
    recorded["logp"][1] = logp - numpy_delta
    observed["logp"][1] = recorded["logp"][1] + gpu_delta
    value[0] += 2.4e-7
    macro[0] += 1.43e-6

    assert check_parity(recorded, observed)["behavior_cpu_rechecked"] == 1


@pytest.mark.parametrize("head, magnitude", [("value", 15.), ("macro_v", -15.)])
def test_behavior_parity_accepts_scaled_critic_roundoff(parity_inputs, numpy_reference, head, magnitude):
    recorded, observed = parity_inputs
    recorded[head][1] = magnitude
    observed[head][1] = magnitude + 1.6e-3
    _, value, macro = numpy_reference
    (value if head == "value" else macro)[0] = magnitude - 1.8e-3

    assert check_parity(recorded, observed)["behavior_cpu_rechecked"] == 1


@pytest.mark.parametrize("head, error", [("logp", 0.02), ("value", 0.01), ("macro_v", 0.01)])
def test_behavior_parity_rejects_gpu_errors_before_recheck(parity_inputs, monkeypatch, head, error):
    recorded, observed = parity_inputs
    recorded[head][0] = observed[head][0] = -100.
    observed[head][1] = recorded[head][1] + error
    monkeypatch.setattr(ppo_learner, "weights", lambda net: pytest.fail("GPU error must stop immediately"))

    with pytest.raises(ValueError):
        check_parity(recorded, observed)


def test_behavior_parity_rejects_corrupted_actor_logp(parity_inputs, numpy_reference):
    recorded, observed = parity_inputs
    recorded["logp"][1] -= 0.02
    observed["logp"][1] = recorded["logp"][1] + 3e-4

    with pytest.raises(ValueError, match="Schema 11 CPU behavior mismatch"):
        check_parity(recorded, observed)


@pytest.mark.parametrize("head", ["value", "macro_v"])
@pytest.mark.parametrize("error", [0.01, np.nan, np.inf])
def test_behavior_parity_rejects_bad_numpy_values(parity_inputs, numpy_reference, head, error):
    recorded, observed = parity_inputs
    observed[head][1] += 3e-4
    _, value, macro = numpy_reference
    (value if head == "value" else macro)[0] += error

    with pytest.raises(ValueError, match="Schema 11 CPU behavior mismatch"):
        check_parity(recorded, observed)


@pytest.mark.parametrize("error", [np.nan, -np.inf])
def test_behavior_parity_rejects_nonfinite_numpy_logp(parity_inputs, numpy_reference, error):
    recorded, observed = parity_inputs
    observed["logp"][1] += 3e-4
    logits, _, _ = numpy_reference
    logits[0][0] = error

    with pytest.raises(ValueError, match="Schema 11 CPU behavior mismatch"):
        check_parity(recorded, observed)
