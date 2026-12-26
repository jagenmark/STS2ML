"""Bitwise parity with the shared scalar clocks on synthetic CPU inputs."""

import inspect
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from schema14_credit import split_advantages as reference

from .. import manifest, packed_learner


def reference_spy(**kwargs):
    return patch.object(
        packed_learner, "_reference_advantages", __kwdefaults__=reference.__kwdefaults__, **kwargs
    )


def test_credit_source_is_fingerprinted(tmp_path):
    source = Path(inspect.getfile(packed_learner.split_advantages)).relative_to(manifest.HERE)
    assert str(source) in manifest.EXECUTION_FILES
    for name in manifest.EXECUTION_FILES:
        shutil.copyfile(manifest.HERE / name, tmp_path / name)
    expected = manifest.execution_fingerprint()
    assert manifest.execution_fingerprint(tmp_path) == expected
    with (tmp_path / source).open("ab") as f:
        f.write(b"\n")
    assert manifest.execution_fingerprint(tmp_path) != expected


def fixture(kind="mixed", n=8192):
    rng = np.random.default_rng(116)
    x = rng.standard_normal((n, 5), dtype=np.float32).T
    terminal = rng.random(n) < 0.02
    cuts = terminal.copy()
    cuts[::113] = True
    cuts[-1] = True
    combat = np.arange(n) % 50 < 42
    if kind in ("combat", "macro"):
        combat[:] = kind == "combat"
    elif kind == "irregular":
        combat = np.cumsum(rng.random(n) < 0.05) % 2 == 0
    elif kind == "singletons":
        cuts[:] = True
    elif kind == "zeros":
        x[:] = np.copysign(np.float32(0), x)
    following = np.roll(combat, -1)
    following[cuts] = rng.random(cuts.sum()) < 0.5
    return [*x[:3], terminal, cuts, combat, following, *x[3:]]


@pytest.mark.parametrize("kind", ["mixed", "irregular", "macro", "combat", "zeros", "singletons"])
def test_parallel_clocks(kind):
    args = fixture(kind)
    with reference_spy(side_effect=AssertionError):
        actual = packed_learner.split_advantages(*args)
    for result, expected in zip(actual, reference(*args), strict=True):
        assert result.dtype == expected.dtype
        assert result.tobytes() == expected.tobytes()


@pytest.mark.parametrize("case", [
    "small", "long_macro", "long_combat", "successor", "open", "terminal",
    "double", "mask", "nan", "override",
])
def test_reference_fallback(case):
    args = fixture(n=32 if case == "small" else 8192)
    _, _, _, terminal, cuts, combat, following, _, _ = args
    params = {}
    if case.startswith("long"):
        terminal[:] = cuts[:] = False
        cuts[-1] = True
        combat[:] = following[:] = case == "long_combat"
    elif case == "successor":
        following[np.flatnonzero(~cuts)[0]] ^= True
    elif case == "open":
        terminal[-1] = cuts[-1] = False
    elif case == "terminal":
        terminal[np.flatnonzero(~cuts)[0]] = True
    elif case == "double":
        args[0] = args[0].astype(np.float64)
    elif case == "mask":
        args[5] = combat.astype(np.uint8)
    elif case == "nan":
        args[0][0] = np.nan
    elif case == "override":
        params = dict(gamma=0.99, macro_lambda=0.4)
    with reference_spy(wraps=reference) as fallback:
        actual = packed_learner.split_advantages(*args, **params)
        fallback.assert_called_once_with(*args, **params)
    for result, expected in zip(actual, reference(*args, **params), strict=True):
        assert result.tobytes() == expected.tobytes()


@pytest.mark.parametrize("name", ["gamma", "combat_lambda", "macro_lambda"])
def test_changed_reference_default(name):
    args = fixture()
    with patch.dict(reference.__kwdefaults__, {name: 0.875}):
        expected = reference(*args)
        actual = packed_learner.split_advantages(*args)
    for result, wanted in zip(actual, expected, strict=True):
        assert result.tobytes() == wanted.tobytes()


def test_combat_cut_isolates_extreme_rewards_across_layouts():
    args = [a.copy() for a in fixture("combat", n=4096)]
    rewards, values, following_values, terminal, cuts, combat, following, _, macro_boot = args
    terminal[:] = cuts[:] = False
    cuts[63::64] = True
    terminal[127::128] = True
    combat[0] = False
    following[:] = True
    # The cut inside combat uses the two separate bootstraps, never row 64.
    rewards[63] = values[63] = -0.0
    following_values[63], macro_boot[63] = 3.0, -4.0
    expected = reference(*args)
    assert (expected[0][63], expected[1][63]) == (3.0, -4.0)
    limit = np.finfo(np.float32).max
    rewards[64:68] = [limit, -limit, -0.0, np.finfo(np.float32).tiny]
    changed = reference(*args)
    for before, after in zip(expected, changed, strict=True):
        assert before[:64].tobytes() == after[:64].tobytes()
    with reference_spy(side_effect=AssertionError), np.errstate(over="raise", invalid="raise"):
        for layout in (args, [a[::-1].copy()[::-1] for a in args]):
            actual = packed_learner.split_advantages(*layout)
            for result, wanted in zip(actual, changed, strict=True):
                assert result.tobytes() == wanted.tobytes()


def test_floating_point_faults_follow_reverse_order_and_caller_policy():
    args = fixture("combat", n=4096)
    rewards, values, following_values, terminal, cuts, _, following, _, _ = args
    terminal[:] = cuts[:] = False
    cuts[63::64] = True
    following[:] = True
    # The reverse loop subtracts at the final row before adding at row zero.
    limit = np.finfo(np.float32).max
    rewards[0] = following_values[0] = limit
    rewards[-1], following_values[-1], values[-1] = limit, 0.0, -limit
    with np.errstate(all="raise"):
        with pytest.raises(FloatingPointError) as expected:
            reference(*args)
        with pytest.raises(FloatingPointError) as actual:
            packed_learner.split_advantages(*args)
        assert actual.value.args == expected.value.args
    with np.errstate(over="ignore"):
        results = packed_learner.split_advantages(*args)
        for result, wanted in zip(results, reference(*args), strict=True):
            assert result.tobytes() == wanted.tobytes()


def test_packed_targets():
    rewards, _, _, terminal, cuts, combat, following, _, _ = fixture("irregular")
    n = len(rewards)
    truncated = cuts & ~terminal
    successor = np.arange(1, n + 1)
    successor[terminal] = 0
    successor[truncated] = n + np.arange(truncated.sum())
    macro = ~np.r_[combat, following[truncated]]
    pred = torch.from_numpy(np.random.default_rng(51).standard_normal((len(macro), 3), dtype=np.float32))
    pred[:, 0] = -pred[:, 0].abs()
    args = (pred, torch.zeros(n), rewards, terminal, cuts, macro, successor)
    with patch.object(packed_learner, "split_advantages", reference):
        expected = packed_learner.targets(*args)
    with reference_spy(side_effect=AssertionError):
        actual = packed_learner.targets(*args)
    assert actual.numpy().tobytes() == expected.numpy().tobytes()
    pred[0, 0] = float("inf")
    with pytest.raises(ValueError, match="Nonfinite"):
        packed_learner.targets(*args)
