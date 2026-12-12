"""Small CPU fixtures for the evaluation-only EMA tool."""
import numpy as np
import pytest

from ema_horizons import HALVES, build


def snapshot(folder, version, steps, raw):
    np.savez(folder / f"v{version}.npz", schema=13, width=256, heads=8, layers=4,
             id_version=1, ema_steps=steps, x=np.array([raw], np.float32),
             ema__x=np.array([0], np.float32))


def test_endpoint_and_control(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for i, raw in enumerate([99, 2, 4]):
        snapshot(source, i, 48*i, raw)
    out = tmp_path / "shadows"
    build(source, 0, 2, out)
    for h in HALVES:
        a = 2 ** (-24576/h)
        with np.load(out / f"eval-only-v2-half-{h}.npz") as weights:
            np.testing.assert_allclose(weights["ema__x"], [(1-a)*(2*a+4)], rtol=1e-6)
            assert weights["x"][0] == 4
    with pytest.raises(FileExistsError):
        build(source, 0, 2, out)
    with pytest.raises(ValueError):
        build(source, 0, 2, source / "out")


def test_gaps_and_step_changes(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    snapshot(source, 0, 0, 1)
    out = tmp_path / "shadows"
    with pytest.raises(FileNotFoundError):
        build(source, 0, 2, out)
    snapshot(source, 1, 47, 2)
    with pytest.raises(ValueError, match="cadence"):
        build(source, 0, 1, out)
    assert not out.exists()
