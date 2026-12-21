"""Panel shape and replay cost accounting without a native runtime."""

from pathlib import Path
import pytest

from ..perf15_actor import MATRICES, cost, instrument, live_price, price, sizes


def calibration():
    return dict(
        panel_cycles={k: list(range(2, 14)) for k in MATRICES},
        exp_cycles=[(n + 15) // 16 for n in range(1, 65)],
        scored=1,
        passes=[dict(cycles=dict(body=10_000))],
    )


def test_actor_price_measures_partial_tiles():
    ledger = calibration()
    curve = ledger["panel_cycles"]["tag"]
    assert cost(curve, 0) == 0
    assert cost(curve, 13) == 15
    values = price(ledger, {"tag": {"13,1": 2}, "prior": {"0,0": 1}})
    assert values["tag"]["projected_share_saved"] == pytest.approx(1 - 2 / 15)
    assert values["tag"]["row_share_saved"] == pytest.approx(1 - 1 / 13)
    assert values["prior"]["projected_share_saved"] == 0
    with pytest.raises(ValueError):
        price(ledger, {"tag": {"3,4": 1}})


def test_scored_submissions_only_and_tile_geometry():
    counts = {"150,10,65,2,7": 2}
    hist, masked, exps = sizes(counts)
    assert hist["tag"] == {150: 2}
    assert hist["qkv"] == {65: 8}
    assert hist["kv"] == {64: 2}
    assert hist["history"] == {7: 2}
    assert exps == {64: (65 * 4 + 2) * 4 * 2, 1: 65 * 4 * 4 * 2, 2: 2 * 4 * 2}
    assert masked == pytest.approx(
        1 - (4 * 65 * 65 + 2 * 64 + 2 * 2) / (4 * 65 * 80 + 2 * 64 + 2 * 16)
    )
    output = live_price(calibration(), counts)
    assert output["by_layer"]["qkv"]["panels"] == 48
    assert output["by_layer"]["qkv"]["partial"] == 8
    assert output["exp_tail_share"] > 0
    for invalid in ({}, {"15,0,9,1,1": 1}, {"7,0,8,2,1": 1}):
        with pytest.raises(ValueError):
            sizes(invalid)


def test_probe_rejects_source_drift():
    source = (Path(__file__).parents[1] / "schema15_native.cpp").read_text(encoding="utf-8")
    assert instrument(source).count("API void perf_panels") == 1
    with pytest.raises(ValueError):
        instrument(source.replace("static void records(", "static void changed("))
