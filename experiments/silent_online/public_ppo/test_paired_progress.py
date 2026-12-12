"""Controls for paired, stratified milestone changes."""
import numpy as np
import pytest

from frozen_win_audit import PAIRS
from paired_progress import bootstrap, describe_raw, table
from win_trend import STAGES


def pair(i, old, new):
    def counts(stages):
        return [sum(int(s) >= k for s in stages) for k in range(6)]
    versions = PAIRS[i]
    pairs = list(zip(old, new, strict=True))
    gained = sum(a != "5" and b == "5" for a, b in pairs)
    lost = sum(a == "5" and b != "5" for a, b in pairs)
    return dict(games=len(old), old_stage=old, new_stage=new, first=versions[2], versions=list(versions[:2]),
                old=dict(counts=counts(old)), new=dict(counts=counts(new)),
                paired=dict(gained=gained, lost=lost, win_delta=(gained-lost)/len(old)))


def example():
    a, b = "01234534"*16, "02315504"*16
    c, d = "00554433"*16, "12255343"*16
    return dict(stages=STAGES, raw=dict(pairs=[pair(0, a, b), pair(1, c, d)],
                                       combined=pair(0, a+c, b+d)))


def test_pooled_bootstrap_keeps_opposite_strata_fixed():
    r = example()
    a, b = "0"*128, "5"*128
    r["raw"].update(pairs=[pair(0, a, b), pair(1, b, a)], combined=pair(0, a+b, b+a))
    data = describe_raw(r, 50)
    assert data["combined"]["pointwise95"] == [[0., 0.]]*5
    assert data["combined"]["simultaneous95"] == [[0., 0.]]*5
    assert data["win_difference_between_pairs95"] == [2., 2.]
    assert data["pairs"][0]["contribution"] is None


def test_multistage_changes_and_same_seed_dependence():
    q = pair(0, "0045", "5540")
    t = table(q)
    assert t[0, 5] == 2 and t[5, 0] == 1 and t[4, 4] == 1
    s = bootstrap(t, np.random.default_rng(42), draws=500)
    assert np.all(s == s[:, :1])
    assert np.mean(s) == pytest.approx(1., abs=.3)


def test_all_margins_and_additive_attribution_match():
    r = example()
    data = describe_raw(r, 1_000)
    assert data == describe_raw(r, 1_000)
    for result, ref in zip([*data["pairs"], data["combined"]],
                           [*r["raw"]["pairs"], r["raw"]["combined"]], strict=True):
        assert result["same"] + result["farther"] + result["earlier"] == ref["games"]
        assert sum(result["contribution"]) == pytest.approx(ref["paired"]["win_delta"])
        assert result["delta"][-1] == pytest.approx(ref["paired"]["win_delta"])
        assert np.allclose(result["delta"],
                           (np.array(ref["new"]["counts"])-ref["old"]["counts"])[1:]/ref["games"])
        for x, interval in zip(result["delta"], result["simultaneous95"], strict=True):
            assert interval[0] <= x <= interval[1]


@pytest.mark.parametrize("key", ["vector", "margin", "start", "counts", "same", "unequal", "order"])
def test_tampering_is_rejected(key):
    r = example()
    a, b = r["raw"]["pairs"]
    if key == "vector":
        a["old_stage"] = "6" * 128
    elif key == "margin":
        a["new"]["counts"][3] += 1
    elif key == "start":
        b["first"] = a["first"]
    elif key == "counts":
        r["raw"]["combined"]["paired"]["lost"] += 1
    elif key == "same":
        b["versions"] = a["versions"]
    elif key == "unequal":
        r["raw"]["pairs"][0] = pair(0, a["old_stage"]*2, a["new_stage"]*2)
    else:
        r["stages"] = STAGES[::-1]
    with pytest.raises(ValueError):
        describe_raw(r, 10)
