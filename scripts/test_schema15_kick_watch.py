import schema15_kick_watch as watch


def test_retention():
    def pair(delta):
        return dict(n=192, delta_pp=delta)

    assert watch.decision(51, dict(paired=dict(safety=pair(-10))))
    assert not watch.decision(51, dict(paired=dict(safety=pair(-10.001))))
    assert watch.decision(128, dict(paired={}))
    pairs = dict(ema_vs_v0=pair(-3), raw_vs_v0=pair(-9))
    assert watch.decision(256, dict(paired=pairs))
    for key in pairs:
        assert not watch.decision(256, dict(paired={**pairs, key: pair(-11)}))


def test_disk_guard():
    assert watch.failed_disk("out of disk space", 14.99)
    assert watch.failed_disk("OSError: [Errno 28] No space left on device", 19)
    assert not watch.failed_disk("TimeoutError", 23)


def test_paired_baseline(monkeypatch):
    import pytest
    import schema15_kick_eval as ev

    seeds = [str(i) for i in range(192)]
    rows = [dict(seed=s) for s in seeds]
    for version in (51, 128, 256, 512):
        prefix = "v51_" if version == 51 else ""
        data = {"seeds": seeds, "v0_wins": [True] * 104 + [False] * 88,
                prefix + "raw": rows, prefix + "ema": rows}
        monkeypatch.setattr(ev.report, "read", lambda path: data.copy())
        ref = ev.baseline(version, seeds)
        assert ref["raw"] == ref["ema"] == rows
        data[prefix + "ema"] = rows[::-1]
        with pytest.raises(ValueError, match="Unpaired control"):
            ev.baseline(version, seeds)
