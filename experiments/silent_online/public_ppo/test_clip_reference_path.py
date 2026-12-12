"""Audit the archived frozen menus and the private timing snapshot chain."""
import hashlib
import json

import pytest

import clip_reference_path as path
from clip_reference_cost import ORDER, START, UPDATES

VERSIONS = list(range(START-1, START+UPDATES+1))


def artifact(v):
    return str(v).encode()


def digest(v):
    return hashlib.sha256(artifact(v)).hexdigest()


def manifest():
    frozen = {f"v{v}.npz": digest(v) for v in VERSIONS[:2]}
    blocks = {k: dict(chain=[digest(v) for v in VERSIONS]) for k in ORDER}
    return dict(start=START, updates=UPDATES, frozen=dict(source=frozen), blocks=blocks)


def archive():
    # Keep the historical number of legal menus. Alternate probabilities with
    # zero drift in the actor and a constant EMA. Every repeated order here
    # is intentionally identical and shares a single score per publication.
    lengths = [2]*102 + [1]*26 + [2]*118 + [1]*10
    fixture = dict(lengths=lengths, domains=[False]*128 + [True]*128)

    def state(first):
        return dict(values=[[first, first]]*256, policies=[
            [first, 1-first] if length > 1 else [1.] for length in lengths])

    scores = {digest(v): dict(raw=state(.25 if v % 2 else .75), ema=state(.5)) for v in VERSIONS}
    return dict(fixture=fixture, scores=scores, versions={k: VERSIONS.copy() for k in ORDER})


def test_oscillating_path_and_unchanged_ema():
    result = path.analyze(archive(), manifest())
    assert result["full"] and result["snapshots"] == len(VERSIONS)
    for arm in result["blocks"].values():
        for domain in ("macro", "combat"):
            d = arm["raw"][domain]
            assert d["all"]["n"] == 18 and d["last_six"]["n"] == 6
            assert d["pair_tv"] == [.5, .5] and d["net_tv"] == 0.
            assert d["all"]["value_projection"] == 1.
            assert d["all"]["retraced"] == 1. and d["all"]["remaining"] == 0.
            assert arm["ema"][domain]["all"]["retraced"] is None


def test_endpoint_only_fallback_keeps_the_four_arms_comparable():
    data = archive()
    data["versions"]["A2"].pop(3)
    result = path.analyze(data, manifest())
    assert not result["full"]
    for arm in result["blocks"].values():
        d = arm["raw"]["combat"]
        assert d["pair_tv"] == [.5, .5] and "trajectory" not in d


def test_bad_chain_or_missing_scores():
    data = archive()
    receipts = manifest()
    receipts["blocks"]["A2"]["chain"][1] = "0"*64
    with pytest.raises(ValueError, match="initial conditions"):
        path.analyze(data, receipts)
    del data["scores"][digest(START + 1)]
    with pytest.raises(ValueError, match="Missing"):
        path.analyze(data, manifest())


def test_menu_corruption():
    data = archive()
    data["scores"][digest(START)]["raw"]["policies"][0] = [.5, .6]
    with pytest.raises(ValueError, match="Invalid policy"):
        path.analyze(data, manifest())
    data = archive()
    data["fixture"]["lengths"][0] = 1
    with pytest.raises(ValueError, match="Changed"):
        path.analyze(data, manifest())


def test_inventory_checks_temporary_identity(tmp_path):
    for name in ORDER:
        train = tmp_path / name / "train"
        train.mkdir(parents=True)
        for v in [*VERSIONS[:2], *VERSIONS[-2:]]:
            (train / f"v{v}.npz").write_bytes(artifact(v))
        held = tmp_path / ("hold-" + name)
        held.mkdir()
        v = START + 1
        f = held / f"v{v}.npz"
        f.write_bytes(artifact(v))
        st = f.stat()
        ids = {str(v): dict(ino=st.st_ino, dev=st.st_dev, size=st.st_size, modified=st.st_mtime_ns)}
        (tmp_path / (name+"-holds.json")).write_text(json.dumps(ids))
    assert all(len(files) == 5 for files in path.inventory(tmp_path, manifest()).values())
    ids[str(v)]["modified"] += 1
    (tmp_path / "A2-holds.json").write_text(json.dumps(ids))
    with pytest.raises(ValueError, match="identity"):
        path.inventory(tmp_path, manifest())
    (tmp_path / "hold-A1" / f"v{v}.npz").write_bytes(b"edited")
    with pytest.raises(ValueError, match="Bad private"):
        path.inventory(tmp_path, manifest())
