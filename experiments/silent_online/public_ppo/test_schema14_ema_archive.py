import hashlib
import json
import os

import pytest
import torch

from schema14_ema_archive import KEEP_SECONDS, load_ema, prune, save_ema


def sample(version, timestamp):
    contract = dict(vocab={"pad": 0}, shape={"layers": 4})
    manifest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    training = dict(version=version, decisions=123, plan=dict(half_life=10), vocab=contract["vocab"],
                    manifest=manifest, streams={"private": 1}, optimizer={"adam": 42},
                    ema={"actor.a": torch.tensor([1.5]), "critic.b": torch.tensor([3])})
    report = dict(schema=14, checkpoint=f"v{version}", timestamp=timestamp, games=192,
                  weights="ema", manifest=manifest, decisions=123, half_life=10)
    return contract, training, report


def test_slim_roundtrip_and_retry(tmp_path):
    c, t, report = sample(10, 123)
    path = save_ema(tmp_path, c, t, report)
    assert path == save_ema(tmp_path, c, t, report)
    path.with_suffix(".json").unlink()
    save_ema(tmp_path, c, t, report)
    saved = load_ema(path)
    assert saved["contract"] == c
    assert set(saved["training"]) == {"version", "decisions", "ema", "plan", "vocab", "manifest"}
    assert saved["training"]["ema"] == t["ema"]
    t["ema"]["actor.a"].add_(1)
    with pytest.raises(ValueError, match="readback"):
        save_ema(tmp_path, c, t, report)
    assert load_ema(path)["training"]["ema"]["actor.a"].item() == 1.5


def test_expiration_day_pin_and_scope(tmp_path):
    for i, stamp in enumerate([20, 30, 40, 86401, 86402, 86403, 86404, 172801], 1):
        save_ema(tmp_path, *sample(i, stamp))
    (tmp_path / "v1.pin").touch()
    other = tmp_path / "do-not-touch.pt"
    other.write_bytes(b"other")
    now = KEEP_SECONDS + 86402
    assert prune(tmp_path, now=now) == ["v2.pt", "v4.pt"]
    assert (tmp_path / "v2.pt").exists()
    assert prune(tmp_path, now=now, execute=True) == ["v2.pt", "v4.pt"]
    assert not (tmp_path / "v2.json").exists()
    assert prune(tmp_path, now=now+86400) == ["v5.pt", "v6.pt"]
    assert other.read_bytes() == b"other"
    for i in [1, 3, 5, 6, 7, 8]:
        assert load_ema(tmp_path / f"v{i}.pt")["training"]["version"] == i


@pytest.mark.parametrize("fault", ["candidate", "daily", "missing", "link"])
def test_damage_blocks_deletion(tmp_path, fault):
    a = save_ema(tmp_path, *sample(1, 20))
    b = save_ema(tmp_path, *sample(2, 30))
    if fault == "link":
        os.link(a, tmp_path / "another")
    elif fault == "missing":
        b.with_suffix(".json").unlink()
    else:
        (a if fault == "candidate" else b).write_bytes(b"bad")
    with pytest.raises((ValueError, FileNotFoundError)):
        prune(tmp_path, now=500000, execute=True)
    assert a.exists() and b.exists()


def test_reject_wrong_source(tmp_path):
    c, t, report = sample(10, 123)
    with pytest.raises(ValueError):
        save_ema(tmp_path, c, t, dict(report, checkpoint="v9"))
    assert not list(tmp_path.iterdir())
