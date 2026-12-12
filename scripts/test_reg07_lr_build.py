"""Offline tests for private REG-07 learning-rate plans and resume guards."""

import json
from types import SimpleNamespace

import pytest

import reg07
import reg07_lr_build as builder


@pytest.mark.parametrize("arm,factor,rate", [
    ("control", 1, .00005), ("ga4-1x", 4, .00005),
    ("ga4-2x", 4, .0001), ("ga4-4x", 4, .0002),
])
def test_arm(arm, factor, rate, tmp_path, monkeypatch):
    base = tmp_path / "private"
    monkeypatch.setattr(reg07, "BASE", base)
    spec = builder.build(arm)
    assert not base.exists()
    assert spec["learning_rate"] == rate and spec["prefight_learning_rate"] == .00005
    assert spec["factor"] == factor and spec["optimizer_steps"] == 48 // factor
    assert spec["ema_step_decay"] == .999 ** factor
    files = builder.sources(arm)
    original = reg07.sources(factor)
    assert {k for k in files if files[k] != original[k]} == {"ppo_timed.py"}
    timed = files["ppo_timed.py"].decode()
    assert f'reg07_lr_arm="{arm}"' in timed
    assert 'result["prefight_learning_rate"]' in timed
    start = timed.index("        if (not saved or")
    stop = timed.index("\n    else:", start)
    guard = compile("if True:\n" + timed[start:stop], "<private resume guard>", "exec")
    head = SimpleNamespace(param_groups=[dict(lr=.00005)])
    opt = SimpleNamespace(param_groups=[dict(lr=rate)], prefight_adam=head)
    saved = dict(prefight={}, prefight_adam={})
    env = dict(opt=opt, saved=saved, positive_learning_rate=float, lr=str(rate))
    exec(guard, env)
    saved.update(reg07_factor=factor, reg07_lr_arm=arm)
    exec(guard, env)
    for bad in (dict(lr=None), dict(lr="0.001"), dict(saved={}),
                dict(saved=dict(saved, reg07_lr_arm="other"))):
        with pytest.raises(ValueError):
            exec(guard, env | bad)
    head.param_groups[0]["lr"] = .001
    with pytest.raises(ValueError):
        exec(guard, env)


def test_stage_once(tmp_path, monkeypatch):
    base = tmp_path / "private"
    monkeypatch.setattr(reg07, "BASE", base)
    monkeypatch.setattr(builder, "sources", lambda arm: {"example.py": b"pass"})
    with pytest.raises(ValueError):
        builder.build("control", "../outside")
    spec = builder.build("control", "example")
    assert json.loads((base / "example/manifest.json").read_text()) == spec
    assert (base / "example/code/example.py").read_bytes() == b"pass"
    with pytest.raises(FileExistsError):
        builder.build("control", "example")
