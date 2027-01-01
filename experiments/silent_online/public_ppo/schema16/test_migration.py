"""Synthetic CPU publications only. No optimization, live state or worker processes."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def bridge(monkeypatch):
    # S15's standalone worker modules import schema14_* from the public_ppo root.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent))
    from . import migration
    from schema15.native_actor import DLL

    if not DLL.is_file():
        pytest.skip("S15's receipt requires a preexisting DLL digest. Never build it in this test.")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(515)
        yield migration


def _moments(learner, version, rows):
    learner.controller.completed = version
    learner.controller.control.microbatches = version * 2 * rows // 512
    steps = learner.optimizer_steps_at(version, rows)
    for i, group in enumerate(learner.optimizer.param_groups):
        group["lr"] = learner.rate_for_update(version)
        for j, p in enumerate(group["params"]):
            if not i:
                values = dict(
                    step=torch.tensor(float(steps)),
                    exp_avg=torch.full_like(p, -j / 100),
                    exp_avg_sq=torch.full_like(p, j / 10 + 1),
                )
            else:
                split = group["splits"][j]
                r, w = p.shape[0] // split, p.shape[1]
                mag = (r, 1) if r >= w else (1, w)
                values = dict(
                    step=steps,
                    momentum=torch.full_like(p, 0.1),
                    variance=p.new_full((split, *mag), 1.0),
                )
            learner.optimizer.state[p] = values


def _publish(b, folder, version, lanes):
    from schema14_curriculum import Bank
    from schema15.live import scratch_protocol

    runner = b.runner
    with b._scratch(lanes):
        learner, ema = b._make(dict(effective_rows=4096, practice_lanes=lanes), extended=False)
        if version:
            _moments(learner, version, runner.ROWS)
        # Ensure that confusing either shadow with the raw model is observable.
        ema["actor.cls"].fill_(0.25)
        learner.ema5m["actor.cls"].fill_(-0.75)
        bank = Bank(None, version) if lanes else runner.FreshBank(None, version)
        streams = {i: dict(lane=i, pending={"cursor": i}) for i in range(24)} if version else {}
        if lanes:
            for lane in streams.values():
                lane["practice"] = {"marker": "preserve", "position": 3}
        runner.write_json(folder / "protocol.json", scratch_protocol(4096, 0))
        if lanes:
            runner.write_json(folder / "protocol-practice.json", scratch_protocol(4096, lanes))
        published = runner.publish(
            folder, b.SHAPE, 512, learner, ema, SimpleNamespace(bank=bank, streams=streams)
        )
        return published, torch.get_rng_state(), bank.checkpoint(), streams


@contextmanager
def _folders():
    with tempfile.TemporaryDirectory(prefix="s16-fixture-") as root:
        src, dst = Path(root) / "copy", Path(root) / "offline"
        src.mkdir()
        dst.mkdir()
        yield src, dst


@pytest.mark.parametrize("version,lanes", [(0, 0), (6145, 6), (7169, 6)])
def test_verified_roundtrip(bridge, version, lanes, capsys):
    b = bridge
    with _folders() as (src, dst):
        saved, rng, bank, streams = _publish(b, src, version, lanes)
        pointer = (src / "latest.json").read_bytes()
        pin = json.loads(pointer)["receipt"]
        before = torch.get_rng_state()
        env = {k: v for k, v in os.environ.items() if k.startswith("STS2_S14_")}
        with pytest.raises(ValueError, match="Unpinned"):
            b.convert(src, dst, expected_receipt="0" * 64)
        if version:
            path, digest = b.convert(src, dst, expected_receipt=pin)
        else:
            b.main(["convert", str(src), str(dst), "--receipt", pin])
            report = json.loads(capsys.readouterr().out)
            path, digest = Path(report["archive"]), report["receipt"]
            assert report["manifest"] == b.contract() and report["source"] == pin
            assert report["clock"] == saved["contract"]["clock"]
            b.main(["verify", str(path), "--receipt", digest])
            assert json.loads(capsys.readouterr().out) == report
        assert not (dst / "latest.json").exists()
        assert (src / "latest.json").read_bytes() == pointer
        assert b.runner.digest(src / f"v{version}.pt") == saved["sha256"]
        with pytest.raises(ValueError, match="Invalid S16 receipt"):
            b.restore(path, expected_receipt=pin)
        restored = b.restore(path, expected_receipt=digest)
        if not version:
            from . import checkpoint

            empty_bank, cursors = checkpoint.cursors(restored)
            assert empty_bank.generation == 0 and not cursors
        assert torch.equal(before, torch.get_rng_state())
        assert env == {k: v for k, v in os.environ.items() if k.startswith("STS2_S14_")}
        assert restored.contract["clock"] == saved["contract"]["clock"]
        assert restored.contract["manifest"] == b.contract()
        assert restored.contract["source"] == pin
        assert json.loads(restored.bank) == bank
        assert json.loads(restored.streams) == json.loads(json.dumps(streams))
        assert torch.equal(restored.rng, rng)
        learner = restored.learner
        assert learner.practice_lanes == lanes and learner.version == version
        assert (
            restored.ema["actor.cls"].eq(0.25).all() and learner.ema5m["actor.cls"].eq(-0.75).all()
        )
        assert not learner.model.actor.cls.eq(0.25).all()
        for name in b.model.MODEL_NEW:
            parameter = dict(learner.model.named_parameters())[name]
            assert not torch.count_nonzero(parameter)
            assert not torch.count_nonzero(restored.ema[name])
            assert not torch.count_nonzero(learner.ema5m[name])
            if version:
                slot = learner.optimizer.state[parameter]
                assert slot["step"].item() == 0
                assert not torch.count_nonzero(slot["exp_avg"])
                assert not torch.count_nonzero(slot["exp_avg_sq"])
            else:
                assert parameter not in learner.optimizer.state
        if version:
            assert learner.rows_for_update(version) == 8192
            expected = 1.25e-4 if version > 7168 else 1.5e-4
            assert [g["lr"] for g in learner.optimizer.param_groups] == [expected, expected]
            assert learner.rate_for_update(7168) == 1.5e-4
            assert learner.rate_for_update(7169) == 1.25e-4
            assert restored.contract["clock"]["optimizer_steps"] == 4608 * 48 + (version - 4608) * 24
            _check_actors(b, src / f"v{version}.pt", restored)
            _check_rejections(b, saved["contract"], pin, restored)
            assert torch.equal(before, torch.get_rng_state())
        with pytest.raises(FileExistsError):
            b._save(path, {})
        with path.open("ab") as file:
            file.write(b"injected")
        with pytest.raises(ValueError, match="archive digest"):
            b.restore(path, expected_receipt=digest)


def _check_actors(b, source, restored):
    from . import inference, qualification
    from .observation import Lane, Frame
    from .test_deck import macro_states
    from .test_model import records

    # Include the full selector, incremental include/omit, event, bundle
    # and rest-site menus alongside the first combat roster and map rows.
    sample = (*records(), *(Lane().observe(Frame(state)) for state in macro_states()))
    n = len(sample)
    report = qualification.step_zero(
        restored,
        source.parent,
        sample,
        native=True,
        private=(torch.arange(n * 2).view(n, 2) % 8, torch.arange(n * 2).view(n, 2) % 8 + 8),
        auxiliary=torch.ones(n, 12),
    )
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["source"] == restored.contract["source"]
    assert report["clock"] == restored.learner.version
    assert report["tracks"] == ["raw", "ema", "ema5m"]
    assert report["macro"] == n - 1 and report["combat"] == 1
    assert report["legal"] == sum(len(d.base.menu) for d in sample)
    assert all(
        report[k]
        for k in ("native", "abi_bytes", "reference", "packed", "private_critic", "probes")
    )
    for track in report["tracks"]:
        actor = restored.actor(track)
        assert (
            not actor.training
            and actor.cls.data_ptr() != restored.learner.model.actor.cls.data_ptr()
        )
        result = inference.Frozen(actor).predict(sample)
        assert result.legal.sum() == report["legal"]
    with pytest.raises(ValueError, match="Expected raw"):
        restored.actor("unknown")
    with pytest.raises(ValueError, match="public decisions"):
        qualification.step_zero(restored, source.parent, ())
    with pytest.raises(ValueError, match="comparison receipt"):
        qualification._original(source.parent, "0" * 64, restored.learner.version)
    with pytest.raises(ValueError, match="Different"):
        qualification._equal(torch.ones(1), torch.ones(1, dtype=torch.int64), "dtype")
    with pytest.raises(ValueError, match="Nonfinite"):
        qualification._equal(torch.zeros(1) + torch.inf, torch.zeros(1) + torch.inf, "logits")


def _check_rejections(b, c, pin, restored):
    for boundary, executable in (
        (3072, b.runner.PRE_SCRATCH02_EXECUTION),
        (4608, b.runner.PRE_SCRATCH03_EXECUTION),
        (6144, b.runner.PRE_SCRATCH04_EXECUTION),
        (7168, b.runner.PRE_SCRATCH05_EXECUTION),
    ):
        # Isolate compatibility only. The original loader still verifies
        # the complete optimizer clock and schedule on every conversion.
        early = dict(c, execution_fingerprint=executable, clock=dict(c["clock"], version=boundary))
        assert b._geometry(early, pin) == {"effective_rows": 4096, "practice_lanes": 6}
        with pytest.raises(ValueError, match="geometry"):
            b._geometry(dict(early, clock=dict(early["clock"], version=boundary + 1)), pin)
    for edit in (
        dict(native="invalid"),
        dict(execution_fingerprint="invalid"),
        dict(training_sources={}),
        dict(execution_fingerprint=b.runner.PRE_SCRATCH04_EXECUTION),
        dict(schema=16),
        dict(fading={}),
        dict(scratch=None),
    ):
        with pytest.raises(ValueError, match="geometry"):
            b._geometry(c | edit, pin)
    with torch.no_grad():
        victim = restored.ema["actor.cls"]
        saved = victim.clone()
        victim.fill_(float("nan"))
        with pytest.raises(ValueError, match="Nonfinite"):
            restored.actor("ema")
        victim.fill_(0.0)
        with pytest.raises(ValueError, match="weights differ"):
            restored.actor("ema")
        victim.copy_(saved)
        parameter = restored.learner.model.actor.s16.action
        moment = restored.learner.optimizer.state[parameter]
        prior = moment["exp_avg"]
        moment["exp_avg"] = prior[:1]
        with pytest.raises(ValueError, match="moment"):
            b._check_slots(restored.learner, c["clock"]["optimizer_steps"])
        moment["exp_avg"] = prior
        moment["step"].add_(1)
        with pytest.raises(ValueError, match="step differs"):
            b._check_slots(restored.learner, c["clock"]["optimizer_steps"])
        moment["step"].sub_(1)
        b._check_slots(restored.learner, c["clock"]["optimizer_steps"])
        # Reject modifications even when a caller could recompute an outer
        # archive digest. The source must reconstruct without the new tensors.
        with b._scratch(6):
            old, _ = b._make(b._geometry(c, pin), extended=False)
        prior.flatten()[0] = 1
        with pytest.raises(ValueError, match="zero initial adapter moments"):
            b._verify(restored.learner, restored.ema, old, c)
        prior.flatten()[0] = 0
        with pytest.raises(ValueError, match="clock differs"):
            b._verify(restored.learner, restored.ema, old, dict(c, clock={}))
        parameter.flatten()[0] = 1
        with pytest.raises(ValueError, match="step zero"):
            b._verify(restored.learner, restored.ema, old, c)
        parameter.flatten()[0] = 0
        inherited = restored.learner.optimizer.state[restored.learner.model.actor.cls]["exp_avg"]
        saved = inherited.clone()
        inherited.add_(1)
        with pytest.raises(ValueError, match="inherited S15 component"):
            b._verify(restored.learner, restored.ema, old, c)
        inherited.copy_(saved)
        b._verify(restored.learner, restored.ema, old, c)


def test_refuse_live_tree_and_collisions(bridge):
    with _folders() as (src, dst):
        with pytest.raises(SystemExit):
            bridge.main(["convert", str(src), str(dst), "--receipt", "bad"])
        with pytest.raises(ValueError, match="distinct"):
            bridge.convert(src, src, expected_receipt="")
        with pytest.raises(ValueError, match="live trees"):
            bridge._offline(bridge.runner.bundle.ROOT)
        receipt = dst / "test.s16.json"
        receipt.write_bytes(b"existing")
        with pytest.raises(FileExistsError):
            bridge._save(dst / "test.s16.pt", {})
        assert receipt.read_bytes() == b"existing"
        assert not (dst / "test.s16.pt").exists()
