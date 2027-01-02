"""Disposable synthetic checkpoints, tiny real PPO steps, no host or training loop."""

from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest
import torch

from . import model, native, streams
from .observation import Decision
from .test_migration import _publish
from .test_model import records


@contextmanager
def _fixture(monkeypatch, *, full_clocks=False):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent))
    from . import checkpoint as cp
    from . import learner as learning
    if not cp.m.DLL.is_file():
        pytest.skip("No matching S15 actor")
    if os.environ.get("S16_ABI2") and os.environ.get("S16_HOST"):
        runtime = cp.Runtime(
            native.Library(Path(os.environ["S16_ABI2"]), os.environ["S16_ABI2_SHA256"]),
            Path(os.environ["S16_HOST"]),
        )
    else:
        runtime = cp.Runtime(None, None)
        monkeypatch.setattr(cp.Runtime, "identity", lambda self: {"fixture": True})
    with tempfile.TemporaryDirectory(prefix="s16-continuity-") as work, torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(515)
        src, dst, trained = [Path(work) / x for x in ("source", "migrated", "trained")]
        for d in (src, dst, trained):
            d.mkdir()
        # Always use four actual records per micro. The opt-in fixture keeps
        # all 24 Hybrid steps and the exact schedule, clocks and EMA factors.
        # Smaller fault-injection tests need only one step per update.
        if not full_clocks:
            monkeypatch.setattr(cp.runner, "ROWS", 4096)
        _publish(cp.m, src, 6144, 6)
        pin = json.loads((src / "latest.json").read_bytes())["receipt"]
        archive, receipt = cp.m.convert(src, dst, expected_receipt=pin)
        migrated = cp.m.restore(archive, expected_receipt=receipt)
        yield cp, learning, runtime, migrated, trained


def _groups(cp, version):
    from schema14_curriculum import Bank
    from .collector import practice_type

    oc = cp.oc
    with cp.m._scratch(6):
        vocab = oc.vocabulary()[0]
        private = oc.build_private_vocab(oc._COMBAT_RUNTIME, combat_v2=True)
        practice = practice_type()
        checkpoints = {}
        for lane in range(24):
            collector = oc.Collector(
                SimpleNamespace(), lane=lane, seed=141 + lane, vocab=vocab,
                private_vocab=private, manifest=oc.manifest_hash(), capture_private=True, aux234=True,
            )
            collector._identity["schema"] = 15
            collector._last_version = version - 1
            collector._trajectory = 1
            collector.practice = practice(
                collector, [], oc.Report(), openings=True, cache=oc.SaveCache()
            )
            if collector.practice.reserved:
                collector.practice.debt["target"] = lane + 1
            checkpoints[lane] = streams.wrap(collector.checkpoint(), None)
        return SimpleNamespace(bank=Bank(None, version), streams=checkpoints)


def _step(cp, learning, state, *, steps=1, guard=lambda: None):
    if "." in __package__:
        from ..schema15.tests import fixtures
    else:
        from schema15.tests import fixtures
    actor = state.learner
    rows = (Decision(fixtures.view(fixtures.fight(), mode=0), {}, ()), *records()[::2], records()[-1])
    n = len(rows)
    private = (torch.ones((n, 2), dtype=torch.long), torch.ones((n, 2), dtype=torch.long))
    aux = torch.ones(n, 12)
    public = model.collate(rows, private=private, aux=aux)
    with torch.no_grad():
        logp = actor.model.policy(public.public).logits.log_softmax(1)[:, 0]
    adv = torch.rand(n) - 0.5
    targets = torch.stack([logp, adv, adv / 2, adv / 3, logp, adv / 4], dim=1)
    # As in mix.attach, the two extra proximal-reference columns are attached
    # only after the packed target pass has frozen the learner's start scores.
    tiny = replace(public, targets=targets)
    actor.begin_update()
    for _ in range(steps):
        guard()
        actor.step([tiny] * 16)
    stats = actor.end_update()
    assert stats["aux_microbatches"] == 16 * steps
    assert all(p.grad is not None for p in actor.model.parameters())
    cp.runner.update_ema(state.ema, actor.model.state_dict(), cp.runner.ROWS, actor.ema5m)
    return {
        k: cp.runner.state_fingerprint(v)
        for k, v in cp.runner.components(actor, state.ema).items()
    }


def _corrupt(path, data, cp):
    # Write a brand new, consistently re-hashed adversarial archive.
    path.mkdir()
    data["contract"]["hashes"] = cp.m._hashes(data)
    pin = cp.m._save(path / cp._name(data["contract"]["clock"]["version"]), data)
    (path / cp.LATEST).write_text(json.dumps(dict(
        version=data["contract"]["clock"]["version"], receipt=pin
    )), encoding="utf-8")
    return pin


@pytest.mark.parametrize("steps", [
    1,
    pytest.param(24, marks=pytest.mark.skipif(
        os.environ.get("S16_FULL_CLOCKS") != "1",
        reason="Requires a separate CPU window for the full Hybrid clock fixture",
    )),
])
def test_trained_round_trip_and_exact_next_step(monkeypatch, steps):
    start = time.monotonic()
    with _fixture(monkeypatch, full_clocks=steps == 24) as (cp, learning, runtime, m, folder):
        def guarded_step(state):
            def guard():
                if steps == 1:
                    return
                assert not torch.version.cuda and not torch.version.hip
                assert torch.get_num_threads() == 1 and time.monotonic() - start < 600
                headroom = cp.runner.free()
                if any(a < b for a, b in zip(headroom, (5.5, 10.0, 18.0), strict=True)):
                    pytest.fail(f"Insufficient S16 continuity headroom {headroom}")

            fingerprints = _step(cp, learning, state, steps=steps, guard=guard)
            if steps == 24:
                print("full schedule", state.learner.version, "steps", steps, fingerprints, flush=True)
            return fingerprints

        cp.install_rng(m)
        first = guarded_step(m)
        publication = learning.snapshot(m.learner)
        assert all(
            m.learner.optimizer.state[p]["step"].item() == steps
            for p in m.learner.model.actor.s16.parameters()
        )
        groups = _groups(cp, m.learner.version)
        start_rng = torch.get_rng_state().clone()
        env = dict(os.environ)
        path, pin = cp.publish(folder, m, groups, runtime)
        assert torch.equal(torch.get_rng_state(), start_rng) and env == dict(os.environ)
        pointer = (folder / cp.LATEST).read_bytes()
        with pytest.raises(FileExistsError):
            cp.publish(folder, m, groups, runtime)
        assert not (folder / ".s16-publication").exists()
        with pytest.raises(ValueError, match="latest receipt"):
            cp.restore(folder, runtime, expected_receipt="0" * 64)
        with pytest.raises(ValueError, match="contract"):
            cp.m.restore(path, expected_receipt=pin)
        if runtime.library is not None and cp.public_codec.configured() is not None:
            # An accelerated publication cannot silently become a reference
            # recovery even if its model, optimizer and source all still match.
            with monkeypatch.context() as disabled:
                disabled.delenv("S16_PUBLIC_CODEC")
                disabled.delenv("S16_PUBLIC_CODEC_SHA256")
                with pytest.raises(ValueError, match="changed a component or its contract"):
                    cp.restore(folder, runtime, expected_receipt=pin)
            assert torch.equal(torch.get_rng_state(), start_rng)
        uninterrupted = guarded_step(m)
        next_rng = torch.get_rng_state().clone()
        recovered = cp.restore(folder, runtime, expected_receipt=pin)
        assert learning.snapshot(recovered.learner) == publication
        assert learning.inference.export_actor(recovered.actor("raw")) == publication
        assert torch.equal(torch.get_rng_state(), next_rng)
        assert torch.equal(recovered.rng, start_rng)
        changed = replace(recovered, rng=recovered.rng.clone())
        changed.rng[0] ^= 1
        with pytest.raises(ValueError, match="Modified S16 RNG"):
            cp.install_rng(changed)
        assert torch.equal(torch.get_rng_state(), next_rng)
        assert env == dict(os.environ)
        clock = recovered.contract["clock"]
        assert clock["version"] == 6145 and clock["lr"] == clock["normuon_lr"] == 0.00015
        assert clock["adapter_steps"] == steps
        assert clock["optimizer_steps"] == clock["adapter_origin"] + steps
        if runtime.library is not None:
            assert recovered.contract["runtime"].get("public_codec") == os.environ.get(
                "S16_PUBLIC_CODEC_SHA256"
            )
        if steps == 24:
            assert clock["adapter_origin"] == 258048 and clock["optimizer_steps"] == 258072
            assert cp.runner.ROWS == 98304
        for key in ("raw", "ema", "ema5m", "optimizer", "controller"):
            assert recovered.contract["hashes"][key] == first[key]
        for name in ("raw", "ema", "ema5m"):
            assert all(p.count_nonzero() for p in recovered.actor(name).s16.parameters())
        if runtime.library is not None:
            from . import native_qualification as q
            actor = recovered.actor("raw")
            gate = q.audit(actor, records(), runtime.library, width=3)["gate"]
            assert gate["changed_macro"] and not any(
                gate[name] for name in ("zero_errors", "combat_errors", "queue_errors", "mask_errors")
            )
            assert max(gate["fp32_max_error"], gate["packed_fp32_max_error"]) <= 2e-5
        bank, outer = cp.reopen(recovered)
        assert streams.digest(outer) == streams.digest(groups.streams)
        assert bank.generation == 6145
        assert outer[5]["base"]["practice"]["gap"]["debt"]["target"] == 6
        assert recovered.protocols == m.protocols and recovered.source_receipt == m.source_receipt
        assert recovered.contract["lineage"] == dict(
            migration=m.receipt, parent=m.receipt, version=6144
        )
        _, cursors = cp.cursors(recovered)
        assert cursors[4].unpack(4) == outer[4] and not cursors[4].migrated
        for item, lane in (
            (cursors[4], 5), (replace(cursors[4], generation=6144), 4),
            (replace(cursors[4], migrated=True), 4), (replace(cursors[4], data=outer[1]), 4),
        ):
            with pytest.raises(ValueError, match="cursor"):
                item.unpack(lane)
        cp.install_rng(recovered)
        assert uninterrupted == guarded_step(recovered)
        assert torch.equal(torch.get_rng_state(), next_rng)
        groups2 = _groups(cp, 6146)
        with pytest.raises(ValueError, match="latest receipt"):
            cp.publish(folder, recovered, groups2, runtime, expected_previous="1" * 64)
        assert (folder / cp.LATEST).read_bytes() == pointer
        new, pin2 = cp.publish(folder, recovered, groups2, runtime, expected_previous=pin)
        assert path.is_file() and new != path and pin2 != pin
        after = cp.restore(folder, runtime, expected_receipt=pin2)
        assert after.contract["clock"]["adapter_steps"] == 2 * steps
        if steps == 24:
            assert after.contract["clock"]["optimizer_steps"] == 258096
        assert after.contract["lineage"] == dict(
            migration=m.receipt, parent=pin, version=6145
        )
        with pytest.raises(ValueError, match="latest receipt"):
            cp.restore(folder, runtime, expected_receipt=pin)


def test_interrupted_pair_publication_never_replaces_a_checkpoint(monkeypatch):
    with _fixture(monkeypatch) as (cp, learning, runtime, state, folder):
        _step(cp, learning, state)
        groups = _groups(cp, 6145)
        original = cp._link_once

        def partial(source, dest):
            if dest.suffix == ".json":
                raise OSError("Interruption between the data and receipt")
            return original(source, dest)

        with monkeypatch.context() as fault:
            fault.setattr(cp, "_link_once", partial)
            with pytest.raises(OSError, match="Interruption"):
                cp.publish(folder, state, groups, runtime)
        orphan = folder / cp._name(6145)
        assert not (folder / cp.LATEST).exists() and state.published is None
        assert not (folder / ".s16-publication").exists()
        identity = orphan.stat().st_ino, cp.runner.digest(orphan)
        # A conflicting retry must not mutate the existing file or the pointer.
        with torch.random.fork_rng(devices=[]):
            torch.rand(1)
            with pytest.raises(FileExistsError):
                cp.publish(folder, state, groups, runtime)
        assert not (folder / cp.LATEST).exists()
        # A later interruption can leave both immutable files but no committed pointer.
        original_replace = Path.replace

        def prevent_pointer(source, destination):
            if destination == folder / cp.LATEST:
                raise OSError("Interruption before latest pointer")
            return original_replace(source, destination)

        with monkeypatch.context() as fault:
            fault.setattr(Path, "replace", prevent_pointer)
            with pytest.raises(OSError, match="before latest"):
                cp.publish(folder, state, groups, runtime)
        assert state.published is None and not (folder / cp.LATEST).exists()
        orphan_receipt = orphan.with_suffix(".json")
        observed_receipt = orphan_receipt.stat().st_ino, cp.runner.digest(orphan_receipt)
        with cp._exclusive(folder):
            with pytest.raises(OSError):
                with cp._exclusive(folder):
                    pytest.fail("A second publisher acquired an already held lock")
        path, receipt = cp.publish(folder, state, groups, runtime)
        assert path == orphan and identity == (path.stat().st_ino, cp.runner.digest(path))
        assert observed_receipt == (orphan_receipt.stat().st_ino, receipt)
        previous = cp.restore(folder, runtime, expected_receipt=receipt)
        assert previous.learner.version == 6145
        # A later publication can fail at the same point while the previous
        # pointer must remain usable by a fresh owner.
        original_pointer = (folder / cp.LATEST).read_bytes()
        cp.install_rng(previous)
        expected = _step(cp, learning, state)
        groups2 = _groups(cp, 6146)
        with monkeypatch.context() as fault:
            fault.setattr(Path, "replace", prevent_pointer)
            with pytest.raises(OSError, match="before latest"):
                cp.publish(folder, state, groups2, runtime, expected_previous=receipt)
        assert state.published == receipt and (folder / cp.LATEST).read_bytes() == original_pointer
        uncommitted = folder / cp._name(6146)
        pending = uncommitted.with_suffix(".json")
        before = uncommitted.stat().st_ino, cp.runner.digest(uncommitted), cp.runner.digest(pending)
        with pytest.raises(ValueError, match="latest receipt"):
            cp.restore(folder, runtime, expected_receipt=before[-1])
        del state, previous
        torch.rand(7)
        recovered = cp.restore(folder, runtime, expected_receipt=receipt)
        cp.install_rng(recovered)
        assert _step(cp, learning, recovered) == expected
        new, pin = cp.publish(folder, recovered, _groups(cp, 6146), runtime, expected_previous=receipt)
        assert new == uncommitted and before == (new.stat().st_ino, cp.runner.digest(new), pin)
        assert cp.restore(folder, runtime, expected_receipt=pin).learner.version == 6146


def test_publisher_lock_does_not_survive_process_exit(monkeypatch, tmp_path):
    """Crash only the disposable lock holder and verify automatic OS release."""
    root = str(Path(__file__).resolve().parents[1])
    monkeypatch.syspath_prepend(root)
    from . import checkpoint as cp

    parent = cp.m._offline(tmp_path)
    script = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from schema16 import checkpoint as cp\n"
        "with cp._exclusive(Path(sys.argv[2])):\n"
        "    os._exit(47)\n"
    )
    run = subprocess.run(
        [sys.executable, "-B", "-c", script, root, str(parent)],
        check=False, timeout=90,
    )
    assert run.returncode == 47
    with cp._exclusive(parent):
        assert not (parent / cp.LATEST).exists()
    assert not (parent / ".s16-publication").exists()


def test_semantic_failures_with_rehashed_archive(monkeypatch):
    with _fixture(monkeypatch) as (cp, learning, runtime, m, folder):
        _step(cp, learning, m)
        groups = _groups(cp, 6145)
        path, pin = cp.publish(folder, m, groups, runtime)
        payload = torch.load(path, weights_only=True, map_location="cpu")
        ids = cp.m._names(m.learner)[0]
        slot = payload["optimizer"]["state"][ids[model.MODEL_NEW[0]]]
        slot["step"].add_(1)
        damaged = folder.parent / "wrong-step"
        proof = _corrupt(damaged, payload, cp)
        with pytest.raises(ValueError, match="parameter step"):
            cp.restore(damaged, runtime, expected_receipt=proof)
        slot["step"].sub_(1)
        before = slot["exp_avg_sq"].flatten()[0].clone()
        slot["exp_avg_sq"].flatten()[0] = -1
        damaged = folder.parent / "wrong-variance"
        proof = _corrupt(damaged, payload, cp)
        with pytest.raises(ValueError, match="second moment"):
            cp.restore(damaged, runtime, expected_receipt=proof)
        slot["exp_avg_sq"].flatten()[0] = before
        adam = payload["optimizer"]["param_groups"][0]
        saved = adam["eps"]
        adam["eps"] = 1e-8
        damaged = folder.parent / "wrong-epsilon"
        proof = _corrupt(damaged, payload, cp)
        with pytest.raises(ValueError, match="optimizer settings"):
            cp.restore(damaged, runtime, expected_receipt=proof)
        adam["eps"] = saved
        for track in ("ema", "ema5m"):
            copy = dict(payload)
            copy[track] = payload[track].copy()
            del copy[track][model.MODEL_NEW[0]]
            damaged = folder.parent / f"missing-{track}"
            proof = _corrupt(damaged, copy, cp)
            with pytest.raises(ValueError, match="Incomplete S16 .*EMA"):
                cp.restore(damaged, runtime, expected_receipt=proof)
        key = "protocol-practice.json"
        original_protocol = payload["protocols"][key]
        payload["protocols"][key] = payload["protocols"]["protocol.json"]
        payload["contract"]["protocols"][key] = hashlib.sha256(payload["protocols"][key]).hexdigest()
        damaged = folder.parent / "wrong-practice-protocol"
        proof = _corrupt(damaged, payload, cp)
        with pytest.raises(ValueError, match="practice protocol"):
            cp.restore(damaged, runtime, expected_receipt=proof)
        payload["protocols"][key] = original_protocol
        payload["contract"]["protocols"][key] = hashlib.sha256(original_protocol).hexdigest()
        original = payload["streams"]
        cursor = json.loads(original)
        # Re-seal the malformed inner stream and its outer envelope.
        base = cursor["0"]["base"]
        del base["practice"]["gap"]
        del base["sha256"]
        base["sha256"] = streams.digest(base)
        cursor["0"] = streams.wrap(base, None)
        payload["streams"] = json.dumps(cursor)
        damaged = folder.parent / "wrong-solver"
        proof = _corrupt(damaged, payload, cp)
        with pytest.raises(ValueError, match="solver marker"):
            cp.restore(damaged, runtime, expected_receipt=proof)
        for name, value in (("seed", "S14_TRAIN_141_0_1"), ("targeted", True)):
            cursor = json.loads(original)
            base = cursor["0"]["base"]
            assert base["active"] is None
            base["practice"]["gap"][name] = value
            del base["sha256"]
            base["sha256"] = streams.digest(base)
            cursor["0"] = streams.wrap(base, None)
            payload["streams"] = json.dumps(cursor)
            damaged = folder.parent / f"orphan-{name}"
            proof = _corrupt(damaged, payload, cp)
            with pytest.raises(ValueError, match="solver stream"):
                cp.restore(damaged, runtime, expected_receipt=proof)
        payload["streams"] = original
        bank = json.loads(payload["bank"])
        bank["generation"] -= 1
        payload["bank"] = json.dumps(bank)
        damaged = folder.parent / "wrong-bank"
        proof = _corrupt(damaged, payload, cp)
        with pytest.raises(ValueError, match="bank"):
            cp.restore(damaged, runtime, expected_receipt=proof)
        assert cp.restore(folder, runtime, expected_receipt=pin).learner.version == 6145


def test_clock_boundary_at_full_geometry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent))
    from . import checkpoint as cp
    with torch.random.fork_rng(devices=[]):
        learner, _ = cp.m._make(dict(effective_rows=4096, practice_lanes=6), extended=True)
        assert cp._clock(learner, 6144)["optimizer_steps"] == 258048
        assert cp._clock(learner, 6145)["optimizer_steps"] == 258072
        assert cp._clock(learner, 6208)["optimizer_steps"] == 259584
        assert cp._clock(learner, 6144)["lr"] == 0.0002
        assert cp._clock(learner, 6145)["lr"] == 0.00015
