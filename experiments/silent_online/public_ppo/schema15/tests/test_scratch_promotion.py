"""CPU contracts for the SCRATCH-01 production port. Never write into a source run."""

from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from .. import mix, overlap_runner as runner, s15_main
from ..live import Segment, scratch_protocol
from ..manifest import manifest_hash
from ..normuon import Hybrid
from ..overlap_collect import ForestBlock, FreshBank
from ..packed_batch import collate
from ..packed_learner import Learner, ScratchLearner, target_pass
from ..packed_model import PackedSchema15Model
from .fixtures import event, fight, view

SHAPE = runner.SHAPES[1]
SCRATCH = runner.bundle.ROOT / "s15-scratch01-20261225/online/train"
LEGACY = runner.LIVE / "train"
MANIFEST = "0ac4a4e323fd5c1890c65614dc146034682c2ff985ef413a674a9f1d585d8cda"
SCRATCH_SHA = "6eebb51a82db73cf8c1b770368921a609e4d5fb780571340bb680e5dcf5cc5ba"
LEGACY_SHA = "cf23a804c385736800f477c867f69af63ba56707824b6b33a6d5c04492f510a5"


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    for name in ("BANK", "HUMAN", "GAP", "GROUP_CACHE", "NATIVE_BF16"):
        monkeypatch.delenv(f"STS2_S14_{name}", raising=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(515)
        yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("effective,steps", [(4096, 48), (8192, 24)])
def test_fine_epochs(effective, steps):
    count = runner.PER_LANE
    macro = np.random.default_rng(1).random(24 * count) < 0.13
    micros = np.concatenate([plan for _, plan in mix.row_plan(count, 512, macro)])
    assert micros.shape == (192, 512)
    for micro in micros:
        assert len(np.unique(micro // count)) == 3
        assert np.all(np.diff(np.sort(micro).reshape(-1, 8), axis=1) == 1)
        assert not np.any(np.diff(macro[micro].astype(int)) < 0)
    schedule = list(mix.epochs(len(micros), 512, effective))
    assert len(schedule) == steps
    assert schedule == list(mix.epochs(len(micros), 512, effective))
    for epoch in np.array_split(schedule, 2):
        np.testing.assert_array_equal(np.sort(micros[epoch].ravel()), np.arange(24 * count))
        for step in epoch:
            assert micros[step].size == effective
            np.testing.assert_array_equal(np.unique(micros[step] // count), np.arange(24))
            np.testing.assert_array_equal(np.bincount(step // 24), np.full(8, effective // 4096))


def test_target_pass_before_and_after_mix(monkeypatch):
    # Exercise every lane and the actual forest/sidecar transfer with smaller CPU blocks.
    monkeypatch.setattr(mix, "MICRO", 32)
    count = 64
    batch = runner.Rollout(512, count)
    batch.pop = batch.blocks.pop
    learner = ScratchLearner(PackedSchema15Model(SHAPE))
    combat, macro = view(fight(), calculate=True), view(event())
    expected, boots = [], []
    for lane in range(24):
        rows = [macro if (lane + j) % 3 == 0 else combat for j in range(count)]
        choices = torch.tensor([j % len(row.menu) for j, row in enumerate(rows)])
        cut = macro if lane % 5 == 0 else None
        private = np.ones((2, count + int(cut is not None), 1 + lane % 3), np.int16)
        private[0, :, 0] = lane + 1
        aux = np.zeros((count, 12), np.float32)
        aux[:, 0] = lane * count + np.arange(count)
        batch.lanes[lane] = dict(
            macro=np.array([r.macro for r in rows]),
            choice=choices.numpy(),
            aux=aux,
            private=private,
            cut=cut,
        )
        batch.blocks[lane, 0] = ForestBlock(rows)
        priv = tuple(torch.from_numpy(x).long() for x in private)
        ref = collate(rows, choices=choices, private=tuple(x[:count] for x in priv))
        expected.append(target_pass(learner.model, ref))
        if cut:
            boot = collate([cut], private=tuple(x[-1:] for x in priv))
            boots.append(target_pass(learner.model, boot))
    training, perm, predictions, domains = mix.stage(
        batch, learner, SimpleNamespace(check=lambda: None), "cpu"
    )
    torch.testing.assert_close(predictions, torch.cat(expected + boots), atol=3e-6, rtol=1e-5)
    np.testing.assert_array_equal(domains.numpy(), np.r_[batch.join("macro"), [True] * len(boots)])
    labels = torch.arange(len(perm))[:, None]
    for b in mix.attach(training, labels, perm):
        assert torch.equal(b.targets[:, 0], b.aux[:, 0])
        assert torch.equal(b.targets[:, 0] // count + 1, b.private[0][:, 0])


def make(scratch=True, lanes=0, effective=4096):
    model = PackedSchema15Model(SHAPE, bf16=True)
    learner = (
        ScratchLearner(model, practice_lanes=lanes, effective_rows=effective)
        if scratch
        else Learner(model, seed=9, optimizer="normuon", kickstart=True, temperature=0.5)
    )
    ema = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("aux_heads.")}
    return learner, ema


@pytest.mark.parametrize("version,rate,next_rate", [
    (3071, 2e-4, 2e-4),
    (3072, 2e-4, 1.5e-4),
    (3073, 1.5e-4, 1.5e-4),
    (3136, 1.5e-4, 1.5e-4),
    (4607, 1.5e-4, 1.5e-4),
    (4608, 1.5e-4, 2e-4),
    (4609, 2e-4, 2e-4),
    (4672, 2e-4, 2e-4),
    (6143, 2e-4, 2e-4),
    (6144, 2e-4, 1.5e-4),
    (6145, 1.5e-4, 1.5e-4),
    (6208, 1.5e-4, 1.5e-4),
    (7167, 1.5e-4, 1.5e-4),
    (7168, 1.5e-4, 1.25e-4),
    (7169, 1.25e-4, 1.25e-4),
    (7232, 1.25e-4, 1.25e-4),
])
def test_scratch_lr_boundary(version, rate, next_rate, monkeypatch):
    learner, _ = make(lanes=6)
    learner.controller.completed = version
    monkeypatch.setattr(learner.controller, "state_dict", lambda: dict(
        completed=version, controller=dict(microbatches=version * 384)
    ))
    expected = min(version, 4608) * 48 + max(version - 4608, 0) * 24
    for p in learner.model.parameters():
        learner.optimizer.state[p]["step"] = expected
    for group in learner.optimizer.param_groups:
        group["lr"] = rate
    clock = runner.clocks(learner, 512)
    assert clock["optimizer_steps"] == expected
    geometry = runner.scratch_geometry(learner, version, 6)
    assert geometry["effective_rows"] == (8192 if version > 4608 else 4096)
    if version > 4608:
        assert geometry["initial_rows"] == 4096 and geometry["switch_after"] == 4608
        learner.optimizer.state[p]["step"] = version * 24
        with pytest.raises(ValueError, match="scratch clock"):
            runner.clocks(learner, 512)
        learner.optimizer.state[p]["step"] = expected
    schedule = list(mix.epochs(192, version, learner.rows_for_update(version + 1)))
    assert len(schedule) == (24 if version >= 4608 else 48)
    assert sorted(i for step in schedule for i in step) == sorted(list(range(192)) * 2)
    assert clock["lr"] == clock["normuon_lr"] == rate
    learner.optimizer.param_groups[1]["lr"] = 1e-5
    with pytest.raises(ValueError, match="scratch clock"):
        runner.clocks(learner, 512)
    learner.optimizer.param_groups[1]["lr"] = rate
    learner.begin_update()
    assert [g["lr"] for g in learner.optimizer.param_groups] == [next_rate, next_rate]


def verified_restore(folder, sha, lanes):
    if not (folder / "v512.pt").is_file():
        pytest.skip("Optional private v512 checkpoint unavailable")
    if folder == LEGACY and runner.digest(folder / "v512.pt") == SCRATCH_SHA:
        pytest.skip("Legacy main has been archived")
    runner.configure_curriculum(lanes)
    assert manifest_hash() == MANIFEST
    assert runner.digest(folder / "v512.pt") == sha
    payload = torch.load(folder / "v512.pt", map_location="cpu", weights_only=True)
    learner, ema = make(folder == SCRATCH, lanes)
    bank, streams, proof = runner.restore(folder, SHAPE, 512, learner, ema)
    assert type(learner.optimizer) is Hybrid
    assert learner.version == bank.generation == 512
    assert proof["clock"] == payload["contract"]["clock"]
    assert torch.equal(torch.get_rng_state(), payload["rng"])
    assert proof["hashes"] == payload["contract"]["hashes"]
    for key, value in runner.components(learner, ema).items():
        assert runner.state_fingerprint(payload[key]) == runner.state_fingerprint(value)
    assert len(streams) == 24
    assert streams == {int(k): v for k, v in json.loads(payload["streams"]).items()}
    wire = json.dumps(streams, separators=(",", ":")).encode()
    assert hashlib.sha256(wire).hexdigest() == (
        "db3006b183790665ac733a3f5d2cc9243d7d4c4f188001a3a6263749ac31c917"
        if folder == SCRATCH
        else "846e0a096be7b515fff128359030e10f54d698f008d0489c5f232ab2954e2058"
    )
    return learner, ema, bank, streams, proof["clock"]


def test_scratch_v512_and_one_synthetic_update(tmp_path):
    learner, ema, bank, streams, clock = verified_restore(SCRATCH, SCRATCH_SHA, 0)
    assert clock == dict(
        version=512,
        policy_updates=512,
        warmups=0,
        optimizer_steps=24576,
        lr=2e-4,
        normuon_lr=2e-4,
        aux_ramp=1,
    )
    assert not learner.kickstart and isinstance(bank, FreshBank)
    protocol = (SCRATCH / "protocol.json").read_bytes()
    assert json.loads(protocol) == scratch_protocol(4096, 0)
    (tmp_path / "protocol.json").write_bytes(protocol)
    b = collate(
        [view(fight(), calculate=True), view(event())],
        private=(torch.ones(2, 3, dtype=torch.long),) * 2,
        aux=torch.stack([torch.ones(12), torch.zeros(12)]),
    )
    logp = target_pass(learner.model, b)[:, 0]
    z = torch.zeros(2)
    b = replace(b, targets=torch.stack((logp, torch.ones(2), z, z, logp, z), 1))
    key = "actor.cls"
    before = [ema[key].clone(), learner.ema5m[key].clone()]
    learner.begin_update()
    for _ in range(48):
        assert [group["lr"] for group in learner.optimizer.param_groups] == [2e-4, 2e-4]
        learner.step([b] * 8)
    assert learner.end_update()["aux_microbatches"] == 384
    state = learner.model.state_dict()
    runner.update_ema(ema, state, runner.ROWS, learner.ema5m)
    for old, new, half in zip(before, [ema[key], learner.ema5m[key]], [40_000_000, 5_000_000]):
        assert torch.equal(new, old.lerp(state[key], 1 - 0.5 ** (runner.ROWS / half)))
    bank.finish({i: dict(used=[], new=[], results=[]) for i in range(8)}, {})
    groups = SimpleNamespace(bank=bank, streams=streams)
    saved = runner.publish(tmp_path, SHAPE, 512, learner, ema, groups)
    other, shadow = make()
    fresh, replayed, proof = runner.restore(tmp_path, SHAPE, 512, other, shadow)
    assert fresh.checkpoint() == bank.checkpoint() and replayed == streams
    assert proof["clock"]["optimizer_steps"] == 24624 and other.version == 513
    assert proof["hashes"] == saved["contract"]["hashes"]
    assert runner.state_fingerprint(runner.components(other, shadow)) == runner.state_fingerprint(
        runner.components(learner, ema)
    )
    assert (SCRATCH / "protocol.json").read_bytes() == protocol
    with pytest.raises(ValueError, match="geometry|clock"):
        runner.restore(tmp_path, SHAPE, 512, *make(effective=8192))


def test_legacy_v512():
    learner, _, _, _, clock = verified_restore(LEGACY, LEGACY_SHA, 6)
    assert learner.kickstart and clock["warmups"] == 2
    assert clock["optimizer_steps"] == 12288 and clock["lr"] == 5e-5


def test_enable_practice_preserves_source_streams(tmp_path):
    _, _, bank, streams, _ = verified_restore(SCRATCH, SCRATCH_SHA, 6)
    assert bank.checkpoint()["gap"] == "gap-v10"
    assert bank.checkpoint()["entries"] == [] and set(bank.plan()) == set(range(6))
    assert not any("practice" in row for row in streams.values())
    (tmp_path / "train").mkdir()
    path = tmp_path / "train/protocol.json"
    original = (SCRATCH / "protocol.json").read_bytes()
    path.write_bytes(original)
    segment = Segment(
        tmp_path, 512, "normuon", 2e-4, shuffle_chunk=8, effective_rows=4096, practice_lanes=6
    )
    segment.close("stop")
    assert path.read_bytes() == original
    assert json.loads((path.parent / "protocol-practice.json").read_bytes()) == scratch_protocol(
        4096, 6
    )


@pytest.mark.parametrize("lanes", [0, 6])
def test_scratch_protocol_cli_and_archive(lanes, tmp_path, monkeypatch):
    from .. import kickstart

    runner.configure_curriculum(6)
    runner.configure_curriculum(lanes)
    assert [os.getenv("STS2_S14_" + name) for name in ("BANK", "HUMAN", "GAP")] == (
        ["silent-mix-v2", "human-mix-v3", "gap-v10"] if lanes else [None] * 3
    )
    journal = Segment(
        tmp_path, 0, "normuon", 2e-4, shuffle_chunk=8, effective_rows=4096, practice_lanes=lanes
    )
    assert json.loads((journal.train / "protocol.json").read_bytes()) == scratch_protocol(
        4096, lanes
    )
    from schema14_curriculum import Bank

    learner, ema = make(lanes=lanes)
    bank = Bank(None, 0) if lanes else FreshBank(None, 0)
    saved = runner.publish(
        journal.train, SHAPE, 512, learner, ema, SimpleNamespace(bank=bank, streams={})
    )
    restored, streams, proof = runner.restore(journal.train, SHAPE, 512, *make(lanes=lanes))
    assert proof["clock"]["optimizer_steps"] == 0 and not streams
    assert proof["hashes"] == saved["contract"]["hashes"]
    assert restored.checkpoint() == bank.checkpoint()
    if lanes:
        with pytest.raises(ValueError, match="discard"):
            runner.restore(journal.train, SHAPE, 512, *make(lanes=0))
    for version in (63, 64, 65):
        runner.archive_live_ema(journal, version, {"x": torch.tensor(1)}, {"x": torch.tensor(2)})
    (archive,) = journal.train.glob("ema/*/*.pt")
    saved = torch.load(archive, weights_only=True)
    assert saved["version"] == 64 and saved["ema"]["x"] == 1 and saved["ema5m"]["x"] == 2
    journal.close("stop")
    monkeypatch.setattr(kickstart, "LIVE", tmp_path)
    monkeypatch.setattr(s15_main, "exclusive", nullcontext)
    monkeypatch.setattr(s15_main, "restart_gate", lambda: [])
    calls = []
    monkeypatch.setattr(s15_main, "run", lambda *a, **kw: calls.append((a, kw)))
    args = [
        "s15_main",
        "--live",
        str(tmp_path),
        "--mode",
        "scratch",
        "--practice-lanes",
        str(lanes),
    ]
    for extra in ([], ["--resume"]):
        monkeypatch.setattr(sys, "argv", args + extra)
        s15_main.main()
        a, kw = calls[-1]
        assert a[-1] == bool(extra) and kw["init_from_student"] is None
        assert (kw["optimizer"], kw["normuon_lr"], kw["temperature"]) == ("normuon", 2e-4, 1)
        assert (kw["shuffle_chunk"], kw["effective_rows"], kw["practice_lanes"]) == (8, 4096, lanes)


def test_scratch_supervisor_initial_milestone(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[5] / "scripts"))
    import schema15_live_supervisor as sup

    assert [sup.next_milestone(v, "scratch") for v in (0, 512, 768, 1024, 1536)] == [
        512,
        768,
        1024,
        1536,
        2048,
    ]
    assert sup.next_milestone(512) == 896
    train = tmp_path / "train"
    train.mkdir()
    monkeypatch.setattr(sup, "LIVE", tmp_path)
    monkeypatch.setattr(sup, "TRAIN", train)
    monkeypatch.setattr(sup, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(sup, "free_disk_gib", lambda: 25)
    runner.write_json(train / "protocol.json", scratch_protocol(4096, 0))
    runner.write_json(train / "latest.json", dict(version=512))
    runner.write_json(train / "v512.json", dict(sha256=SCRATCH_SHA))
    (train / "v512.pt").touch()
    commands = []

    def launch(cmd, **kwargs):
        commands.append(cmd)
        if cmd[0] == str(sup.CPU):
            runner.write_json(
                tmp_path / "eval-v512.json",
                dict(
                    version=512,
                    checkpoint=SCRATCH_SHA,
                    seeds=list(range(192)),
                    summary={key: dict(n=192, wins=i) for i, key in enumerate(sup.SCRATCH_KEYS)},
                ),
            )
        else:
            (tmp_path / "STOP").touch()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sup.subprocess, "run", launch)
    monkeypatch.setattr(sys, "argv", ["supervisor", "--mode", "scratch", "--practice-lanes", "6"])
    sup.main()
    evaluate, train_cmd = commands
    assert evaluate[-1] == "512" and (train / "v512.pin").exists()
    assert train_cmd[-4:] == ["--effective-rows", "4096", "--practice-lanes", "6"]
    assert train_cmd[train_cmd.index("--updates") + 1] == "256"
    state = json.loads(sup.STATE_PATH.read_bytes())
    assert state["best_ema5m"]["wins"] == 1
    assert state["milestones"]["v512"]["ema_wins"] == 2


def test_scratch_panel_resume_and_dashboard(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[5] / "scripts"))
    import schema15_scratch_eval as ev

    train = tmp_path / "train"
    train.mkdir()
    ck = train / "v512.pt"
    ck.write_bytes(b"synthetic panel")
    meta = ck.with_suffix(".json")
    runner.write_json(meta, dict(sha256=runner.digest(ck)))
    runner.write_json(train / "latest.json", dict(version=512, receipt=runner.digest(meta)))
    monkeypatch.setattr(ev, "LIVE", tmp_path)
    monkeypatch.setattr(ev, "guard", lambda: None)
    monkeypatch.setattr(ev, "verify_native_parity", lambda shape: None)
    monkeypatch.setattr(ev.panel, "extract_actor_blob", lambda path, key: key)
    monkeypatch.setattr(ev, "paired_stats", lambda a, b: dict(n=len(a), wins_a=sum(a)))
    monkeypatch.setattr(
        ev, "summarize", lambda rows: dict(n=len(rows), wins=sum(g["won"] for g in rows))
    )
    seeds = [f"S15_BLOCK1_{i:07d}" for i in range(192)]
    monkeypatch.setattr(ev, "block1", lambda: seeds)
    sizes = []

    def games(fn, jobs):
        sizes.append(len(jobs))
        for seed, i, key in jobs:
            yield dict(
                seed=seed, won=i < ev.KEYS.index(key), capped=False, steps=1, routed={"0": 1}
            )

    pool = SimpleNamespace(map=games)
    monkeypatch.setattr(ev, "ProcessPoolExecutor", lambda *args, **kw: nullcontext(pool))
    ev.evaluate(512, 6)
    dashboard = json.loads((tmp_path / "eval_v512_192.json").read_bytes())
    for i, key in enumerate(ev.KEYS):
        assert [g["seed"] for g in dashboard[key]] == seeds
        assert dashboard[f"summary_{key}"] == dict(n=192, wins=i, caps=0)
    # A missing receipt is re-evaluated. A mismatched receipt must stop the panel.
    path = tmp_path / "paired-v512/block1-ema5m-020.json"
    path.unlink()
    ev.evaluate(512, 6)
    assert sizes == [576, 1]
    row = json.loads(path.read_bytes())
    runner.write_json(path, dict(row, checkpoint="wrong"))
    with pytest.raises(ValueError, match="Stale game"):
        ev.evaluate(512, 6)


def test_supervisor_prunes_old_unpinned_checkpoints(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[5] / "scripts"))
    import schema15_live_supervisor as sup

    train = tmp_path / "train"
    ema_dir = train / "ema" / "0000"
    ema_dir.mkdir(parents=True)
    ema_file = ema_dir / "v64.pt"
    ema_file.write_bytes(b"ema-archive")
    versions = [0, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704]
    for v in versions:
        (train / f"v{v}.pt").write_bytes(b"x" * 1024)
        (train / f"v{v}.json").write_text("{}", encoding="utf-8")
    for pinned in (0, 256, 512):
        (train / f"v{pinned}.pin").touch()
    (train / "latest.json").write_text(json.dumps({"version": 704}), encoding="utf-8")
    state = {"best_ema": {"version": 128, "wins": 10}, "milestones": {"v512": {}}}

    removed, freed_gib = sup.prune_unpinned_checkpoints(train, state, keep_unpinned=4)
    assert removed == 3 and freed_gib > 0
    remaining = sorted(int(p.stem[1:]) for p in train.glob("v*.pt"))
    # Keeps pinned (0, 256, 512), best_ema ref (128), latest (704), and 4 newest unpinned (384, 448, 576, 640).
    assert remaining == [0, 128, 256, 384, 448, 512, 576, 640, 704]
    for deleted in (64, 192, 320):
        assert not (train / f"v{deleted}.json").exists()
    assert ema_file.read_bytes() == b"ema-archive"


def test_gapv10_compatible_sources_transition():
    current = runner.training_sources()
    assert runner.compatible_sources({"scratch": {}, "training_sources": current}, "r", True)
    assert runner.compatible_sources(
        {"scratch": {}, "training_sources": {**current, **runner.PRE_GAPV10_SOURCES}}, "r", True
    )
    assert runner.compatible_sources(
        {"scratch": {}, "training_sources": {**current, **runner.PRE_GAPV9_SOURCES}}, "r", True
    )
    assert not runner.compatible_sources(
        {"scratch": {}, "training_sources": {**current, "live.py": "0" * 64}}, "r", True
    )
    assert not runner.compatible_sources(
        {"training_sources": {**current, **runner.PRE_GAPV10_SOURCES}}, "r", False
    )
