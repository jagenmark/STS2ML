"""Regression cases for continuous Schema 14 training."""
import pytest

from schema14_main import block_sizes, recycle_due


def test_supervised_recycle_at_publication_only():
    assert not recycle_due(5504, 5520, 7 * 2**30)
    assert not recycle_due(5552, 5568, 7 * 2**30)
    assert not recycle_due(5504, 5568, 5.5 * 2**30 - 1)
    assert recycle_due(5504, 5568, 5.5 * 2**30)
    assert recycle_due(5504, 5760, 3 * 2**30)


def test_checkpoint_grid_on_resume():
    for start in (0, 4, 16, 48, 240, 256, 512):
        counts = list(block_sizes(start))
        assert start + sum(counts) == (start // 256 + 1) * 256
        assert all(0 < n <= 64 for n in counts)
    assert list(block_sizes(4))[0] == 60


def test_rendered_upgrade_uses_existing_vocabulary():
    from schema14_vocab import build_public_vocab
    from schema14_tensor import _encode
    vocab = build_public_vocab()
    def encode(name, **extra):
        return next(_encode([{"vars.randomcard": name, **extra}], vocab))
    assert encode("Sucker Punch+") == encode("Sucker Punch", upgrades=1)
    assert encode("Sucker Punch+2") == encode("Sucker Punch", upgrades=2)
    assert encode("Sucker Punch+") != encode("Sucker Punch")
    with pytest.raises(ValueError):
        encode("NOT A KNOWN TITLE+")
    names = ("Dingy Dagger", "Fine Dagger", "Pristine Dagger")
    assert len({tuple(encode(name)) for name in names}) == 3
    assert encode("Pristine Dagger+2") != encode("Pristine Dagger")


def test_stone_potion_label():
    from schema14_public import _variables
    from schema14_vocab import build_public_vocab
    from schema14_tensor import _encode
    vocab = build_public_vocab()
    def encode(label):
        return next(_encode([_variables({"vars": {"DrinkRandomPotion": label}})], vocab))
    assert encode("Swift Potion") == encode("SWIFT_POTION.title")
    with pytest.raises(ValueError):
        encode("unknown potion")


def test_relic_wax_prefix():
    from schema14_public import _variables
    from schema14_vocab import build_public_vocab
    from schema14_tensor import _encode
    vocab = build_public_vocab()

    def encode(field, label):
        return next(_encode([_variables({"vars": {field: label}})], vocab))

    assert encode("Relic", "TOY_BOX.waxRelicPrefix") == encode("Relic", "TOY_BOX.title")
    with pytest.raises(ValueError, match="Unknown frozen public feature"):
        encode("Relic", "TOY_BOX.unknown")
    for slot in ("Top", "Middle", "Bottom"):
        field = slot + "RelicOwned"
        assert encode(field, "TOY_BOX.waxRelicPrefix") == encode(field, "TOY_BOX.title")
        with pytest.raises(ValueError, match="Unknown frozen public feature"):
            encode(field, "TOY_BOX.unknown")
        with pytest.raises(ValueError, match="Unknown frozen public feature"):
            encode(slot + "RelicNew", "TOY_BOX.waxRelicPrefix")


def test_event_model_title():
    from schema14_public import _menu
    from schema14_vocab import build_public_vocab
    from schema14_tensor import _encode
    vocab = build_public_vocab()

    def encode(title):
        rows = []
        _menu({"decision": "event_choice", "options": [{"text_key": title}]},
              lambda role, row, index: rows.append(row))
        return next(_encode(rows, vocab))

    assert encode("MR_STRUGGLES.title") == next(_encode([{"initial_option": "MR_STRUGGLES"}], vocab))
    with pytest.raises(ValueError, match="Unknown frozen public feature"):
        encode("UNKNOWN_MODEL.title")


def test_replay_hides_work_without_advancing_past_cut():
    from schema14_workers import _interleaved
    order = []

    class Lane:
        def __init__(self, i):
            self.i = i

        def checkpoint(self):
            return self.i

        def pending_collection(self, count, *args, **kwargs):
            for n in range(count):
                if self.i == 0 and n in (0, 3, 21):
                    yield "restore"
                order.append((self.i, n))
                yield
            yield list(range(count))

    result = list(_interleaved({i: Lane(i) for i in range(3)}, 22, None, None, None))
    assert order.index((0, 0)) == 24
    assert len(order) == len(set(order)) == 66
    assert result == [(i, list(range(22)), i) for i in range(3)]


def test_interleaved_releases_a_consumed_lane_before_next_checkpoint():
    import weakref
    from schema14_workers import _interleaved

    refs = []

    class Rows(list):
        pass

    class Lane:
        def __init__(self, index):
            self.index = index

        def pending_collection(self, count, *args, **kwargs):
            yield
            rows = Rows([self.index])
            refs.append(weakref.ref(rows))
            yield rows

        def checkpoint(self):
            assert len(refs) == 3  # Every sibling outcome is final.
            assert all(ref() is None for ref in refs[:self.index])
            return self.index

    for i, rows, snapshot in _interleaved({i: Lane(i) for i in range(3)}, 1, None, None, None):
        assert rows == [i] and snapshot == i
        del rows
    assert all(ref() is None for ref in refs)


def test_phase_two_boundary_and_recovery():
    from types import SimpleNamespace
    from schema14_main import configure_stage, PHASE_TWO
    from schema14_training import Plan, ScratchTraining
    run = SimpleNamespace(plan=Plan(), stage=0, version=PHASE_TWO,
                          decisions=PHASE_TWO * 24576,
                          optimizer=SimpleNamespace(param_groups=[dict(lr=2e-4)]))
    run.advance_stage = lambda: ScratchTraining.advance_stage(run)
    assert configure_stage(run) == (49152, 1e-4, 24)
    assert configure_stage(run) == (49152, 1e-4, 24)
    assert list(block_sizes(PHASE_TWO))[:2] == [4, 28]
    run.version += 4
    run.decisions += 4 * 49152
    assert configure_stage(run) == (49152, 1e-4, 24)
    run.stage = 0
    with pytest.raises(ValueError):
        configure_stage(run)


def test_phase_three_boundary_and_recycle():
    from types import SimpleNamespace
    from schema14_main import configure_stage, PHASE_TWO, PHASE_THREE
    from schema14_training import Plan, ScratchTraining
    decisions = (PHASE_THREE + (PHASE_THREE - PHASE_TWO)) * 24576
    run = SimpleNamespace(plan=Plan(), stage=1, version=PHASE_THREE,
                          decisions=decisions,
                          optimizer=SimpleNamespace(param_groups=[dict(lr=1e-4)]))
    run.advance_stage = lambda: ScratchTraining.advance_stage(run)
    assert configure_stage(run) == (98304, 5e-5, 48)
    assert configure_stage(run) == (98304, 5e-5, 48)
    assert list(block_sizes(PHASE_THREE))[:2] == [4, 44]
    run.version += 4
    run.decisions += 4 * 98304
    assert configure_stage(run) == (98304, 5e-5, 48)
    assert not recycle_due(PHASE_THREE, PHASE_THREE + 112, 6.9 * 2**30)
    assert recycle_due(PHASE_THREE, PHASE_THREE + 112, 7.0 * 2**30)
    run.stage = 1
    with pytest.raises(ValueError):
        configure_stage(run)


def test_checkpoint_plan_tracks_only_published_mode_polish():
    from dataclasses import replace
    from schema14_main import checkpoint_plan, MODE_MANIFEST, MACRO_MANIFEST, PHASE_THREE_POLISH
    from schema14_training import Plan
    base = Plan(micro_rows=256)
    v = PHASE_THREE_POLISH
    assert checkpoint_plan(base, MODE_MANIFEST, v - 1) == base
    assert checkpoint_plan(base, MODE_MANIFEST, v) == base
    assert checkpoint_plan(base, MACRO_MANIFEST, v + 4) == base
    for version in (v + 1, v + 4, v + 96):
        assert checkpoint_plan(base, MODE_MANIFEST, version) == replace(
            base, effective_rows=8192, half_life=40_000_000)
    assert base == Plan(micro_rows=256)


def test_phase_three_polish_boundary_and_blocks():
    from types import SimpleNamespace
    from schema14_main import configure_stage, PHASE_TWO, PHASE_THREE, PHASE_THREE_POLISH
    from schema14_training import Plan, ScratchTraining
    decisions = (PHASE_THREE_POLISH + (PHASE_THREE_POLISH - PHASE_TWO)
                 + 2 * (PHASE_THREE_POLISH - PHASE_THREE)) * 24576
    run = SimpleNamespace(plan=Plan(), stage=2, version=PHASE_THREE_POLISH,
                          decisions=decisions,
                          optimizer=SimpleNamespace(param_groups=[dict(lr=5e-5)]))
    run.configure_polish = lambda **kw: ScratchTraining.configure_polish(run, **kw)
    assert configure_stage(run) == (98304, 5e-5, 24)
    assert run.plan.effective_rows == 8192
    assert run.plan.half_life == 40_000_000
    assert configure_stage(run) == (98304, 5e-5, 24)
    assert list(block_sizes(PHASE_THREE_POLISH))[:2] == [4, 28]
    run.version += 4
    run.decisions += 4 * 98304
    assert configure_stage(run) == (98304, 5e-5, 24)


@pytest.mark.parametrize("orphan", ["v4544.pt", "v4517.pt", "latest.tmp", "tmpabcdef01"])
def test_unpublished_files_block_restart_without_replacing(tmp_path, orphan):
    from schema14_main import check_publication
    with pytest.raises(FileNotFoundError):
        check_publication(tmp_path, 4516)
    for name in ("v4512.pt", "v4516.pt", "latest.json", "metrics-4516-example.jsonl"):
        (tmp_path / name).write_bytes(b"published")
    check_publication(tmp_path, 4516)
    (tmp_path / orphan).write_bytes(b"preserve")
    with pytest.raises(RuntimeError, match=orphan):
        check_publication(tmp_path, 4516)
    assert (tmp_path / orphan).read_bytes() == b"preserve"
    assert (tmp_path / "latest.json").read_bytes() == b"published"


def test_main_uses_verified_practice_and_cpu_bundles(monkeypatch):
    from pathlib import Path
    checked = []
    monkeypatch.setattr("schema14_cpu.check_bundle", checked.append)
    monkeypatch.setattr("schema14_save_bundle.verify", checked.append)
    import os
    from schema14_main import configure_practice, GROUP_CACHE, OVERLAP_NATIVE
    for name in ("PRACTICE", "RESTORE", "SELECTOR", "OPENINGS", "SAVE", "MICRO", "SINGLE", "CPU",
                 "OVERLAP_NATIVE", "GROUP_CACHE", "LOW_MEMORY"):
        monkeypatch.setenv("STS2_S14_" + name, "inherited-test-value")
    configure_practice()
    assert os.environ["STS2_S14_OPENINGS"] == "first-choice-v1"
    assert os.environ["STS2_S14_SELECTOR"] == "uncertainty-hp-v1"
    assert os.environ["STS2_S14_RESTORE"] == "1"
    assert os.environ["STS2_S14_PRACTICE"] == "ad-silent-51b6ccba-single-v1"
    assert os.environ["STS2_S14_SINGLE"] == "1"
    assert os.environ["STS2_S14_MICRO"] == "512"
    assert os.environ["STS2_S14_OVERLAP_NATIVE"] == str(int(OVERLAP_NATIVE))
    assert os.environ["STS2_S14_GROUP_CACHE"] == str(int(GROUP_CACHE))
    assert checked == [Path(os.environ["STS2_S14_CPU"]), Path(os.environ["STS2_S14_SAVE"])]
    assert [x.name for x in checked] == ["perf06-s14-20261216-opt4-mode", "perf06-map-sync1"]
    configure_practice(sequencing=True)
    assert checked[-1].name == "perf06-sequence-v1"
    assert checked[-1] == Path(os.environ["STS2_S14_SAVE"])
    assert os.environ["STS2_S14_LOW_MEMORY"] == "0"
    configure_practice(desktop=True)
    assert os.environ["STS2_S14_MICRO"] == "128"
    assert os.environ["STS2_S14_LOW_MEMORY"] == "1"
    assert os.environ["STS2_S14_OVERLAP_NATIVE"] == "0"


def test_desktop_save_grid():
    from schema14_main import block_sizes
    for start in (5664, 5680, 5684, 5696):
        sizes = list(block_sizes(start, desktop=True))
        assert max(sizes) == 16
        assert (start + sizes[0]) % 16 == 0
        assert sum(sizes) == sum(block_sizes(start))
    assert next(block_sizes(5680)) == 16
    assert next(block_sizes(5696)) == 64


def test_desktop_reclaims_idle_host_and_device_buffers():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from schema14_main import release_update_cache
    cuda = SimpleNamespace(memory_reserved=Mock(side_effect=[100, 25]), empty_cache=Mock(),
                           memory=SimpleNamespace(host_memory_stats=Mock(side_effect=[
                               {"allocated_bytes.current": 60}, {"allocated_bytes.current": 40}])))
    host = SimpleNamespace(empty_host_cache=Mock())
    stats = release_update_cache(SimpleNamespace(cuda=cuda, accelerator=host), desktop=True)
    assert stats["desktop_released_bytes"] == 75
    assert stats["desktop_host_released_bytes"] == 20
    assert stats["pinned_host"] == dict(allocated_before=60, allocated_after=40,
                                        active_after=None, allocated_peak=None)
    cuda.empty_cache.assert_called_once()
    host.empty_host_cache.assert_called_once()


def test_full_releases_regrown_cache_before_next_collection_guard():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from schema14_main import release_update_cache
    cuda = SimpleNamespace(memory_reserved=Mock(side_effect=[9 << 30, 1 << 30]), empty_cache=Mock())
    stats = release_update_cache(SimpleNamespace(cuda=cuda), desktop=False)
    assert stats["full_released_bytes"] == 8 << 30
    assert "pinned_host" not in stats
    assert stats["desktop_low_memory"] is False
    cuda.empty_cache.assert_called_once()


def test_forecast_activation_and_first_publication(tmp_path):
    from types import SimpleNamespace
    import json
    from schema14_main import MODE_MANIFEST, SEQUENCE_MANIFEST, sequence_start, publication_count
    assert sequence_start(tmp_path, MODE_MANIFEST, 30000) is None
    obj = dict(version=30000, manifest=SEQUENCE_MANIFEST)
    (tmp_path / "sequence-start.json").write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        sequence_start(tmp_path, SEQUENCE_MANIFEST, 29984)
    transition = sequence_start(tmp_path, SEQUENCE_MANIFEST, 30000)
    run = SimpleNamespace(version=30000, aux234=False)
    assert publication_count(run, None) == 16
    with pytest.raises(ValueError):
        publication_count(run, transition)
    run.aux234 = True
    run.aux = SimpleNamespace(enabled=(2, 3, 4), controller=SimpleNamespace(microbatches=0))
    assert publication_count(run, transition) == 4
    run.version += 4
    with pytest.raises(ValueError):
        publication_count(run, transition)
    run.aux.controller.microbatches = 4 * 384
    assert publication_count(run, transition) == 12
    run.version += 12
    assert publication_count(run, transition) == 64


def test_curse_boundary_preserves_forecast_sampler(tmp_path):
    import json
    from types import SimpleNamespace
    from schema14_main import CURSE_MANIFEST, SEQUENCE_MANIFEST, curse_start, sequence_start, publication_count
    (tmp_path / "sequence-start.json").write_text(json.dumps(dict(version=29488, manifest=SEQUENCE_MANIFEST)))
    (tmp_path / "curse-start.json").write_text(json.dumps(dict(version=30000, manifest=CURSE_MANIFEST, terms=25827)))
    transition = sequence_start(tmp_path, CURSE_MANIFEST, 30000)
    assert transition == 29488
    curse = curse_start(tmp_path, CURSE_MANIFEST, 30000, transition)
    assert curse == 30000
    with pytest.raises(ValueError):
        curse_start(tmp_path, CURSE_MANIFEST, 29984, transition)
    run = SimpleNamespace(version=30000, aux234=True,
                          aux=SimpleNamespace(enabled=(2, 3, 4), controller=SimpleNamespace(microbatches=0)))
    with pytest.raises(ValueError, match="sampler"):
        publication_count(run, transition, curse=curse)
    run.aux.controller.microbatches = 1234
    assert publication_count(run, transition, curse=curse) == 4
    run.version += 4
    assert publication_count(run, transition, curse=curse) == 12
