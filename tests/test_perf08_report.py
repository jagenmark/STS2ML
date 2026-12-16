"""Audit only synthetic journals and counters. No processes, weights or host."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import perf08_report as report


def sample(stamp, *, pid=123, vals=(2, 1, 3), other=5, latest=12160):
    g = report.GIB
    resident = sum(vals)
    return dict(timestamp=stamp, mode="full", pid=pid, latest=latest,
                train=[33 if pid else 0, resident*g, (resident+bool(pid))*g],
                learner=[1, vals[0]*g, (vals[0]+1)*g], workers=[8, vals[1]*g, vals[1]*g],
                hosts=[24, vals[2]*g, vals[2]*g], apps=[0, 0, 0], game=False,
                available=(24-resident-other)*g, commit_free=(38-resident-other-bool(pid))*g,
                all_private=[130, (resident+other)*g, (resident+other+bool(pid))*g])


def mock_row(n):
    return dict(report.REQUIRED, version=n, manifest="approved", mode="full", memory_mode="full",
                behavior_version=n-1, active_groups=8, native_overlap=True, group_cache=True,
                practice_lanes=6, practice_bank="silent-mix-v2", human_mix="human-mix-v2",
                serial_collection=False, desktop_low_memory=False, actor_backend="native",
                update_seconds=9, collection_seconds=12, free={"ram": 6, "commit": 15, "disk": 30},
                min_headroom_gib=dict(ram=5.8, commit=14.9),
                timestamp=100+12*(n-12160), decisions=n*report.ROWS)


class TestReport(unittest.TestCase):
    def test_learner_windows_compare_same_ages_and_keep_counters_separate(self):
        gib = report.GIB
        rows = [dict(mock_row(12159+i), memory_mode=mode,
                     residency=dict(age=i, private_before=c*gib, resident_before=i*gib//4),
                     pinned_host={"allocated_peak": i}, gpu_allocated_bytes=gib//2,
                     gpu_reserved_bytes=i*gib, transport_bytes=i*2**20)
                for i, (mode, c) in enumerate(zip(("full", "eval", "eval", "full"), (3, 5, 6, 4)), 1)]
        first, second = report.learner_windows(rows, [1, 3, 4])
        self.assertEqual(first, dict(ages=[2, 3], schedule="eval",
                                     learner_commit_at_end_gib=6, learner_commit_change_gib=3,
                                     post_cache_device_live_median_gib=.5,
                                     post_cache_device_reserved_median_gib=2.5,
                                     host_allocator_peak_bytes=3, private_ws_max_before_gib=.75,
                                     transport_median_mib=2.5))
        self.assertEqual(second["ages"], [4, 4])
        self.assertEqual(second["learner_commit_change_gib"], -2)
        for ages in ([], [1], [1, 1], [2, 1], [1, 5], [0, 3], [True, 3], [1, 4]):
            with self.assertRaises(ValueError):
                report.learner_windows(rows, ages)
        for damaged in (dict(segment_residency={}), dict(residency={}), dict(pinned_host=None),
                        dict(residency=[]), dict(pinned_host={}), dict(residency={"error": "failed"}),
                        dict(version=0), dict(gpu_reserved_bytes=1), dict(transport_bytes=-1),
                        dict(residency=dict(rows[1]["residency"], age=3))):
            bad = [rows[0], dict(rows[1], **damaged), *rows[2:]]
            with self.assertRaises(ValueError):
                report.learner_windows(bad, [1, 3, 4])

    def test_trim_history_follows_full_reduced_and_restore_ages(self):
        def stats(age, *, due=False, previous=None):
            item = dict(age=age, resident_before=3 * report.GIB // 2, seconds=.1)
            if due:
                item["trimmed"] = True
            if previous is not None:
                item["previous_trim_age"] = previous
            return item

        rows = []
        prior = 0
        starts = {12160, 12160 + 32}
        for age in range(1, 49):
            mode = {4: "eval", 8: "pressure"}.get(age, "full")
            row = dict(mock_row(12159 + age), memory_mode=mode)
            if row["version"] in starts:
                row["segment_residency"] = stats(0, due=True)
                prior = age - 1
            due = age in (1, 4, 8, 28, 48)
            row["residency"] = stats(age, due=due, previous=prior if mode == "full" else None)
            if age == 24:
                row["residency"]["resident_before"] -= 1
            if due:
                prior = age
            rows.append(row)
        history = report.trim_history(rows, starts, "interval")
        self.assertEqual(history, dict(rule="interval", rows=48, restores=[0, 32],
                                       full=[1, 28, 48], reduced=[4, 8], max_before_gib=1.5))
        for i, patch_values in ((23, {"trimmed": True}), (27, {"trimmed": False}),
                                (28, {"previous_trim_age": 8}), (31, {"age": 31}),
                                (32, {"previous_trim_age": 28}), (3, {"error": "OSError"})):
            altered = rows.copy()
            altered[i] = dict(rows[i], residency=dict(rows[i]["residency"], **patch_values))
            with self.assertRaises(ValueError):
                report.trim_history(altered, starts, "interval")
        with self.assertRaises(ValueError):
            report.trim_history(rows, {12160}, "interval")
        with self.assertRaises(ValueError):
            report.trim_history(rows, starts, "grid")
        with self.assertRaises(ValueError):
            report.trim_history(rows[1:], starts, "interval")

    def test_trim_history_distinguishes_the_original_grid_from_the_trial(self):
        rows = []
        for age in range(1, 21):
            mem = dict(age=age, resident_before=2 * report.GIB, seconds=0)
            if age in (1, 16):
                mem["trimmed"] = True
            rows.append(dict(mock_row(12159 + age), residency=mem))
        rows[0]["segment_residency"] = dict(age=0, resident_before=report.GIB // 2 - 1, seconds=0)
        self.assertEqual(report.trim_history(rows, {12160}, "grid")["full"], [1, 16])
        with self.assertRaises(ValueError):
            report.trim_history(rows, {12160}, "interval")
        rows[-1]["residency"]["trimmed"] = True
        with self.assertRaises(ValueError):
            report.trim_history(rows, {12160}, "grid")

    def test_timing_separates_overlapping_work_and_includes_save_and_relaunch(self):
        rows = [dict(mock_row(12160+i), learner_start=20+12*i, learner_end=29+12*i)
                for i in range(4)]
        rows[-1]["timestamp"] += 9
        out = dict(first=12161, last=12164, mode="full", schedule={"full":4},
                   saves=[12163, 12164], rotation_seconds=80)
        t = report.rotation_timing(out, rows, 71)
        self.assertEqual((t["pre_collection_s"], t["first_collection_s"], t["first_update_s"]),
                         (8, 12, 9))
        self.assertEqual(t["ordinary_intervals"], 2)
        self.assertEqual(t["ordinary_s"], 24)
        self.assertEqual(t["after_save_intervals_s"], [21])
        self.assertEqual(t["final_to_launch_s"], 6)
        self.assertEqual(t["total_collection_s"], 48)
        self.assertEqual(t["total_update_s"], 36)
        self.assertEqual(t["outside_collection_s"], 32)
        self.assertEqual(t["collection_only_dps"], 4096)
        self.assertEqual(t["minimum_collection_cut_pct"], 8.98)
        for bad in (dict(out, mode="desktop"), dict(out, schedule={"full":3, "eval":1}),
                    dict(out, saves=[12163]), dict(out, rotation_seconds=74)):
            with self.assertRaises(ValueError):
                report.rotation_timing(bad, rows, 71)
        del out["rotation_seconds"]
        with self.assertRaises(ValueError):
            report.rotation_timing(out, rows, 71)

    def test_phase_attribution_accounts_for_every_sample_and_actual_pointer(self):
        rows = [dict(mock_row(12160+i), learner_start=20+12*i, learner_end=29+12*i)
                for i in range(3)]
        # With clock offset 71 the first collection starts at 79, the first
        # update at 91, then the second ends at 112 and is saved at 113.
        journal = [sample(t, latest=12162 if t >= 113 else 12160)
                   for t in (73, 79, 91, 101, 105, 112, 112.6, 113, 114, 118, 124)]
        journal[6] = sample(112.6, vals=(2, 4, 3))
        journal[7] = sample(113, vals=(4, 1, 3), latest=12162)
        out = report.phase_peaks(journal, rows, [12162, 12176], 71)
        self.assertEqual(out["pre_collection_s"], 8)
        self.assertEqual(out["publications"], [12162])
        parts = out["intervals"]
        self.assertEqual({k:v["samples"] for k, v in parts.items()},
                         dict(before_collection=1, first_collection=1, prefetch_update=3,
                              between_updates=2, draining_update=2, publication=2))
        self.assertEqual(parts["publication"]["peak_age"], 2)
        self.assertEqual(parts["publication"]["private_ws_gib"], 9)
        self.assertEqual(parts["publication"]["private_commit_gib"], 10)
        self.assertEqual(parts["publication"]["ws_roles_at_peak_gib"],
                         dict(learner=2, workers=4, hosts=3))
        self.assertNotIn("adjusted_ram_drop_gib", parts["publication"])
        baseline = [("available", 1, "ram", 19*report.GIB, 5*report.GIB)]
        journal[7] = sample(113, vals=(4, 1, 3), other=8, latest=12162)
        adjusted = report.phase_peaks(journal, rows, [12162], 71, baseline)["intervals"]
        self.assertEqual(adjusted["publication"]["adjusted_ram_drop_gib"], 9)
        self.assertEqual(adjusted["publication"]["adjusted_ram_peak_age"], 2)
        self.assertEqual(adjusted["publication"]["min_available_gib"], 8)
        for r in rows:
            r["serial_collection"] = True
        serial = report.phase_peaks(journal, rows, [12162], 71)["intervals"]
        self.assertNotIn("prefetch_update", serial)
        self.assertNotIn("draining_update", serial)
        self.assertEqual(serial["serial_update"]["samples"], 5)

    def test_pipeline_reload_is_distinct_from_an_ordinary_save(self):
        rows = [dict(mock_row(12287+i), timestamp=100+52*i,
                     learner_start=20+52*i, learner_end=29+52*i) for i in range(2)]
        journal = [sample(t, latest=12287 if t <= 100 else 12288)
                   for t in (78, 80, 90, 100, 101, 105, 130, 131, 135, 144, 151)]
        out = report.phase_peaks(journal, rows, [12288], 71, reloads={12288})
        self.assertEqual(out["in_process_reloads"], [dict(version=12288, pre_collection_s=30)])
        self.assertEqual(out["intervals"]["pipeline_reload"]["samples"], 2)
        self.assertEqual(out["intervals"]["reload_collection"]["samples"], 2)
        plain = report.phase_peaks(journal, rows, [12288], 71)
        self.assertNotIn("in_process_reloads", plain)
        self.assertEqual(plain["intervals"]["between_updates"]["samples"], 4)
        with self.assertRaisesRegex(ValueError, "Invalid pipeline"):
            report.phase_peaks(journal, rows, [], 71, reloads={12288})
        with self.assertRaisesRegex(ValueError, "Publication sample overlaps"):
            report.phase_peaks(journal, [rows[0], dict(rows[1], collection_seconds=42)],
                               [12288], 71, reloads={12288})

    def test_phase_attribution_fails_closed_on_missing_save_or_clock(self):
        rows = [dict(mock_row(12160+i), learner_start=20+12*i, learner_end=29+12*i)
                for i in range(2)]
        before = [sample(73), sample(95), sample(100)]
        new = sample(101, latest=12161)
        for bad in [before, before+[sample(101), sample(103)], before+[new, new],
                    before+[sample(101, latest=12162)], before+[dict(new, timestamp=103)]]:
            with self.assertRaises(ValueError):
                report.phase_peaks(bad, rows, [12161], 71)
        for bad in [dict(rows[0], learner_start=31), dict(rows[0], collection_seconds=25)]:
            with self.assertRaises(ValueError):
                report.phase_peaks(before, [bad], [], 71)
        with self.assertRaisesRegex(ValueError, "observer samples"):
            report.audit(None, None, phases=True)
        with self.assertRaisesRegex(ValueError, "before a save"):
            report.phase_peaks([new], rows, [12161], 71, skip=1)
        with self.assertRaisesRegex(ValueError, "Non-monotonic"):
            report.phase_peaks(before, rows, [], 71, skip=1)
        partial = report.phase_peaks([sample(101), sample(111), sample(112),
                                      sample(113, latest=12162)], rows, [12162], 71, skip=1)
        self.assertEqual(partial["skip"], 1)
        self.assertNotIn("pre_collection_s", partial)
        self.assertEqual(partial["intervals"]["draining_update"]["peak_age"], 2)
        self.assertEqual(partial["publications"], [12162])

    def test_device_release_preserves_system_and_private_memory_distinctions(self):
        g = report.GIB
        row = dict(mock_row(12160), learner_start=20, learner_end=29.25,
                   residency=dict(trimmed=True), full_released_bytes=4*g)

        def frame(t, total, other, resident):
            x = sample(t, vals=(resident, 1, 2), other=other)
            x["wddm_delay_s"] = .001
            x["wddm"] = {"x":dict(adapter=[9*g, g, (total+2)*g], learner=[6*g, g, total*g]),
                         "y":dict(adapter=[2*g, 0, 2*g], learner=[g, 0, g])}
            x["commit_free"] -= total*g
            return x

        a = frame(99.6, 8, 5, 4)
        b = frame(100.2, 5, 5, 2)
        b["available"] -= 2*g
        c = frame(103.2, 6, 7, 2)
        result = report.gpu_summary([a,b,c], [row])
        self.assertEqual(result["adapters"][0]["learner"]["committed"], [5, 8])
        self.assertEqual(result["adapters"][1]["learner"]["committed"], [1, 1])
        self.assertEqual(result["release"]["median_gib"],
                         dict(torch_released=4, learner_committed_drop=3, adapter_committed_drop=3,
                              learner_shared_drop=0, free_commit_gain=5, free_ram_gain=0,
                              residual_commit_gain=3, absolute_tracking_error=0))
        self.assertEqual(result["trim"]["median_gib"],
                         dict(learner_ws_drop=2, immediate_gain=0, later_gain=2))
        for bad in (dict(a, timestamp=98), dict(a, wddm_delay_s=.1), dict(a, timestamp=99.7499),
                    dict(a, wddm=None)):
            self.assertEqual(report.gpu_summary([bad,b,c], [row])["release"]["pairs"], 0)
        with self.assertRaisesRegex(ValueError, "Invalid WDDM"):
            report.gpu_summary([dict(a, wddm={"x":{"adapter":[1,2,3]}})], [row])

    def test_outside_pressure_with_training_growth_and_independent_commit(self):
        rows = [dict(sample(i, vals=(2, 1, 3), other=12), tag="test") for i in range(32)]
        rows[-1] = dict(sample(31, vals=(3, 1, 3), other=14), tag="test")
        # The trainer grew by 1 GiB, other working sets grew by 2 GiB and
        # outside private commit fell by 1 GiB. Never credit that drop.
        rows[-1]["all_private"][2] -= 3 * report.GIB
        growth = report.outside_growth(iter(rows))
        self.assertEqual(growth["samples"], 31)
        self.assertEqual(growth["ram"]["growth_gib"], 2)
        self.assertEqual(growth["commit"]["growth_gib"], -1)
        physical = dict(adjusted_ram_drop_gib=7, through_save_adjusted_ram_drop_gib=7.5,
                        adjusted_commit_drop_gib=16)
        result = report.budget(physical, growth)
        self.assertEqual(result["ram"]["with_burst_gib"], 13.5)
        self.assertEqual(result["commit"]["with_burst_gib"], 23.5)
        with self.assertRaisesRegex(ValueError, "idle"):
            report.budget({}, growth)
        for bad in [rows[:-1], rows[6:], rows[:5]+rows[7:], rows+rows[-1:],
                    rows[:5]+[dict(rows[5], pid=11)]+rows[6:]]:
            with self.assertRaises(ValueError):
                report.outside_growth(iter(bad))

    def test_collection_trip_is_not_a_published_interval(self):
        x = mock_row(12160)
        x["memory_mode"] = "desktop"
        line = ('  File "C:/code/schema14_workers.py", line 495, in collect\n'
                'RuntimeError: Pilot headroom: ')
        pre = dict(ram=11.2, commit=22.3, disk=18)
        stop = dict(ram=3.98, commit=11, disk=17.8)
        data = report.desktop_trip(pre, line+str(stop), [x])
        self.assertEqual(data["whole_system_drop_gib"], dict(ram=7.22, commit=11.3))
        self.assertEqual(data["last_update_to_trip_ram_gib"], 2.02)
        self.assertFalse(any("dps" in k for k in data))
        for error in [line.replace("collect", "update")+str(stop), "unrelated",
                      line+str(dict(stop, disk=14.9)), line+str(dict(stop, commit=7.45)),
                      line+str(dict(stop, ram=4.01))]:
            with self.assertRaises(ValueError):
                report.desktop_trip(pre, error, [x])

    def test_mode_contract_and_collection_coverage_at_handoff(self):
        x = mock_row(12560)
        x.update(manifest=report.MODE_MANIFEST, mode_emb=True, practice_rows=4096,
                 mode_practice_rows=4096, mode_full_rows=report.ROWS-4096,
                 collection_min_headroom_gib=dict(ram=5.1, commit=11, disk=18))
        report.validate(x, 12560, report.MODE_MANIFEST, "full")
        for bad in [dict(x, mode_emb=False), dict(x, mode_practice_rows=4095),
                    dict(x, mode_full_rows=report.ROWS), dict(x, manifest="old"),
                    dict(x, practice_rows=None), dict(x, collection_min_headroom_gib=None)]:
            with self.assertRaises(ValueError):
                report.validate(bad, 12560, bad["manifest"], "full")
        with self.assertRaisesRegex(ValueError, "episode mode"):
            report.validate(dict(mock_row(12559), mode_emb=True), 12559, "approved", "full")
        with self.assertRaisesRegex(ValueError, "Missing collection"):
            report.validate(mock_row(12544), 12544, "approved", "full")

    def test_check_new_collection_bounds_without_relabeling_previous_minima(self):
        x = mock_row(12160)
        x["collection_min_headroom_gib"] = dict(ram=4.2, commit=7.6, disk=15.1)
        report.validate(x, 12160, "approved", "full")
        self.assertEqual(report.guard_minima([x]), dict(ram=5.8, commit=14.9))
        for margins in [dict(ram=4.3), dict(ram=3.8, commit=8, disk=18)]:
            with self.assertRaisesRegex(ValueError, "collection margins"):
                report.validate(dict(x, collection_min_headroom_gib=margins), 12160, "approved", "full")

    def test_nested_watch_uses_main_launch_folder(self):
        root = Path("artifacts")
        watch = root/"mode-stage"/"watch.log"
        initial = dict(ram=16.1, commit=26.2, disk=18)
        with patch.object(report, "preflights", return_value={"tag": initial}) as match:
            x = report.preflight_delta(watch, "tag", [mock_row(12160)], root.resolve())
            match.assert_called_once_with(watch, root.resolve())
        self.assertEqual(x["source"], "mode-stage/watch.log")
        self.assertEqual(x["system_drop_to_guard_gib"], dict(ram=10.3, commit=11.3))

    def test_preflight_order_and_independent_guard(self):
        a = dict(ram=16.1, commit=26.2, disk=18)
        b = dict(ram=14.6, commit=26.4, disk=17.9)
        self.assertEqual(report.match_guards(["a", "b"], [str(a), "WARNING: busy", str(b)]),
                         {"a": a, "b": b})
        for tags, lines in [(["a"], [str(a), str(b)]), (["a", "a"], [str(a), str(b)]),
                            (["a"], ["{'ram': 16}"]), (["a"], [str(dict(b, disk=-2))])]:
            with self.assertRaises(ValueError):
                report.match_guards(tags, lines)
        x, y = mock_row(12160), mock_row(12161)
        y["free"]["ram"] = 5.3
        x["min_headroom_gib"]["commit"] = 12.9
        self.assertEqual(report.guard_minima([x, y]), dict(ram=5.3, commit=12.9))
        y["min_headroom_gib"]["ram"] = 3.99
        with self.assertRaises(ValueError):
            report.validate(y, 12161, "approved", "full")

    def test_simultaneous_peak_and_external_change(self):
        rows = [sample(9, pid=0, vals=(0, 0, 0)),
                sample(11, vals=(4, 1, 2)), sample(12, vals=(1, 3, 2), other=8),
                sample(13, vals=(5, 1, 2), latest=12176)]
        out = report.observed(rows, 123, 10, 12, 10, 12176, "full")
        self.assertEqual(out["ws_roles_at_peak_gib"], dict(learner=4, workers=1, hosts=2))
        self.assertEqual(out["private_ws_gib"], 7)
        self.assertEqual(out["private_commit_gib"], 8)
        self.assertEqual(out["adjusted_ram_drop_gib"], 7)
        self.assertEqual(out["min_available_gib"], 10)
        self.assertEqual(out["through_save_peak_ws_gib"], 8)
        self.assertEqual(out["through_save_adjusted_commit_drop_gib"], 9)
        self.assertEqual(out["publication_observed_seconds"], 3)
        self.assertNotIn("all_four_samples", out)
        rows[1].update(game=False, apps_present=["client", "firefox", "discord", "spotify"])
        rows[2].update(game=True, apps_present=["game", "firefox", "discord", "spotify"])
        out = report.observed(rows, 123, 10, 12, 10, 12176, "full")
        self.assertEqual(out["all_four_samples"], 1)
        self.assertEqual(out["all_four_min_ram_gib"], 10)

    def test_missing_baseline_does_not_invent_release(self):
        rows = [sample(11), sample(12), sample(14, pid=124, latest=12176)]
        out = report.observed(rows, 123, 10, 12, 10, 12176, "full")
        self.assertNotIn("adjusted_ram_drop_gib", out)
        self.assertNotIn("publication_observed_seconds", out)
        with self.assertRaisesRegex(ValueError, "Sampling gap"):
            report.observed([sample(10), sample(17)], 123, 10, 17, 10, None, "full")
        with self.assertRaisesRegex(ValueError, "Inconsistent role"):
            report.observed([sample(10), sample(11)], 123, 10, 11, 10, None, "desktop")

    def test_journal_handoff_is_strict_and_keeps_real_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a.jsonl", Path(tmp)/"b.jsonl"
            for path, pair in [(a, [10, 11]), (b, [12, 13])]:
                path.write_text("".join(json.dumps(sample(i))+"\n" for i in pair))
            self.assertEqual(len(list(report.journal(a))), 2)
            self.assertEqual(len(list(report.journal([a, b]))), 4)
            for paths in [[b, a], [a, a]]:
                with self.assertRaisesRegex(ValueError, "overlapping"):
                    list(report.journal(paths))
            b.write_text(json.dumps(sample(18))+"\n")
            with self.assertRaisesRegex(ValueError, "Sampling gap"):
                report.observed(report.journal([a, b]), 123, 10, 18, 10, None, "full")

    def test_released_pointer_proves_publication_time_only(self):
        row = dict(mock_row(12160), learner_start=20, learner_end=29)
        history = [dict(sample(t), tag="old") for t in range(72, 101)]
        pointer = dict(sample(100.8, pid=0, vals=(0, 0, 0), latest=12161), tag="old")
        # The next watcher launch still has the old PID file for a moment.
        stale = dict(sample(111, latest=12161), tag="new")

        def check(tail, rotation=True):
            return report.observed(history + tail, 123, 71, 100, 71, 12161, "full",
                                   intervals=([row], [12161], ()), tag="old", rotation=rotation)

        out = check([pointer, stale])
        self.assertEqual(out["publication_observed_seconds"], 29.8)
        self.assertEqual(out["pointer_after_owner_release"], 12161)
        self.assertEqual(out["phases"]["publications"], [12161])
        self.assertEqual(out["save_samples"], 0)
        self.assertNotIn("through_save_peak_ws_gib", out)
        self.assertNotIn("save_peak_ws_gib", out)
        for tail in [[stale], [dict(pointer, cpu_lock=True)], [dict(pointer, latest=12162)],
                     [dict(pointer, tag="new")], [dict(pointer, timestamp=103)]]:
            with self.assertRaises(ValueError):
                check(tail)
        with self.assertRaisesRegex(ValueError, "Incomplete publication"):
            check([pointer], rotation=False)
        history[15]["tag"] = "alien"
        with self.assertRaisesRegex(ValueError, "lost the supervisor"):
            check([pointer])

    def test_supervisor_exit_is_distinct_from_unlock_and_updates_budget(self):
        def frame(t, *, locked=True, pid=123, vals=(2, 1, 3)):
            return dict(sample(t, pid=pid, vals=vals, latest=12161 if t>12 else 12160),
                        tag="old", cpu_lock=locked)

        def check(end):
            rows = [frame(9, pid=0, vals=(0, 0, 0), locked=False),
                    frame(10), frame(11), frame(12), frame(12.5), frame(13, locked=False)]
            return report.observed(rows + end, 123, 10, 12, 10, 12161, "full",
                                   tag="old", rotation=True)

        rebound = frame(14, locked=False, vals=(9, 0, 0))
        exited = frame(15, pid=0, vals=(0, 0, 0), locked=False)
        out = check([rebound, exited, dict(frame(16), tag="new")])
        self.assertEqual(out["through_save_peak_ws_gib"], 6)
        end = out["retirement"]
        self.assertEqual(end["private_ws_gib"], 9)
        self.assertEqual(end["adjusted_commit_drop_gib"], 10)
        self.assertTrue(end["peak_after_unlock"] and end["exit_observed"])
        self.assertEqual(end["samples"], 3)
        self.assertEqual(end["after_unlock_samples"], 2)
        self.assertEqual(end["absent_after_update_s"], 3)
        self.assertFalse(check([rebound])["retirement"]["exit_observed"])
        burst = {k:dict(growth_gib=1) for k in ("ram", "commit")}
        self.assertEqual(report.budget(out, burst)["ram"]["with_burst_gib"], 14)
        for bad in [frame(14), dict(rebound, latest=12162), dict(rebound, timestamp=15.1)]:
            with self.assertRaisesRegex(ValueError, "retirement"):
                check([bad])

    def test_active_modes_and_drift(self):
        row = mock_row(12160)
        report.validate(row, 12160, "approved", "full")
        reduced = dict(row, memory_mode="eval", active_groups=4, micro_rows=256, target_rows=256)
        report.validate(reduced, 12160, "approved", "full")
        desktop = dict(row, memory_mode="desktop", mode="desktop", active_groups=4, micro_rows=128,
                       target_rows=128, host_gc_conserve=9, native_overlap=False, desktop_low_memory=True,
                       serial_collection=True, actor_backend="gpu",
                       public_device=dict(service_seconds=4, batches=3, requests=9, menus=12, actions=13))
        report.validate(desktop, 12160, "approved", "desktop")
        for bad in [dict(row, policy_lag=0), dict(row, version=12161), dict(reduced, micro_rows=512),
                    dict(desktop, serial_collection=False), dict(desktop, public_device=None),
                    dict(desktop, public_device=dict(desktop["public_device"], batches=0))]:
            with self.assertRaises(ValueError):
                report.validate(bad, 12160, "approved", bad["mode"])

    def test_archived_manifest_ends_at_its_canonical_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            main, archive = Path(tmp)/"run", Path(tmp)/"archive"
            train = main/"train"
            train.mkdir(parents=True)
            archive.mkdir()

            def pair(folder, version, manifest):
                (folder/"latest.json").write_text(json.dumps(dict(manifest=manifest, version=version)))
                (folder/"protocol.json").write_text(json.dumps(dict(manifest=manifest, schema=14)))

            pair(train, 12192, "new")
            pair(archive, 12176, "approved")
            first, second = "a"*32, "b"*32
            start = dict(event="start", segment=first, generation=12160)
            end = dict(event="end", segment=first, end_generation=12176)
            after = dict(event="start", segment=second, generation=12176)
            events = main/"segments.jsonl"
            events.write_text("".join(json.dumps(x)+"\n" for x in [start, end, after]))
            tag = "20261215-214302"
            log = main.parent/f"s14-main-{tag}.log"
            log.write_text(f"ready {first} 12160 ok\nsaved 12176\n")
            path = train/f"metrics-12160-{first}.jsonl"
            rows = [mock_row(n) for n in range(12160, 12176)]
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            with self.assertRaisesRegex(ValueError, "schedule"):
                report.receipt(main, tag)
            self.assertEqual(report.receipt(main, tag, archive=archive)[2], rows)
            self.assertNotIn(second, report.canonical(main, archive)[1])
            rows[5]["manifest"] = "new"
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            with self.assertRaisesRegex(ValueError, "schedule"):
                report.receipt(main, tag, archive=archive)
            for wrong in [12160, 12168, 12192, 12208]:
                pair(archive, wrong, "approved")
                with self.assertRaisesRegex(ValueError, "closed publication"):
                    report.canonical(main, archive)
            pair(archive, 12176, "approved")
            events.write_text("".join(json.dumps(x)+"\n" for x in [start, after]))
            with self.assertRaisesRegex(ValueError, "closed publication"):
                report.canonical(main, archive)
            (archive/"protocol.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "protocol"):
                report.canonical(main, archive)

    def test_repeated_generation_and_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            main = Path(tmp)/"run"
            train = main/"train"
            train.mkdir(parents=True)
            (train/"latest.json").write_text(json.dumps(dict(manifest="approved", version=12162)))
            (train/"protocol.json").write_text(json.dumps(dict(manifest="approved", schema=14)))
            old, new, later = "a"*32, "b"*32, "c"*32
            events = [(old, 12160), (new, 12160), (later, 12162)]
            (main/"segments.jsonl").write_text("".join(
                json.dumps(dict(event="start", segment=s, generation=n))+"\n" for s, n in events))
            path = train/f"metrics-12160-{new}.jsonl"
            path.write_text("".join(json.dumps(mock_row(n))+"\n" for n in range(12160, 12164)))
            tag = "20261215-214302"
            log = main.parent/f"s14-main-{tag}.log"
            log.write_text(f"ready {new} 12160 ok\nsaved 12162\nupdate 12163\n")
            _, _, rows, saved = report.receipt(main, tag)
            self.assertEqual([r["version"] for r in rows], [12160, 12161])
            self.assertEqual(saved, [12162])
            log.write_text(f"ready {old} 12160 ok\n")
            with self.assertRaisesRegex(ValueError, "superseded"):
                report.receipt(main, tag)
            with self.assertRaisesRegex(ValueError, "Invalid run tag"):
                report.receipt(main, "../../bad")
