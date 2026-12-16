"""Synthetic parallel collections on a single parent clock."""
from copy import deepcopy
import unittest

from scripts import perf08_groups as groups


def row(version=1000, sequence=1, slots=8, *, mode="full", tie=False):
    begin = version * 1_000_000_000
    reads = []
    order = [3, 0, 5, 1, 2, 6, 4, 7] if slots == 4 else list(reversed(range(8)))
    def dispatch(group, value):
        return dict(group=group, send_start_ns=begin+value, send_end_ns=begin+value+1)

    pending = {i:dispatch(i, 2*i+1) for i in range(slots)}
    for j, i in enumerate(order):
        at = begin + 30 + 70*j
        r = pending.pop(i)
        r.update(wait_start_ns=at, ready_ns=at+10, wait_call=j+1, waited_ns=(j+1)*10)
        if tie and j == 7:
            for k in ("wait_start_ns", "ready_ns", "wait_call", "waited_ns"):
                r[k] = reads[-1][k]
        r.update(read_start_ns=at+15, read_end_ns=at+20, decode_start_ns=at+25,
                 decode_end_ns=at+42, processed_ns=at+43)
        reads.append(r)
        if j+slots < 8:
            pending[j+slots] = dispatch(j+slots, at-begin+44)
    trace = dict(sequence=sequence, slots=slots, start_ns=begin, end_ns=begin+600,
                 responses=reads, wait_ns=r["waited_ns"], wait_calls=r["wait_call"])
    entry = dict(version=version, mode="full", actor_backend="native", memory_mode=mode,
                 active_groups=8 if mode == "full" else 4,
                 collection_seconds=.000001, learner_start=version+.01,
                 learner_end=version+.8, timestamp=version+50.8, collection_group_times=trace)
    if sequence == 1:
        entry["segment_residency"] = {}
    return entry


class TestGroups(unittest.TestCase):
    def test_tied_ready_result_never_claims_last_worker(self):
        rows = [row(), row(1001, 2, tie=True), row(1002, 3)]
        data = groups.group_report(rows, [1002])
        result = data["windows"]["8_slots_full"]
        self.assertEqual(result["last_observed"], [2, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(result["last_read"][0], 3)
        self.assertEqual(result["unassigned_ties"], 1)
        self.assertEqual(result["multi_response_waits"], 1)
        self.assertEqual(data["ordinary"]["collections"], 1)
        self.assertEqual(data["fresh_starts"], [1000])
        self.assertEqual(data["after_save"], [1002])

    def test_final_gap_includes_processing_but_wait_excludes_it(self):
        r = row()
        trace = r["collection_group_times"]
        # Stretch timestamps by one millisecond per tick and include two
        # empty polls between the last two observed replies.
        for reply in trace["responses"]:
            for name in groups.MARKS:
                reply[name] = trace["start_ns"] + (reply[name]-trace["start_ns"])*1_000_000
            reply["waited_ns"] *= 1_000_000
        trace["end_ns"] = trace["start_ns"]+600_000_000
        trace["wait_ns"] = trace["responses"][-1]["waited_ns"] = 100_000_000
        trace["wait_calls"] = trace["responses"][-1]["wait_call"] = 10
        r.update(collection_seconds=.6, learner_start=r["version"]+.6)
        result = groups.group_report([r], [])["windows"]["8_slots_full"]
        self.assertEqual(result["final_observation_gap"]["median_ms"], 70)
        self.assertEqual(result["final_wait_only"]["median_ms"], 30)
        self.assertEqual(result["empty_waits"], 2)
        self.assertEqual(result["all_waits"]["median_ms"], 100)
        self.assertEqual(result["decode"]["median_ms"], 136)
        self.assertEqual(result["pipe_reads"]["median_ms"], 40)

    def test_schedule_shift_and_reload_use_slots_at_dispatch(self):
        rows = [row(mode="eval"), row(1001, 2, 4, mode="eval"), row(1002, 3, 4), row(1003, 4),
                row(1004, 1)]
        result = groups.group_report(rows, [1004])
        self.assertEqual(set(result["windows"]), {"8_slots_eval", "4_slots_eval", "4_slots_full", "8_slots_full"})
        self.assertEqual(result["ordinary"]["collections"], 1)
        self.assertEqual(result["fresh_starts"], [1000, 1004])
        self.assertEqual(result["after_save"], [])

    def test_incomplete_or_impossible_timestamps_are_rejected(self):
        base = row(tie=True)
        for key, bad in (("ready_ns", 1), ("group", 3), ("wait_call", 2),
                         ("waited_ns", 0), ("decode_end_ns", True), ("send_end_ns", -2),
                         ("read_start_ns", 1), ("processed_ns", 2**64)):
            r = deepcopy(base)
            r["collection_group_times"]["responses"][-1][key] = bad
            with self.assertRaises(ValueError):
                groups.group_report([r], [])
        for bad in ({"sequence": 3}, {"slots": 4}, {"responses": []}, {"wait_ns": 10}):
            r = deepcopy(base)
            r["collection_group_times"].update(bad)
            with self.assertRaises(ValueError):
                groups.group_report([r], [])
        with self.assertRaises(ValueError):
            groups.group_report([base, row(1002, 2)], [])

    def test_memory_join_uses_unique_reply_and_shared_performance_clock(self):
        rows = [row(), row(1001, 2, tie=True)]
        def sample(t):
            return dict(timestamp=t+50, seconds=t, train=[33], workers=[8], hosts=[24])
        data = [sample(999), sample(1000.00000002), sample(1000.00000051),
                sample(1000.00000055), sample(1001.00000051), sample(1002)]
        phases = groups.group_phases(data, rows)
        self.assertEqual([x[0] for x in phases["one_pending"]], [1])
        self.assertEqual([x[0] for x in phases["after_final_reply"]], [1, 2])
        self.assertEqual(len(phases["outside_collection"]), 2)
        for invalid in (data[:-2], data[::-1], [dict(data[0], timestamp=1), *data[1:]],
                        [data[0], dict(data[1], train=[29]), *data[2:]]):
            with self.assertRaises(ValueError):
                groups.group_phases(invalid, rows)
