"""Audit parent-side timings of completed Schema 14 collections. No worker clock."""
from collections import Counter
import json
import math
from statistics import median, quantiles


def _counter(record, key):
    value = record.get(key)
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError(f"Bad group counter {key}")
    return value


MARKS = ("send_start_ns", "send_end_ns", "wait_start_ns", "ready_ns",
         "read_start_ns", "read_end_ns", "decode_start_ns", "decode_end_ns", "processed_ns")


def validate_timing(row, sequence, slots):
    """Check the exact dispatch order and observed wait sets before attribution."""
    trace = row.get("collection_group_times")
    if (row.get("mode") != "full" or row.get("actor_backend") != "native"
            or not isinstance(trace, dict) or _counter(trace, "sequence") != sequence
            or slots not in (4, 8) or _counter(trace, "slots") != slots):
        raise ValueError("Missing or unexpected native collection timing")
    reads = trace.get("responses")
    if (not isinstance(reads, list) or len(reads) != 8 or not all(isinstance(r, dict) for r in reads)
            or sorted(_counter(r, "group") for r in reads) != list(range(8))):
        raise ValueError("Missing or duplicate response group")
    start, end = (_counter(trace, key) for key in ("start_ns", "end_ns"))
    elapsed = (end-start)/1e9
    if (not 0 < elapsed <= row["collection_seconds"]+.00001
            or not 0 <= row["learner_start"]+.05-end/1e9 < 180):
        raise ValueError("Timing outside parent clock bounds")
    sent = sorted(reads, key=lambda x:x["group"])
    last_sent = start
    for i, reply in enumerate(sent):
        stamps = [_counter(reply, name) for name in MARKS]
        if (stamps != sorted(stamps) or not last_sent <= stamps[0] <= stamps[-1] <= end):
            raise ValueError("Nonmonotonic response or dispatch")
        if i >= slots:
            # One group starts in each freshly freed position, even when
            # several connections appeared together in a single wait result.
            j = i-slots
            if (stamps[0] < reads[j]["processed_ns"] or stamps[1] > reads[j+1]["read_start_ns"]):
                raise ValueError("Unexpected reduced dispatch order")
        last_sent = stamps[1]

    previous = sent[slots-1]["send_end_ns"]
    last_call = waited = 0
    poll = None
    for r in reads:
        call, total = (_counter(r, k) for k in ("wait_call", "waited_ns"))
        observation = r["wait_start_ns"], r["ready_ns"], total
        if call == last_call:
            if observation != poll:
                raise ValueError("Different availability for the same wait result")
        else:
            duration = r["ready_ns"]-r["wait_start_ns"]
            if (call < last_call or previous > r["wait_start_ns"]
                    or not duration <= total-waited <= r["ready_ns"]-previous
                    or (call == last_call+1 and total-waited != duration)):
                raise ValueError("Invalid parent wait accounting")
        if previous > r["read_start_ns"]:
            raise ValueError("Overlapping parent reads")
        poll, last_call, waited, previous = observation, call, total, r["processed_ns"]
    if last_call != _counter(trace, "wait_calls") or waited != _counter(trace, "wait_ns"):
        raise ValueError("Inconsistent total wait counters")
    return trace


def _distribution(values):
    if not values:
        return None
    p90 = quantiles(values, n=10, method="inclusive")[8] if len(values) > 1 else values[0]
    return dict(median_ms=round(median(values)/1e6, 3), p90_ms=round(p90/1e6, 3),
                max_ms=round(max(values)/1e6, 3), sum_s=round(sum(values)/1e9, 4))


def _exposed_wait(prev, last, cutoff):
    """Bounds on final parent wait time after the preceding learner ended."""
    if prev["wait_call"] == last["wait_call"]:
        return 0, 0
    left = prev["processed_ns"]
    start, end = last["wait_start_ns"], last["ready_ns"]
    # The final successful wait has both timestamps. Earlier empty polls
    # have a known total but their position among intervening guards is lost.
    empty_ns = last["waited_ns"] - prev["waited_ns"] - (end-start)
    if not 0 <= empty_ns <= start-left:
        raise ValueError("Invalid final wait interval")
    known = max(0, end-max(start, cutoff))
    split = min(start, max(left, cutoff))
    lower = known + max(0, empty_ns-(split-left))
    upper = known + min(empty_ns, start-split)
    return lower, upper


def _layout(items):
    """Compare six groups with one reserved lane against the other two."""
    send_span, with_lane, without_lane, gap, waits = [], [], [], [], []
    both_first = 0
    for tr, _ in items:
        if tr["slots"] != 8:
            return None
        replies = tr["responses"]
        send_span.append(max(r["send_end_ns"] for r in replies)-min(r["send_start_ns"] for r in replies))
        reserved = [r for r in replies if r["group"] < 6]
        regular = [r for r in replies if r["group"] >= 6]
        for group, dest in ((reserved, with_lane), (regular, without_lane)):
            dest.append(median(r["ready_ns"]-r["send_end_ns"] for r in group))
        # Lists retain observation order. Ties across the two sets do not
        # count as both unreserved groups having been seen strictly first.
        both_first += regular[-1]["wait_call"] < reserved[0]["wait_call"]
        gap.append(replies[-1]["ready_ns"]-regular[-1]["ready_ns"])
        waits.append(replies[-1]["waited_ns"]-regular[-1]["waited_ns"])
    return dict(dispatch_span=_distribution(send_span), unreserved_both_first=both_first,
                reserved_median_delay=_distribution(with_lane),
                unreserved_median_delay=_distribution(without_lane),
                after_both_unreserved=_distribution(gap),
                wait_after_both_unreserved=_distribution(waits))


def _summary(items):
    final, read_last = Counter(), Counter()
    send_to_ready = [[] for _ in range(8)]
    lower, upper = [], []
    by_last = [0]*8
    gaps, last_wait, wait, pipe, verify, decode, tail, after_ready = [], [], [], [], [], [], [], []
    tied, multiple, empty = 0, 0, 0
    for tr, cutoff in items:
        replies = tr["responses"]
        prev, last = replies[-2:]
        lo, hi = _exposed_wait(prev, last, cutoff)
        lower.append(lo)
        upper.append(hi)
        unique = prev["wait_call"] != last["wait_call"]
        if unique:
            final[last["group"]] += 1
            by_last[last["group"]] += last["waited_ns"]-prev["waited_ns"]
        else:
            tied += 1
        read_last[last["group"]] += 1
        multiple += sum(n > 1 for n in Counter(r["wait_call"] for r in replies).values())
        empty += tr["wait_calls"] - len({r["wait_call"] for r in replies})
        for r in replies:
            send_to_ready[r["group"]].append(r["ready_ns"]-r["send_end_ns"])
        # A tie contributes zero to both measures. Do not assign a winner
        # according to Python's pipe iteration order.
        gaps.append(last["ready_ns"]-prev["ready_ns"])
        last_wait.append(last["waited_ns"]-prev["waited_ns"])
        wait.append(tr["wait_ns"])
        pipe.append(sum(r["read_end_ns"]-r["read_start_ns"] for r in replies))
        verify.append(sum(r["decode_start_ns"]-r["read_end_ns"] for r in replies))
        decode.append(sum(r["decode_end_ns"]-r["decode_start_ns"] for r in replies))
        tail.append(tr["end_ns"]-last["processed_ns"])
        after_ready.append(tr["end_ns"]-last["ready_ns"])
    return dict(collections=len(items), unassigned_ties=tied, multi_response_waits=multiple,
                eight_slot_layout=_layout(items),
                empty_waits=empty, last_observed=[final[i] for i in range(8)],
                last_read=[read_last[i] for i in range(8)],
                send_end_to_observation=[_distribution(v) for v in send_to_ready],
                final_observation_gap=_distribution(gaps), final_wait_only=_distribution(last_wait),
                final_wait_by_group_s=[round(v/1e9, 4) for v in by_last],
                final_wait_after_learner_lower=_distribution(lower),
                final_wait_after_learner_upper=_distribution(upper),
                all_waits=_distribution(wait), pipe_reads=_distribution(pipe),
                read_to_decode=_distribution(verify), decode=_distribution(decode),
                after_last_read_processed=_distribution(tail), after_last_observation=_distribution(after_ready))


def group_report(rows, saves):
    """Use actual dispatch slots. The learner schedule can change after collection."""
    sequence = 0
    slots = 8
    previous_end = previous_learner = 0
    windows = {}
    cold, steady, drains = [], [], []
    sizes, boundaries = [], []
    for i, row in enumerate(rows):
        if i and (row["version"] != rows[i-1]["version"]+1 or row["timestamp"] <= rows[i-1]["timestamp"]):
            raise ValueError("Nonconsecutive group receipts")
        fresh = "segment_residency" in row
        if not i and not fresh:
            raise ValueError("Group timing must begin at launch")
        if fresh:
            sequence, slots = 0, 8
        sequence += 1
        tr = validate_timing(row, sequence, slots)
        # The logger appends this field to a nonempty compact JSON object.
        sizes.append(len(json.dumps({"collection_group_times": tr}, allow_nan=False,
                                    separators=(",", ":")).encode("ascii"))-1)
        if tr["start_ns"] < previous_end:
            raise ValueError("Overlapping collections on parent clock")
        drained = fresh or row["version"] in saves
        if ((drained and tr["start_ns"] < previous_learner)
                or not previous_learner <= row["learner_start"]*1e9 <= row["learner_end"]*1e9 < 2**63):
            raise ValueError("Inconsistent parent learner overlap")
        entry = tr, previous_learner
        key = f'{slots}_slots_{row["memory_mode"]}'
        windows.setdefault(key, []).append(entry)
        if drained:
            if i and fresh and row["version"] not in saves:
                raise ValueError("Unexpected group restart without publication")
            prev, last = tr["responses"][-2:]
            unique = prev["wait_call"] != last["wait_call"]
            boundaries.append(dict(
                version=row["version"], kind="launch" if not i else "reload" if fresh else "save",
                schedule=key, collection_s=round(row["collection_seconds"], 4),
                last_observed=last["group"] if unique else None, last_read=last["group"],
                final_gap_ms=round((last["ready_ns"]-prev["ready_ns"])/1e6, 3),
                final_wait_ms=round((last["waited_ns"]-prev["waited_ns"])/1e6, 3)))
        if fresh:
            cold.append(row["version"])
        elif row["version"] in saves:
            drains.append(row["version"])
        elif key == "8_slots_full":
            steady.append(entry)
        slots = row["active_groups"]
        previous_end = tr["end_ns"]
        previous_learner = round(row["learner_end"]*1e9)
    if not sizes:
        raise ValueError("No complete native collection timing")
    return dict(windows={key: _summary(v) for key, v in windows.items()}, fresh_starts=cold, after_save=drains,
                boundaries=boundaries, extra_log_bytes=dict(maximum=max(sizes), total=sum(sizes)),
                ordinary=_summary(steady) if steady else None)


def group_phases(samples, rows):
    """Partition verified simultaneous observations on the shared performance counter."""
    i, last = 0, -1
    coverage, phases = set(), {}
    for r in samples:
        seconds = r.get("seconds")
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= last:
            raise ValueError("Missing or nonmonotonic performance clock")
        last = seconds
        stamp = round(seconds*1e9)
        while i < len(rows) and stamp > rows[i]["collection_group_times"]["end_ns"]:
            i += 1
        row = rows[min(i, len(rows)-1)]
        if abs((r["timestamp"]-seconds) - (row["timestamp"]-row["learner_end"])) > .1:
            raise ValueError("Observer and parent clocks disagree")
        tr = row["collection_group_times"]
        if i >= len(rows) or stamp < tr["start_ns"]:
            phases.setdefault("outside_collection", []).append((None, r))
            continue
        if (r["train"][0], r["workers"][0], r["hosts"][0]) != (33, 8, 24):
            raise ValueError("Incomplete process group during collection")
        coverage.add(i)
        first, *_, prev, final = tr["responses"]
        if stamp < first["ready_ns"]:
            key = "before_first_reply"
        elif stamp >= final["ready_ns"]:
            key = "after_final_reply"
        elif prev["wait_call"] != final["wait_call"] and stamp >= prev["processed_ns"]:
            # Only the successful wait has a start stamp. The earlier part
            # can include empty polls, bookkeeping and guard checks.
            key = "final_wait_call" if stamp >= final["wait_start_ns"] else "before_final_wait"
        else:
            key = "other_responses"
        phases.setdefault(key, []).append((i+1, r))
    if len(coverage) != len(rows):
        raise ValueError("No matching process sample for a collection")
    return phases
