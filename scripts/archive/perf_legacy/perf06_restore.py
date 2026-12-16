"""Audit one isolated combat-v2 clone. Requires an agreed CPU window and a private fixture."""
import argparse
from contextlib import closing
import ctypes
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import zlib

from perf06_bench import setup
from perf06_helper import check_other_jobs


def cases(path, expected):
    from schema14_env import _COMBAT_SHA, _canonical
    from schema14_selection import SELECTOR

    wire = path.read_bytes()
    if hashlib.sha256(wire).hexdigest() != expected:
        raise ValueError("Check fixture digest")
    raw = zlib.decompressobj()
    saved = json.loads(raw.decompress(wire, 16 * 1024**2))
    if not raw.eof or raw.unused_data or saved["host"] != _COMBAT_SHA:
        raise ValueError("Wrong or oversized input")
    result = []
    for i in range(3):
        stream = saved["streams"][str(i)]
        fields = {k:v for k,v in stream.items() if k != "sha256"}
        practice = stream["practice"]
        if (hashlib.sha256(_canonical(fields)).hexdigest() != stream["sha256"]
                or stream["lane"] != i or practice["selector"] != SELECTOR):
            raise ValueError("Invalid lane")
        if practice["active"]:
            result.append((stream, practice["active"], stream["active"]))
        result.extend((stream, t, None) for t in practice["queue"])
    return result


def pilot(rows):
    live = [r for r in rows if r[2]]
    early = min((r for r in rows if not r[2]), key=lambda r: len(r[1]["prefix"]))
    if len(live) != 3 or any(r[1]["prefix"][-1]["action"] != "select_map_node" for r in [early]+live):
        raise ValueError("Expected three active and one direct queued ticket")
    return [early] + live


def confirmation(rows):
    """Six complete S14 tickets and two special openings from the frozen save archive."""
    direct = [r for r in rows if r[1]["prefix"][-1].get("action") == "select_map_node"]
    selected = [r for r in direct if r[2]]
    if len(selected) != 3:
        raise ValueError("Expected three direct active tickets")
    for room in ("Elite", "Boss"):
        if not any(r[1]["group"][1] == room for r in selected):
            selected.append(next(r for r in direct if r[1]["group"][1] == room))
    for target in (2, 35, 155, 290, 65):
        if len(selected) == 6:
            break
        pool = [r for r in direct if all(r[1] is not t for _, t, _ in selected)]
        selected.append(min(pool, key=lambda r: abs(len(r[1]["prefix"]) - target)))
    if len(selected) != 6 or len({t["digest"] for _, t, _ in selected}) != 6:
        raise ValueError("Need six distinct full-prefix openings")
    return sorted(selected, key=lambda r: len(r[1]["prefix"]))


class Budget:
    def __init__(self, check):
        import psutil
        self.check, self.owner = check, psutil.Process()
        self.start = time.perf_counter()
        self.peak = self.log_peak = self.combined = 0
        self.next_check = 0

    def attach(self, lane):
        import psutil
        self.host = lane._host
        self.proc = psutil.Process(self.host._proc.pid)
        if self.proc.ppid() != os.getpid():
            raise RuntimeError("Not the private process")
        self.proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        self.proc.cpu_affinity(self.owner.cpu_affinity())
        if self.proc.nice() != psutil.BELOW_NORMAL_PRIORITY_CLASS or len(self.proc.cpu_affinity()) != 1:
            raise RuntimeError("Expected one CPU at low priority")
        self.limit()

    def limit(self):
        t = time.perf_counter()
        self.check()
        if t >= self.next_check:
            check_other_jobs(25)
            self.next_check = t + 2
        info = self.proc.memory_info()
        self.peak = max(self.peak, info.peak_wset, info.peak_pagefile)
        owner = self.owner.memory_info()
        self.combined = max(self.combined, self.peak + max(owner.peak_wset, owner.peak_pagefile))
        self.log_peak = max(self.log_peak, (self.host.folder/"engine.log").stat().st_size)
        # Keep the existing RPC timeout and shutdown reserve inside 60 seconds.
        if self.combined >= 1024**3 or self.log_peak >= 95*1024**2 or t-self.start >= 20:
            raise RuntimeError("Yield before resource or runtime limit")

    def ticks(self):
        result = ctypes.c_uint64()
        if not ctypes.windll.kernel32.QueryProcessCycleTime(
                ctypes.c_void_p(int(self.host._proc._handle)), ctypes.byref(result)):
            raise ctypes.WinError()
        return result.value


def timed(budget, record, tag, operation):
    budget.limit()
    cycles = budget.ticks()
    start = time.perf_counter_ns()
    result = operation()
    record[tag] = dict(ns=time.perf_counter_ns()-start, engine_cycles=budget.ticks()-cycles)
    budget.limit()
    return result


def trace(lane, practice, active, budget, reference=None, *, opening=False, picks=None):
    from schema14_env import _canonical
    from schema14_practice import signature
    anchor = active["env"] if active else None
    if anchor:
        # Match Practice.restore when replaying a historical v1 ticket on v2.
        from schema14_env import _snapshot_version
        lane._snapshot_version = _snapshot_version(anchor)
    choices = anchor["choices"] if anchor else []
    out = []
    prompt_size = len(practice.c._frame.state["cards"]) if picks is not None else 0
    steps = 0 if opening else max(len(choices), 8, prompt_size + 1)
    for j in range(steps + 1):
        budget.limit()
        frame = practice.c._frame
        if anchor and j == len(choices):
            if anchor != lane.snapshot() or active["private"] != practice.c._record.checkpoint():
                raise ValueError(f"Checkpoint divergence at {j}")
        hidden = {}
        if not frame.done:
            hidden = lane._host.request(dict(cmd="perf06_audit"))
            keys = {"run", "player", "seed", "odds", "personal_bag", "shared_bag", "draw",
                    "encounter", "monsters"}
            if hidden["type"] != "private_audit" or any(len(hidden[k]) != 64 for k in keys):
                raise ValueError("Missing hidden witness")
            hidden = {k: hidden[k] for k in keys}
        line = dict(public=signature(frame), path=lane._digest,
                    history=hashlib.sha256(_canonical(lane._history)).hexdigest(),
                    private=hashlib.sha256(_canonical(practice.c._record.checkpoint())).hexdigest(),
                    outcome=[frame.reward, frame.done, frame.steps, frame.won, frame.step_limit], **hidden)
        if reference is not None and (len(reference) <= j or line != reference[j]):
            prior = reference[j] if j < len(reference) else {}
            fields = sorted(k for k in line.keys() | prior.keys() if line.get(k) != prior.get(k))
            raise ValueError(f"Continuation differs at {j} in {fields}")
        out.append(line)
        if frame.done or j == steps:
            break
        if j < len(choices):
            digest, action = choices[j]
            if lane._digest != digest:
                raise ValueError(f"Checkpoint prefix divergence at {j}")
        elif picks is not None and frame.state["decision"] == "card_select" and not lane.commands:
            progress = frame.state.get("subset_progress")
            if progress is not None:
                card = frame.state["cards"][progress["cursor"]]
                index = card.get("index", progress["cursor"])
                kind = "include_card" if index in picks else "omit_card"
                action, = [i for i, a in enumerate(frame.actions) if a.kind == kind]
            else:
                arg = ",".join(map(str, picks))
                action, = [i for i, a in enumerate(frame.actions) if a.kind == "select_cards"
                           and a.args.get("indices") == arg]
        else:
            action = 0
        after = lane.step(frame.actions[action])
        practice.c._frame = practice.transition(frame, after)
    if len(out) <= len(choices) or (reference is not None and len(reference) != len(out)):
        raise ValueError("Unequal continuation length")
    return out


def repeat_pair(lane, roster, ticket, save, reference, budget, index):
    """Both orders per ticket, after the three parity traces. Audit is outside timing."""
    from schema14_practice import Practice
    from schema14_save import SavedPractice, SaveCache
    from schema14_selection import Selection

    order = ("prefix", "short") if index % 2 == 0 else ("short", "prefix")
    pairs = []
    for arm in (order, order[::-1]):
        rec = {"order": arm}
        for key in arm:
            if key == "prefix":
                practice = Practice(roster, [], Selection(), openings=True)
            else:
                practice = SavedPractice(roster, [], Selection(), cache=SaveCache(), openings=True)
                practice.cache.put(ticket, save)
            if not timed(budget, rec, key, lambda: practice.start(ticket)):
                raise ValueError("Warm replay did not match")
            if key == "short" and practice.cache.stats["restores"] != 1:
                raise ValueError("Unplanned prefix fallback")
            trace(lane, practice, None, budget, reference[:1], opening=True)
        pairs.append(rec)
    return pairs


def compare(lane, case, vocab, budget, row, pair_index=None):
    from schema14_env import Action, legal_actions, _canonical
    from schema14_practice import Practice
    from schema14_save import SavedPractice, SaveCache
    from schema14_selection import Selection

    stream, ticket, active = case
    roster = SimpleNamespace(env=lane, lane=stream["lane"], seed=stream["seed"],
                             private_vocab=vocab, _trajectory=stream["trajectory"])
    cache = SaveCache()
    prefix = ticket["prefix"]
    row.update(lane=stream["lane"], act=ticket["group"][0], commands=len(prefix), active=bool(active))
    baseline = Practice(roster, [], Selection(), openings=pair_index is not None)
    record = Practice.request(ticket)
    reply = timed(budget, row, "prefix", lambda: lane._host.request(record))
    if not baseline.start(ticket, reply):
        raise ValueError("Original prefix no longer matches")
    reference = trace(lane, baseline, active, budget)
    row["witnesses"] = len(reference)
    row["reference"] = hashlib.sha256(_canonical(reference)).hexdigest()

    budget.limit()
    before = lane._host.request(dict(record, history=prefix[:-1]))
    chart = lane._decision(before)
    chosen = Action(prefix[-1]["action"], prefix[-1]["args"])
    if chart["decision"] != "map_select" or chosen not in legal_actions(chart):
        raise ValueError("No matching map choice")
    row["room"] = next(c["type"] for c in chart["choices"]
                       if all(c[k] == v for k,v in chosen.args.items()))
    lane._seed, lane.commands = ticket["seed"], prefix[:-1]
    direct = SavedPractice(roster, [], Selection(), cache=cache, openings=pair_index is not None)
    timed(budget, row, "capture", lambda: direct.capture_map(SimpleNamespace(state=chart), chosen))
    if direct.pending is None:
        raise ValueError("Unsupported direct map capture")
    save = direct.pending
    row.update(size=len(save.text.encode()), counters=sum(len(r) == 3 for r in save.relics))
    cache.put(ticket, save)
    opening = lane._host.request(chosen.command())
    if not direct.start(ticket, opening):
        raise ValueError("Capturing a map save changed the opening")
    trace(lane, direct, active, budget, reference)
    row["capture_parity"] = True

    short = SavedPractice(roster, [], Selection(), cache=cache, openings=pair_index is not None)
    request = short.request(ticket)
    if request["cmd"] != "save_restore" or len(request["prefix"]) != 1:
        raise ValueError("Unexpected fallback")
    result = timed(budget, row, "short", lambda: lane._host.request(request))
    if not short.start(ticket, result):
        raise ValueError("Save-backed opening no longer matches")
    trace(lane, short, active, budget, reference)
    row.update(short_parity=True, stats=dict(cache.stats))
    if pair_index is not None:
        row["cut_steps"] = len(active["env"]["choices"]) if active else None
        row["kind"] = ticket["group"][1]
        row["pairs"] = repeat_pair(lane, roster, ticket, save, reference, budget, pair_index)


def headroom(check):
    from perf06_workers import MAIN
    from perf06_helper import check_other_jobs

    def tail(path):
        with path.open("rb") as file:
            file.seek(max(0, file.seek(0, 2)-131072))
            data = file.read().splitlines()[-6:]
        if len(data) != 6:
            raise RuntimeError("Need six samples from this segment")
        return [json.loads(line) for line in data]

    sid = check()[0]
    memory = tail(MAIN/"ram.jsonl")
    journal, = (MAIN/"train").glob(f"metrics-*-{sid}.jsonl")
    rows = tail(journal)
    previous = []
    for sample, row in zip(memory, rows, strict=True):
        if (sample["segment"] != sid or sample["seconds"] != row["learner_end"]
                or sample["available"] != int(row["free"]["ram"] * 2**30)
                or sample["commit_free"] != int(row["free"]["commit"] * 2**30)
                or row["rows"] != 49152 or row["optimizer_steps"] != 24):
            raise RuntimeError("Inconsistent phase 2 receipts")
        previous.append([row["free"][k] for k in ("ram", "commit", "disk")])
    if (time.time()-rows[-1]["timestamp"] > 38 or time.time()-rows[0]["timestamp"] > 170
            or any(a["version"]+1 != b["version"] for a, b in zip(rows, rows[1:]))):
        raise RuntimeError("Stale or nonconsecutive training receipts")
    check_other_jobs()
    starts = check()
    if any(r <= 6.5 or c <= 9.5 or d <= 17 for r, c, d in [*previous, starts[1:]]):
        raise RuntimeError("Insufficient headroom")
    return starts, previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--sha256", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-approved-pilot", action="store_true")
    mode.add_argument("--run-approved-confirmation", action="store_true")
    mode.add_argument("--list-confirmation", action="store_true")
    args = parser.parse_args()
    check, reads = setup()
    from schema14_env import Lane, _COMBAT_RUNTIME
    from schema14_private import build_private_vocab
    from schema14_save_bundle import verify
    from schema14_cpu import private_dir
    folder = private_dir(args.folder)
    verify(folder)
    confirm = args.run_approved_confirmation or args.list_confirmation
    selected = (confirmation if confirm else pilot)(cases(args.cases, args.sha256))
    vocab = build_private_vocab(_COMBAT_RUNTIME, combat_v2=True)
    if confirm:
        from perf06_special import special_cases, compare_special
        extra = list(special_cases())
        print("Special", [x[0] for x in extra], flush=True)
    print("Selected", [len(t["prefix"]) for _,t,_ in selected], flush=True)
    if not (args.run_approved_pilot or args.run_approved_confirmation):
        return
    starts, history = headroom(check)
    report = dict(sha256=args.sha256, start=starts, previous=history, trials=[], special=[])
    name = "motor-confirm.json" if confirm else "motor-pilot.json"
    with (folder/name).open("x", encoding="utf-8") as file:
        budget = Budget(check)
        try:
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                with closing(Lane.fast18b(temp, combat_v2=True, save_bundle=folder, audit=True)) as lane:
                    budget.attach(lane)
                    report["pid"] = budget.proc.pid
                    if confirm:
                        # Reuse the shortest of the same eight cases for excluded JIT warmup.
                        report["warmup"] = {}
                        compare(lane, selected[0], vocab, budget, report["warmup"])
                    for index, trial in enumerate(selected):
                        result = {}
                        report["trials"].append(result)
                        compare(lane, trial, vocab, budget, result, index if confirm else None)
                        print("Verified", result["commands"], result["witnesses"], flush=True)
                    if confirm:
                        for case in extra:
                            result = compare_special(lane, case, budget, trace)
                            report["special"].append(result)
                            print("Verified", result["case"], result["witnesses"], flush=True)
                    budget.limit()
                if budget.host._proc.poll() != 0:
                    raise RuntimeError("Review private process exit")
        finally:
            report.update(wall=time.perf_counter()-budget.start, peak=budget.peak,
                          log_peak=budget.log_peak, combined_peak=budget.combined,
                          minimum=list(map(min, zip(*(r[1:] for r in reads)))),
                          exit_code=budget.host._proc.poll() if hasattr(budget, "host") else None)
            json.dump(report, file, indent=2)
            print({k:v for k,v in report.items() if k != "trials"})


if __name__ == "__main__":
    main()
