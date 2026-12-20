"""One private host at a time. Capture only public teacher decisions and views."""

from contextlib import closing
from dataclasses import asdict
import ctypes
import gzip
import hashlib
import json
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading

from schema14_env import _Fast18b, _launch, _canonical
from schema14_sequence_lane import SequenceLane
from . import bundle
from .selection import PAIRS, normalize
from .manifest import IDENTITIES

ART = bundle.ROOT / "s15-phase1c"
SEEDS = ("S15ALPHA", "S15BRAVO", "S15CHARLIE", "S15DELTA")


def guard():
    status = (ctypes.c_ulonglong * 8)()
    status[0] = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Cannot sample headroom")
    free = [x / 2**30 for x in (status[2], status[4], shutil.disk_usage(bundle.ROOT).free)]
    if any(v < m for v, m in zip(free, (5, 9, 15.25))):
        raise RuntimeError(f"Defer CPU trace, low headroom {free}")


class Host(_Fast18b):
    """Use plain JSON and an isolated working directory, no packer or training imports."""

    def __init__(self, folder, module):
        guard()
        helper = module.verify(bundle.ROOT / module.NAME)
        self.folder = folder
        argv, env = _launch(folder, combat_v2=True, desktop=True)
        self.side = folder / "selectors.jsonl" if module is bundle else None
        if self.side:
            env["STS2_SELECTION_FILE"] = str(self.side)
        env.update(DOTNET_PROCESSOR_COUNT="1", DOTNET_ReadyToRun="0")
        self._wire = self._rows = self._pending = None
        self._encode = _canonical
        self._lines = queue.Queue()
        with (folder / "engine.log").open("wb") as errors:
            self._proc = subprocess.Popen(
                [argv[0], str(helper)],
                cwd=folder,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
            )
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        try:
            if self._read().get("type") != "ready":
                raise RuntimeError("Missing handshake")
        except BaseException:
            self.close()
            raise


def decode(raw, state):
    entry, caller = raw["entry"], normalize(raw["caller"] or "")
    purpose = PAIRS.get((entry, caller))
    if not purpose:
        raise ValueError(f"Unmapped selector {raw}")
    options = state.get("cards", [])
    if state["decision"] == "bundle_select":
        options = [c for b in state["bundles"] for c in b["cards"]]
    if [c["id"] for c in options] != raw["options"]:
        raise ValueError("Misaligned selector options")
    if state["decision"] not in ("card_select", "bundle_select"):
        raise ValueError("Unexpected selector publication")
    if state["decision"] == "card_select" and (raw["max"], raw["min"]) != (
        state["max_select"],
        state["min_select"],
    ):
        raise ValueError("Misaligned selector bounds")
    result = dict(entry=entry, purpose=purpose, amounts=raw["amounts"])
    ident = raw["id"]
    if not ident or raw["family"] != ident.split(".")[0] or normalize(ident) != caller:
        raise ValueError(f"Ambiguous selector {raw}")
    if raw["family"] == "HOOK":
        # Services have an audited class name but no model vocabulary entry.
        return result
    if ident not in IDENTITIES:
        raise ValueError(f"Conflicting source {raw}")
    result.update(id=ident, family=raw["family"])
    if ident.startswith("CARD."):
        if type(raw["level"]) is not int:
            raise ValueError("Missing source upgrade level")
        result["level"] = raw["level"]
    return result


class Lane(SequenceLane):
    serial = 0

    def reset(self, seed):
        self.sources = {}
        self.callers = {}
        return super().reset(seed)

    def _publish(self, state):
        frame = super()._publish(state)
        if not self._host.side:
            return frame
        lines = self._host.side.read_bytes().splitlines() if self._host.side.exists() else []
        if len(lines) == self.serial and (state.get("subset_progress") or {}).get("cursor"):
            raw = self.last_source
        elif len(lines) != self.serial:
            raw = json.loads(lines[-1])
            if raw["serial"] != self.serial + 1 or len(lines) != raw["serial"]:
                raise ValueError("Selector serial gap")
            self.serial += 1
            self.last_source = raw
        elif state["decision"] in ("card_select", "bundle_select"):
            raise ValueError("Missing selector sidecar")
        else:
            return frame
        self.sources[self._digest] = decode(raw, state)
        self.callers[self._digest] = raw["caller"]
        return frame


def choose(frame):
    def priority(a):
        if a.kind == "play_card":
            card = frame.state["hand"][a.args["card_index"]]
            return 10 + {"CARD.SURVIVOR": 4, "CARD.NEUTRALIZE": 3, "CARD.STRIKE_SILENT": 2}.get(
                card["id"], 0
            )
        return {"end_turn": 5, "discard_potion": -3, "leave_room": 2, "select_card_reward": 3}.get(
            a.kind, 0
        )

    return max(range(len(frame.actions)), key=lambda i: priority(frame.actions[i]))


def collect(module, seeds=SEEDS, limit=120):
    rows = []
    with tempfile.TemporaryDirectory(dir=ART) as work:
        folder = Path(work)
        try:
            with closing(Lane(Host(folder, module))) as lane:
                for seed in seeds:
                    frame = lane.reset(seed)
                    start = len(rows)
                    restored = False
                    while not frame.done and frame.steps < limit:
                        if frame.steps % 16 == 0:
                            guard()
                        key = lane._digest
                        state = frame.state
                        view = (
                            lane.event_state(state)
                            if state["decision"] == "event_choice"
                            else lane.sequence_state(state)
                        )
                        if state["decision"] == "card_select" and not restored:
                            before = lane.sources.copy()
                            frame = lane.restore(lane.snapshot())
                            if lane.sources != before or lane._digest != key:
                                raise ValueError("Selector replay mismatch")
                            restored = True
                        pick = choose(frame)
                        row = dict(
                            seed=seed,
                            key=key,
                            teacher=asdict(frame),
                            state=view,
                            pick=pick,
                            source=lane.sources.get(key),
                            caller=lane.callers.get(key),
                        )
                        lane.step(frame.actions[pick])
                        frame = lane.frame
                        row.update(after=frame.state, after_key=lane._digest)
                        rows.append(row)
                    print(
                        module.NAME,
                        seed,
                        len(rows) - start,
                        len(lane.sources),
                        restored,
                        flush=True,
                    )
        except BaseException:
            print((folder / "engine.log").read_bytes()[-1300:])
            raise
    return rows


def selector_probes(module):
    """Separate controlled host fixtures, never mixed into seeded replay statistics."""
    observed = []
    with tempfile.TemporaryDirectory(dir=ART) as work, closing(Host(Path(work), module)) as host:
        for index, (ident, level, effect, n) in enumerate(
            (
                ("CARD.DUAL_WIELD", 0, "copies", 1),
                ("CARD.DUAL_WIELD", 1, "copies", 2),
                ("POWER.TYRANNY_POWER", None, "strength", 0),
                ("RELIC.TOASTY_MITTENS", None, "strength", 1),
            ),
            1,
        ):
            guard()
            host.reset("S15PROBE")
            relic = ident.startswith("RELIC.")
            card = "TYRANNY" if ident.startswith("POWER.") else "DUAL_WIELD"
            host.request(
                dict(
                    cmd="set_player",
                    deck=["STRIKE_SILENT"] * 4 + [card],
                    relics=["TOASTY_MITTENS"] if relic else [],
                    potions=["BLESSING_OF_THE_FORGE"] if level else [],
                )
            )
            state = host.request(dict(cmd="enter_room", type="monster", encounter="MAWLER_NORMAL"))
            if level:
                state = host.step(
                    dict(cmd="action", action="use_potion", args=dict(potion_index=0))
                )
            if not relic:
                played = next(c for c in state["hand"] if c["id"] == "CARD." + card)
                state = host.step(
                    dict(cmd="action", action="play_card", args=dict(card_index=played["index"]))
                )
                if card == "TYRANNY":
                    state = host.step(dict(cmd="action", action="end_turn", args={}))
            if state["decision"] != "card_select":
                raise ValueError(f"No probe prompt for {ident}")
            source = None
            if host.side:
                raw = json.loads(host.side.read_bytes().splitlines()[-1])
                source = decode(raw, state)
                if (
                    raw["serial"],
                    source["id"],
                    source.get("level"),
                    source["amounts"][effect],
                ) != (index, ident, level, n):
                    raise ValueError(f"Wrong probe source {raw}")
            observed.append(dict(state=state, source=source))
    return observed


def stress(module):
    """Two private setup prefixes. Retain the actual host prompt, action and successor."""
    rows = []
    with (
        tempfile.TemporaryDirectory(dir=ART) as work,
        closing(Lane(Host(Path(work), module))) as lane,
    ):
        host = lane._host
        for seed in ("S15SHIELD", "S15MENU"):
            guard()
            lane.reset(seed)
            if seed == "S15SHIELD":
                host.request(
                    dict(
                        cmd="set_player",
                        deck=["STRIKE_SILENT", "DEFEND_SILENT", "DEFEND_SILENT", "SHIV", "SHIV"],
                        relics=["PARRYING_SHIELD"],
                    )
                )
                state = host.request(
                    dict(cmd="enter_room", type="monster", encounter="SLIMES_WEAK")
                )
                for card in ("STRIKE_SILENT", "DEFEND_SILENT", "DEFEND_SILENT"):
                    index = next(c["index"] for c in state["hand"] if c["id"] == "CARD." + card)
                    args = dict(card_index=index)
                    if card == "STRIKE_SILENT":
                        args["target_index"] = 0
                    state = host.step(dict(cmd="action", action="play_card", args=args))
                verb = "end_turn"
            else:
                host.request(
                    dict(
                        cmd="set_player",
                        deck=["STRIKE_SILENT"] * 45 + ["DEFEND_SILENT"] * 2,
                        relics=[],
                    )
                )
                host.request(dict(cmd="enter_room", type="event", event="AMALGAMATOR"))
                state = host.step(
                    dict(cmd="action", action="choose_option", args=dict(option_index=0))
                )
                verb = "select_cards"
            frame = lane._publish(lane._decision(state))
            key = lane._digest
            if verb == "select_cards" and len(frame.actions) != 990:
                raise ValueError("Flat two-card menu changed")
            pick = next(i for i, a in enumerate(frame.actions) if a.kind == verb)
            row = dict(
                seed=seed,
                key=key,
                teacher=asdict(frame),
                state=lane.sequence_state(frame.state),
                pick=pick,
                source=lane.sources.get(key),
                caller=lane.callers.get(key),
            )
            lane.step(frame.actions[pick])
            row.update(after=lane.frame.state, after_key=lane._digest)
            rows.append(row)
    return rows


def transcript(rows):
    return b"".join(
        _canonical({k: v for k, v in row.items() if k not in ("source", "caller")}) + b"\n"
        for row in rows
    )


def prove(control, candidate):
    public = transcript(control)
    if public != transcript(candidate):
        raise ValueError("Teacher transcript mismatch")
    selections = [
        r for r in candidate if r["state"]["decision"] in ("card_select", "bundle_select")
    ]
    if not selections or not all(r["source"] for r in selections):
        raise ValueError("No selection proof")
    return dict(
        decisions=len(candidate),
        selectors=len(selections),
        teacher_sha256=hashlib.sha256(public).hexdigest(),
        teacher_bytes=len(public),
        baseline=bundle.baseline.SIGNATURE,
        candidate=bundle.SIGNATURE,
    )


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    candidate = collect(bundle)
    control = collect(bundle.baseline)
    proof = prove(control, candidate)
    probes = selector_probes(bundle)
    control_probes = selector_probes(bundle.baseline)
    proof["controlled"] = prove(control_probes, probes)
    proof["sources"] = [row["source"] for row in probes]
    extra = stress(bundle)
    proof["stress"] = prove(stress(bundle.baseline), extra)
    appendix = _canonical(extra)
    proof["stress"]["corpus"] = hashlib.sha256(appendix).hexdigest()
    data = _canonical(candidate)
    proof["corpus"] = hashlib.sha256(data).hexdigest()
    print(proof)
    path = ART / "trace.json.gz"
    if path.exists() and gzip.decompress(path.read_bytes()) != data:
        raise ValueError("Refusing to overwrite a different frozen panel")
    extra_path = ART / "stress.json.gz"
    if extra_path.exists() and gzip.decompress(extra_path.read_bytes()) != appendix:
        raise ValueError("Refusing to overwrite a different stress panel")
    extra_path.write_bytes(gzip.compress(appendix, compresslevel=2, mtime=0))
    path.write_bytes(gzip.compress(data, compresslevel=2, mtime=0))
    (ART / "proof.json").write_bytes(_canonical(proof))
