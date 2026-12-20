"""AUDIT-03. CPU-only paired boss policy switches, separate from ordinary EMA reports."""
import argparse
from collections import defaultdict
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "artifacts/public-ppo-schema14-v114-main"
PANELS = RUN / "paired-evals"
ARCHIVE = RUN / "ema-archive"
OUTPUT = ROOT / "artifacts/s14-boss-switch"
VERSIONS = {"A": 28836, "B": 30208}
WEIGHTS = {
    "A": "6577bec98bebfe42f3832a002e52b1f82a4c635c976c2ba33286e92d7d0de090",
    "B": "40e73f4bcfafedb005d58a407f6964b3417bcd33be147f6bf745db38425dfb7e",
}
ARMS = ("AAA", "AAB", "ABA", "ABB", "BBB", "BBA", "BAB", "BAA", "BPB", "BBP", "BPP")
BOSSES = {"TEST_SUBJECT_BOSS": "Test Subject #C{Count}", "AEONGLASS_BOSS": "Aeonglass",
          "QUEEN_BOSS": "Queen + Torch Head Amalgam"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def role(state):
    """Same combat routing as the public projector, including nested prompts."""
    ctx = state.get("context") or {}
    if (ctx.get("act") != 3 or ctx.get("room_type") != "Boss" or
            not (state["decision"] == "combat_play" or state.get("combat_state") or state.get("in_combat"))):
        return 0
    require(ctx["floor"] in (15, 16), "Unexpected final boss floor")
    return ctx["floor"] - 14


def proof(lane):
    # The lane digest chains the seed, every state, ordered legal bindings and
    # index. SequenceLane detaches hand previews before computing that digest.
    state = lane.frame.state
    return digest([lane._digest, lane.sequence_state(state).get("hand"), vars(lane.macro_memory)])


class Player:
    """Only public inference with the frozen actor's own training contract."""

    def __init__(self, key, report):
        import torch
        import schema14_main as main
        from schema14_ema_archive import load_ema
        from schema14_env import _SNAPSHOT
        from schema14_event_probe import aliases, transfer_gain
        from schema14_events import MARKER
        from schema14_heads import PublicPolicy
        from schema14_model import PublicTrunk
        from schema14_native import NativeActor
        from schema14_packed import Encoder

        v = VERSIONS[key]
        meta = read(ARCHIVE / f"v{v}.json")
        require(meta["sha256"] == WEIGHTS[key] and meta["timestamp"] == report["timestamp"],
                "Wrong EMA branch")
        saved = load_ema(ARCHIVE / f"v{v}.pt")
        c, t = saved["contract"], saved["training"]
        identity = main.EVENT_MANIFEST if key == "B" else main.MODE_MANIFEST
        dll = main.actor_dll(identity)
        require(t["version"] == v and t["plan"]["half_life"] == 40000000
                and identity == t["manifest"] == hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
                and c["vocab"] == t["vocab"] and c["dll"] == hashlib.sha256(dll.read_bytes()).hexdigest(),
                "Frozen actor contract mismatch")
        expected = dict(schema=14, checkpoint=f"v{v}", menu_rules=_SNAPSHOT, weights="ema", games=192,
                        act_list="seeded", manifest=identity, decisions=t["decisions"], half_life=40000000)
        require(all(report.get(k) == val for k, val in expected.items()), "Incompatible EMA panel")
        self.events = key == "B"
        if self.events:
            train = RUN / "train"
            curse = main.curse_start(train, identity, v, main.sequence_start(train, identity, v))
            self.gain = transfer_gain(v, main.event_start(train, identity, v, curse))
            require(self.gain == 112 / 256, "Wrong event ramp")
            self.mapping, self.marker = aliases(c["vocab"]), c["vocab"][MARKER]
        with torch.device("meta"):
            trunk = PublicTrunk(len(c["vocab"]), **c["shape"])
            policy = PublicPolicy(trunk.width)
        weights = {k.removeprefix("actor."): w for k, w in t["ema"].items() if k.startswith("actor.")}
        self.actor = NativeActor(dll, trunk, policy, behavior=weights)
        self.encoder = Encoder(c["vocab"])

    def pick(self, lane, practice):
        from schema14_actions import encode_actions
        from schema14_eval import choose
        from schema14_event_probe import share
        from schema14_public import encode_public
        from schema14_sequence_lane import project

        frame = lane.frame
        state = frame.state
        encode = self.encoder.compiled.encode_public if self.encoder.compiled else encode_public
        public = encode(state, pile_record=lane.pile_record)
        require(not practice or (self.events and role(state) and not public["macro"]), "Invalid practice switch")
        public["mode"] = int(not practice)
        menu = encode_actions(state, frame.actions, public)
        if public["macro"]:
            menu = lane.macro_memory.project(state, public, menu)
        if self.events:
            project(lane, state, public, menu, curses=True, events=True)
        if public["macro"]:
            batch = self.encoder(public, menu)
            if self.events and state["decision"] == "event_choice":
                batch = share(batch, self.mapping, self.marker, self.gain)
            logits = self.actor.forward(batch)["logits"]
        else:
            _, logits = self.actor.encode_and_score(self.encoder, public, menu)
        action = menu["bindings"][choose(logits, "greedy", None)]
        return next(i for i, original in enumerate(frame.actions) if action is original)


def mark_opening(lane, slot):
    state = lane.frame.state
    p = state["player"]
    return dict(slot=slot, start=lane.frame.steps, proof=proof(lane), hp=p["hp"], max_hp=p["max_hp"],
                belt=len(p.get("potions") or []), deck_size=p["deck_size"], turns=0, plays=0, potions=0,
                inventory=[x["id"] for x in p.get("potions") or ()], spent=[])


def step(lane, index, fights, slot):
    action = lane.frame.actions[index]
    if not slot and len(fights) == 1 and action.kind == "select_map_node":
        # A map choice precedes fight two. Relics can change resources on entry.
        player = lane.frame.state["player"]
        fights[0].update(next_belt=len(player.get("potions") or []), next_hp=player["hp"])
    if slot:
        fight = fights[slot - 1]
        fight["turns"] += int(action.kind == "end_turn")
        fight["plays"] += int(action.kind == "play_card")
        if action.kind == "use_potion":
            from schema14_env import _history
            fight["potions"] += 1
            fight["spent"].append(_history(lane.frame.state, action)[1])
    after = lane.step(action)
    if slot and (after.done or role(after.state) != slot):
        died = after.state["decision"] == "game_over" and after.state["victory"] is False
        fight["exit_hp"] = 0 if died else after.state["player"]["hp"]
        fight["steps"] = after.steps - fight["start"]


def terminal(lane, fights):
    report = lane.terminal_report()
    acts = {a for a, _ in lane._progress.bosses}
    report.update(seed=lane._seed, deck_size=lane.frame.state["player"]["deck_size"],
                  reached_a2_boss=2 in acts, reached_a3_boss=3 in acts)
    require(len(fights) == int(3 in acts) + int(report["act3_boss1_clear"])
            and (not report["win"] or len(fights) == 2), "Unverified double boss result")
    return dict(receipt=report, fights=fights, final=lane._digest)


def walk(lane, players, arms, check, rows, splits, fights):
    """Play one common path until actions differ, then replay each sibling from the same boundary."""
    from schema14_env import _history

    while not lane.frame.done:
        frame = lane.frame
        if frame.steps % 128 == 0:
            check()
        slot = role(frame.state)
        if slot and slot > len(fights):
            require(slot == len(fights) + 1, "Missing first fight")
            fights.append(mark_opening(lane, slot))
        if slot:
            require(slot == len(fights) and "exit_hp" not in fights[-1], "Noncontiguous fight")
        keys = dict.fromkeys(arm[slot] for arm in arms)
        picks = {k: players["B" if k == "P" else k].pick(lane, k == "P") for k in keys}
        groups = defaultdict(list)
        for arm in arms:
            groups[picks[arm[slot]]].append(arm)
        if len(groups) == 1:
            step(lane, next(iter(groups)), fights, slot)
            continue
        require(slot in (1, 2), "Diverged before intervention")
        snapshot, boundary = lane.snapshot(), proof(lane)
        splits.append(dict(at=frame.steps, slot=slot, proof=boundary, arms=arms, hp=frame.state["player"]["hp"],
                           choices={k: [idx, *_history(frame.state, frame.actions[idx])] for k, idx in picks.items()}))
        for number, (index, children) in enumerate(groups.items()):
            if number:
                check()
                lane.restore(snapshot)
                require(proof(lane) == boundary, "Changed combat preview or route memory")
            branch = deepcopy(fights)
            step(lane, index, branch, slot)
            walk(lane, players, children, check, rows, splits, branch)
        return
    result = terminal(lane, fights)
    for arm in arms:
        require(arm not in rows, "Duplicate arm")
        rows[arm] = result


def route(origin, receipt):
    tag = f"v{VERSIONS[origin]}-greedy"
    doc = read(RUN / "ema-eval" / tag / "routes" / (receipt["seed"] + ".json"))
    require(doc["receipt"] == receipt and doc["checkpoint"] == tag, "Route identity mismatch")
    if not receipt["reached_a3_boss"]:
        return [], []
    act = doc["acts"]["3"]
    order = [act["nodes"][key]["icon"] for key in ("14,3", "15,3")]
    visits = [v for v in act["visits"] if v.get("room") == "Boss"]
    require(len(set(order)) == 2 and set(order) <= BOSSES.keys(), "Unknown order")
    return order, visits


def verify_baseline(result, expected, order, visits):
    require(result["receipt"] == expected, f"Reference mismatch {result['receipt']} vs {expected}")
    for slot, (fight, visit) in enumerate(zip(result["fights"], visits, strict=True)):
        frozen, = visit["fights"]
        require(frozen == dict(name=BOSSES[order[slot]], start_hp=fight["hp"], end_hp=fight["exit_hp"]),
                f"Combat HP mismatch {frozen} {fight}")
        if slot == 1:
            first = result["fights"][0]
            require(first["next_belt"] == len(visit["inventory"][0]["potions"])
                    == len(visits[0]["next"]["potions"]), "Potion count mismatch")
            require(first["next_hp"] == visit["hp_in"] == visits[0]["next"]["hp"], "Map HP mismatch")


def game(index, lane, players, reports, check):
    seed = f"S14_EVAL_{index:07d}"
    rows, splits, orders = {}, [], {}
    for origin in VERSIONS:
        expected = reports[origin]["greedy"][index]
        require(expected["seed"] == seed, "Noncanonical panel order")
        arms = [arm for arm in ARMS if arm[0] == origin]
        lane.reset(seed)
        walk(lane, players, arms, check, rows, splits, [])
        orders[origin], visits = route(origin, expected)
        verify_baseline(rows[origin * 3], expected, orders[origin], visits)
    require(set(rows) == set(ARMS), "Incomplete intervention grid")
    require(not all(orders.values()) or orders["A"] == orders["B"], "Boss order changed between baselines")
    return dict(index=index, orders=orders, rows=rows, splits=splits)


def protocol(reports):
    files = ("schema14_boss_switch", "schema14_env", "schema14_eval", "schema14_actions", "schema14_public",
             "schema14_macro", "schema14_packed", "schema14_sequence_lane", "schema14_sequencing",
             "schema14_events", "schema14_curses", "schema14_event_probe", "schema14_native")
    return dict(versions=VERSIONS, ema=WEIGHTS, arms=list(ARMS),
                panels={k: digest(v) for k, v in reports.items()},
                code={k: hashlib.sha256(Path(__file__).with_name(k + ".py").read_bytes()).hexdigest()
                      for k in files})


def write_once(path, obj):
    # Link only a fully flushed record. Do not overwrite any previous result.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        out.write(encoded(obj))
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def read_game(path, key, index):
    item = read(path)
    row = item["game"]
    require(row["index"] == index and item["digest"] == digest([key, row]), "Changed replay record")
    return row


def run(folder, count, until):
    require(1 <= count <= 192, "Invalid panel length")
    reports = {k: read(PANELS / f"v{v}-192.json") for k, v in VERSIONS.items()}
    collect(folder, until, reports, protocol(reports), range(count), game)


def collect(folder, until, reports, identity, indices, play):
    """Run one frozen diagnostic under the ordinary CPU lock and headroom checks."""
    import schema14_eval as ev
    from schema14_sequence_lane import SequenceLane

    def check():
        if time.time() >= until:
            raise ev.Headroom("End of reserved diagnostic window")
        status = RUN / "watch-state.json"
        if read(status)["status"] != "healthy" or time.time() - status.stat().st_mtime > 90:
            raise ev.Headroom("Yield to recovery")
        return ev.budget()

    require(os.name == "nt" and not os.getenv("STS2_S14_NATIVE_BF16"), "Use the Windows CPU evaluation shell")
    require(time.time() < until <= time.time() + 7200, "Invalid budget")
    require(list(indices) == sorted(set(indices)) and set(indices) <= set(range(192)), "Invalid seed IDs")
    if check()["ram"] < 5.6:
        raise ev.Headroom("Waiting for CPU startup memory")
    key = digest(identity)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "protocol.json"
    if not path.exists():
        write_once(path, identity)
    require(read(path) == identity, "Different study protocol")
    work = []
    for i in indices:
        path = folder / f"{i:03}.json"
        if path.exists():
            read_game(path, key, i)
        else:
            work.append((i, path))
    if not work:
        return
    lock = os.open(PANELS / "cpu.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY)
    try:
        with ev.evaluation_window(PANELS, check):
            check()
            import torch
            require(not (torch.version.cuda or torch.version.hip), "Use the CPU-only Torch environment")
            torch.set_num_threads(1)
            with torch.no_grad(), tempfile.TemporaryDirectory() as temp:
                players = {k: Player(k, reports[k]) for k in reports}
                check()
                with closing(SequenceLane.deployed(Path(temp), events=True)) as lane:
                    lane.macro_enabled = True
                    for i, path in work:
                        check()
                        started = time.monotonic()
                        record = play(i, lane, players, reports, check)
                        require(record["index"] == i, "Wrong seed index")
                        validated = dict(game=record, digest=digest([key, record]))
                        write_once(path, validated)
                        print(i, round(time.monotonic() - started, 2), len(record["splits"]), flush=True)
    finally:
        os.close(lock)


if __name__ == "__main__":
    import schema14_eval as ev

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--count", type=int, default=192)
    parser.add_argument("--until", type=datetime.fromisoformat, required=True, help="UTC cutoff before scheduled EMA")
    args = parser.parse_args()
    require(args.until.tzinfo == timezone.utc, "Specify UTC")
    try:
        run(args.folder, args.count, args.until.timestamp())
    except (ev.Headroom, ev.WindowTimeout) as exc:
        print(str(exc), flush=True)
        raise SystemExit(75)
