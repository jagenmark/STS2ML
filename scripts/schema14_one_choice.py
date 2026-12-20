"""AUDIT-05. Isolated one-action controls, gated on the completed AUDIT-03 panel."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/silent_online/public_ppo"))
import schema14_boss_switch as s
import schema14_boss_report as boss
from schema14_post_ramp import POTIONS, event_choices
from silent_card_audit import DISCARD, POISON_SKILL, ROOMS, offers, route_choices

TARGETS = {"TACTICIAN": DISCARD, "REFLEX": DISCARD, "BURST": POISON_SKILL}
RULES = (*TARGETS, "POTION_FIRST")
OUT = s.ROOT / "artifacts/s14-one-choice"
CATALOG = s.ROOT / "artifacts/human-synergy-analysis/cards.json"


def trigger_inventory(report, pool):
    """The screen sees only menus and choices, never the eventual outcome."""
    found = {}
    for i, receipt in enumerate(report["greedy"]):
        seed = f"S14_EVAL_{i:07d}"
        route = s.read(s.RUN / "ema-eval" / "v30208-greedy" / "routes" / f"{seed}.json")
        s.require(route["receipt"] == receipt and receipt["seed"] == seed == route["seed"]
                  and route["checkpoint"] == "v30208-greedy", "Unverified choice route")
        hits = {}
        for o in offers(i, route_choices(route, Counter()), pool):
            if o.picked is None and o.card in TARGETS and o.prior & TARGETS[o.card]:
                hits.setdefault(o.card, dict(act=o.context[0], room=o.context[1],
                                             previous=sorted(o.prior & TARGETS[o.card])))
        for key, entry in event_choices(route, set()):
            if key[3] == POTIONS:
                hits.setdefault("POTION_FIRST", dict(act=key[1], floor=key[2], position=entry["slot"],
                                                     size=len(key[4])))
        if hits:
            found[i] = hits
    return found


def reward_menu(frame, chosen, pool, prior):
    """Use exactly the three-card, three-identity, normal-room screen in silent_card_audit."""
    from schema14_env import _history

    state, actions = frame.state, frame.actions
    ctx = state["context"]
    room = ctx.get("room_type", "").lower()
    if (room not in ROOMS or sorted(x.kind for x in actions) !=
            ["select_card_reward"] * 3 + ["skip_card_reward"]):
        return {}
    cards = {i: _history(state, a)[1]["id"].removeprefix("CARD.")
             for i, a in enumerate(actions) if a.kind == "select_card_reward"}
    if len(set(cards.values())) != 3 or not set(cards.values()) <= pool:
        return {}
    if chosen in cards:
        prior.add(cards[chosen])
        return {}
    hits = {}
    for j, target in cards.items():
        marker = TARGETS.get(target, set())
        if not prior & marker:
            continue
        p = state["player"]
        s.require(len(p["deck"]) == p["deck_size"], "Incomplete current deck")
        live = sorted({c["id"].removeprefix("CARD.") for c in p["deck"]} & marker)
        hits[target] = (dict(act=ctx["act"], room=room, previous=sorted(prior & marker)),
                        j if live else chosen, live)
    return hits


def observe(frame, chosen, pool, prior):
    state = frame.state
    if state["decision"] == "card_reward":
        return reward_menu(frame, chosen, pool, prior)
    if state["decision"] != "event_choice" or state.get("event_id") != POTIONS or len(frame.actions) < 2:
        return {}
    ctx = state["context"]
    s.require(all(a.kind == "choose_option" for a in frame.actions), "Ineligible potion menu")
    return {"POTION_FIRST": (dict(act=ctx["act"], floor=ctx["floor"], position=chosen,
                                  size=len(frame.actions)), 0, [])}


def boundary(lane):
    frame = lane.frame
    event = lane.event_state(frame.state) if frame.state["decision"] == "event_choice" else None
    return s.digest([s.proof(lane), event])


def play(index, lane, players, reports, check, *, expected, baseline, pool):
    receipt = reports["B"]["greedy"][index]
    actor = players["B"]
    lane.reset(receipt["seed"])
    forks, prior, fights = {}, set(), []

    def finish(screen):
        while not lane.frame.done:
            frame = lane.frame
            if frame.steps % 128 == 0:
                check()
            slot = s.role(frame.state)
            if slot > len(fights):
                fights.append(s.mark_opening(lane, slot))
            chosen = actor.pick(lane, False)
            if screen:
                for rule, (marker, alternative, live) in observe(frame, chosen, pool, prior).items():
                    if rule in forks:
                        continue
                    s.require(not fights and marker == expected[index][rule], "Unmatched opportunity")
                    forks[rule] = (lane.snapshot(), dict(step=frame.steps, proof=boundary(lane),
                                   marker=marker, chosen=chosen, alternate=alternative, live=live))
            s.step(lane, chosen, fights, slot)
        return s.terminal(lane, fights)

    original = finish(True)
    s.require(original == baseline[index] and original["receipt"] == receipt, "Changed ordinary continuation")
    s.require(set(forks) == set(expected[index]), "Missing or added trigger")
    rows, splits = {}, {}
    for rule, (snapshot, meta) in forks.items():
        splits[rule] = meta
        if meta["chosen"] == meta["alternate"]:
            rows[rule] = original
            continue
        check()
        lane.restore(snapshot)
        s.require(boundary(lane) == meta["proof"] and actor.pick(lane, False) == meta["chosen"],
                  "Changed decision or menu")
        fights = []
        s.step(lane, meta["alternate"], fights, 0)
        rows[rule] = finish(False)
    return dict(index=index, baseline=original, rows=rows, splits=splits)


def summarize(found, records, baseline):
    s.require(set(found) == set(records) and len(baseline) == 192, "Incomplete one-choice audit")
    summary = {}
    for rule in RULES:
        delta, pairs, indices, active = [], [], [], []
        for i, before in enumerate(baseline):
            after = before
            if rule in found.get(i, {}):
                row = records[i]
                mark = row["splits"][rule]
                s.require(row["baseline"] == before and mark["marker"] == found[i][rule]
                          and len(mark["proof"]) == 64, "Unverified baseline")
                indices.append(i)
                after = row["rows"][rule]
                s.require(after["receipt"]["seed"] == before["receipt"]["seed"], "Seed mismatch")
                if mark["alternate"] == mark["chosen"]:
                    s.require(after == before, "Unmodified action changed outcome")
                else:
                    active.append(i)
                    s.require(after["final"] != before["final"], "Alternative did not execute")
                pairs.append((before, after))
            delta.append(boss.win(after) - boss.win(before))
        transitions = Counter(boss.result(a) + boss.result(b) for a, b in pairs)
        summary[rule] = dict(panel=boss.paired(delta), eligible=len(indices), changed=len(active),
                             base=boss.tally([a for a, b in pairs]), alternative=boss.tally([b for a, b in pairs]),
                             transitions=dict(sorted(transitions.items())),
                             changed_subset=boss.paired([delta[i] for i in active]) if active else None,
                             by_seed=[dict(i=i, changed=i in active, base=boss.result(a), after=boss.result(b))
                                      for i, (a, b) in zip(indices, pairs, strict=True)])
    return summary


def inputs():
    games, protocol = boss.load_grid(s.OUTPUT)
    for target in boss.SWITCHES["BBB"]:
        delta = [boss.win(g["rows"][target]) - boss.win(g["rows"]["BBB"]) for g in games]
        s.require(boss.paired(delta)["ci95_pp"][0] <= 0, "Positive tactical result, stop for review")
    baseline = [g["rows"]["BBB"] for g in games]
    pool = {c["id"] for c in s.read(CATALOG) if c["color"] == "silent"}
    reports = {"B": s.read(s.PANELS / "v30208-192.json")}
    found = trigger_inventory(reports["B"], pool)
    key = dict(panel=protocol, baseline=s.digest(baseline), pool=s.digest(sorted(pool)),
               triggers=s.digest(found), code={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                    for name in ("schema14_one_choice.py", "schema14_post_ramp.py", "silent_card_audit.py")})
    return key, reports, pool, found, baseline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--until", type=datetime.fromisoformat, help="UTC cutoff before ordinary EMA")
    group.add_argument("--report", type=Path)
    args = parser.parse_args()
    key, reports, pool, found, baseline = inputs()
    if args.until:
        import schema14_eval as ev
        s.require(args.until.tzinfo == timezone.utc and args.until.timestamp() <= time.time()+900,
                  "Use a bounded UTC slot")
        try:
            s.collect(args.folder, args.until.timestamp(), reports, key, sorted(found),
                      partial(play, expected=found, baseline=baseline, pool=pool))
        except (ev.Headroom, ev.WindowTimeout) as exc:
            print(str(exc), flush=True)
            raise SystemExit(75)
    else:
        s.require(key == s.read(args.folder / "protocol.json"), "Changed protocol")
        records = {i: s.read_game(args.folder / f"{i:03}.json", s.digest(key), i) for i in found}
        result = dict(protocol=s.digest(key), digest=s.digest(records), seeds=len(records),
                      rules=summarize(found, records, baseline))
        args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
