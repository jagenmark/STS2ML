"""Paired targeted event continuations from v29440 greedy route prefixes, CPU only."""
import csv
import json
import sys
import tempfile
from pathlib import Path
from contextlib import closing

import numpy as np
import torch

from event_sensitivity import model, OUT, encode_actions
from schema14_env import Lane
from schema14_eval import budget
from schema14_event_probe import explore
from schema14_event_rules import RULES


def choose(lane, actor, encoder):
    f = lane.frame
    public = encoder.compiled.encode_public(f.state, pile_record=lane.pile_record)
    public["mode"] = 1
    menu = encode_actions(f.state, f.actions, public)
    if public["macro"]:
        menu = lane.macro_memory.project(f.state, public, menu)
        logits = actor.forward(encoder(public, menu))["logits"]
    else:
        _, logits = actor.encode_and_score(encoder, public, menu)
    assert np.isfinite(logits).all()
    return menu["bindings"][int(np.argmax(logits))]


def run(lane, route, actor, encoder, event):
    seed = route["seed"]
    f = lane.reset(seed)
    bosses = set()
    while f.state.get("event_id") != "EVENT." + event or f.state["decision"] != "event_choice":
        assert not f.done
        if f.steps % 128 == 0:
            budget()
        ctx = f.state["context"]
        if f.state["decision"] == "combat_play" and ctx.get("room_type") == "Boss":
            bosses.add(ctx["act"])
        f = lane.step(choose(lane, actor, encoder))
    snap = lane.snapshot()
    state = f.state
    opts = state["options"]
    data = dict(seed=seed, gold=state["player"]["gold"], hp=state["player"]["hp"],
                event=event, max_hp=state["player"]["max_hp"], deck=[c["id"] for c in state["player"]["deck"]])

    def key(a):
        return opts[a.args["option_index"]]["text_key"].split(".")[-1]

    natural = key(choose(lane, actor, encoder))
    data["natural"] = natural
    data["outcomes"] = {}
    for action in f.actions:
        budget()
        f = lane.restore(snap)
        reached = bosses.copy()
        assert f.state["options"] == opts
        selected = key(action)
        current, = [a for a in f.actions if key(a) == selected]
        f = lane.step(current)
        while not f.done:
            if f.steps % 128 == 0:
                budget()
            ctx = f.state["context"]
            if f.state["decision"] == "combat_play" and ctx.get("room_type") == "Boss":
                reached.add(ctx["act"])
            f = lane.step(choose(lane, actor, encoder))
        result = dict(lane.terminal_report(), seed=seed, deck_size=f.state["player"]["deck_size"],
                      reached_a2_boss=2 in reached, reached_a3_boss=3 in reached)
        assert not f.step_limit
        if selected == natural:
            assert result == route["receipt"], (result, route["receipt"])
        data["outcomes"][selected] = result
    return data


def report(routes, directory, output):
    rows = []
    for path in routes:
        route = json.loads(path.read_bytes())
        for number, act in route["acts"].items():
            for visit in act["visits"]:
                event = (visit.get("event_id") or "").removeprefix("EVENT.")
                if event not in RULES:
                    continue
                for step in visit.get("steps", []):
                    menu = route["menus"][step["menu"]]
                    if menu["phase"] != "event_choice" or len(step["p"]) < 2:
                        continue
                    assert menu["event"] == "EVENT." + event
                    p = np.array(step["p"])
                    p /= p.sum()
                    q = explore(p)
                    keys = [o["id"].split(".")[-1] for o in menu["options"]]
                    paired = directory / (event + "-" + path.name)
                    result = {}
                    if event in ("SAPPHIRE_SEED", "WOOD_CARVINGS"):
                        data = json.loads(paired.read_bytes())
                        assert data["natural"] == keys[step["pick"]]
                        result = data["outcomes"]
                        assert set(result) == set(keys)
                    for i, key in enumerate(keys):
                        rows.append(dict(seed=route["seed"], event=event, act=number, floor=visit["floor"],
                                         button=i, option=key, greedy=int(i == step["pick"]),
                                         probability=p[i], proposal=q[i],
                                         win=int(result[key]["win"]) if result else ""))
                    break
    with output.open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(1)
    assert not torch.version.cuda and not torch.version.hip
    directory = Path(sys.argv[1])
    routes = sorted((OUT / "ema-eval/v29440-greedy/routes").glob("S14_EVAL_*.json"))
    if len(sys.argv) == 3:
        return report(routes, directory, Path(sys.argv[2]))
    budget()
    actor, encoder = model(29440)
    directory.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, closing(Lane.fast18b(Path(tmp), combat_v2=True)) as lane:
        lane.macro_enabled = True
        for path in routes:
            raw = path.read_bytes()
            for event in ("SAPPHIRE_SEED", "WOOD_CARVINGS"):
                dest = directory / (event + "-" + path.name)
                if ("EVENT." + event).encode() not in raw or dest.exists():
                    continue
                result = run(lane, json.loads(raw), actor, encoder, event)
                print(dest.stem, [r["win"] for r in result["outcomes"].values()], flush=True)
                dest.write_text(json.dumps(result), encoding="utf8")


if __name__ == "__main__":
    main()
