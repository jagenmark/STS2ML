"""Paired Ranwid continuations from v29440 greedy route prefixes, CPU only."""
import json
import sys
import tempfile
from pathlib import Path
from contextlib import closing

import numpy as np
import torch

from event_sensitivity import model, RAN, OUT, encode_actions
from schema14_env import Lane
from schema14_eval import budget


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


def run(lane, route, actor, encoder):
    seed = route["seed"]
    f = lane.reset(seed)
    bosses = set()
    while f.state.get("event_id") != "EVENT." + RAN or f.state["decision"] != "event_choice":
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
                offer=opts[0]["vars"], deck=[c["id"] for c in state["player"]["deck"]])
    for key in ["RELIC", "POTION", "GOLD"]:
        budget()
        if key != "RELIC":
            f = lane.restore(snap)
        reached = bosses.copy()
        natural = choose(lane, actor, encoder)
        assert opts[natural.args["option_index"]]["text_key"].endswith(".RELIC")
        action, = [a for a in f.actions if opts[a.args["option_index"]]["text_key"].endswith("." + key)]
        f = lane.step(action)
        old = [x["id"] for x in state["player"]["relics"]]
        new = [x["id"] for x in f.state["player"]["relics"]]
        reward = [x for x in new if x not in old]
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
        if key == "RELIC":
            assert result == route["receipt"], (result, route["receipt"])
        data[key] = dict(result, reward=reward, hp=f.state["player"]["hp"])
    return data


def main():
    torch.set_num_threads(1)
    assert not torch.version.cuda and not torch.version.hip
    budget()
    actor, encoder = model(29440)
    directory = Path(sys.argv[1])
    directory.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, closing(Lane.fast18b(Path(tmp), combat_v2=True)) as lane:
        lane.macro_enabled = True
        for path in sorted((OUT / "ema-eval/v29440-greedy/routes").glob("S14_EVAL_*.json")):
            raw = path.read_bytes()
            if b"EVENT.RANWID_THE_ELDER" not in raw or (directory / path.name).exists():
                continue
            result = run(lane, json.loads(raw), actor, encoder)
            print(path.stem, [result[k]["win"] for k in ("RELIC", "POTION", "GOLD")], flush=True)
            (directory / path.name).write_text(json.dumps(result), encoding="utf8")


if __name__ == "__main__":
    main()
