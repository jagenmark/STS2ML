"""One-thread CPU policy sensitivity on constructed event menus. Run from repo root."""
import csv
import hashlib
import json
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "experiments/silent_online/public_ppo")
from schema14_actions import encode_actions
from schema14_ema_archive import load_ema
from schema14_env import _Fast18b, legal_actions
from schema14_heads import PublicPolicy
from schema14_macro import MapMemory
from schema14_main import OUT, ROUTES, actor_dll
from schema14_model import PublicTrunk
from schema14_native import NativeActor
from schema14_packed import Encoder

SEED, WOOD, RAN, GROVE = "SAPPHIRE_SEED", "WOOD_CARVINGS", "RANWID_THE_ELDER", "MORPHIC_GROVE"
BASE = ["STRIKE_SILENT"] * 4 + ["DEFEND_SILENT"] * 4 + ["NEUTRALIZE", "SURVIVOR"]
TWO = ["DASH", "LEG_SWEEP", "PREDATOR"]
THREE = ["WRAITH_FORM", "NIGHTMARE", "BULLET_TIME"]
POWER = ["NOXIOUS_FUMES", "FOOTWORK", "ACCELERANT"]
CHEAP = ["BACKFLIP", "DAGGER_THROW", "DEADLY_POISON"]
RELICS = ["MOLTEN_EGG", "ANCHOR", "KUNAI", "SHURIKEN", "VAJRA", "SNECKO_SKULL"]
PAIRS = [["FLEX_POTION", "FAIRY_IN_A_BOTTLE"], ["WEAK_POTION", "ENERGY_POTION"]]


def model(version):
    saved = load_ema(OUT / "ema-archive" / f"v{version}.pt")
    c, t = saved["contract"], saved["training"]
    identity = t["manifest"]
    assert identity in ROUTES and t["version"] == version and t["vocab"] == c["vocab"]
    assert hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest() == identity
    dll = actor_dll(identity)
    assert hashlib.sha256(dll.read_bytes()).hexdigest() == c["dll"]
    with torch.device("meta"):
        trunk = PublicTrunk(len(c["vocab"]), **c["shape"])
        policy = PublicPolicy(trunk.width)
    weights = {k[6:]: v for k, v in t["ema"].items() if k.startswith("actor.")}
    return NativeActor(dll, trunk, policy, behavior=weights), Encoder(c["vocab"])


def score(actor, encoder, state):
    public = encoder.compiled.encode_public(state)
    public["mode"] = 1
    actions = legal_actions(state)
    menu = encode_actions(state, actions, public)
    menu = MapMemory().project(state, public, menu)
    logits = actor.forward(encoder(public, menu))["logits"].astype(np.float64)
    weights = np.exp(logits - logits.max())
    keys = [state["options"][a.args["option_index"]]["text_key"].split(".")[-1] for a in actions]
    assert len(keys) == len(state["options"]) and np.isfinite(logits).all()
    return dict(zip(keys, weights / weights.sum(), strict=True))


def cases(host):
    def room(event, potions=PAIRS[0]):
        host.reset("SENSITIVITY-A")
        ids = list(dict.fromkeys(BASE + TWO + THREE + POWER + CHEAP))
        host.request(dict(cmd="set_player", hp=50, gold=180, deck=ids,
                          relics=["RING_OF_THE_SNAKE"] + (RELICS if event == RAN else ["ANCHOR"]), potions=potions))
        state = host.request(dict(cmd="enter_room", type="event", event=event))
        assert state["event_id"] == "EVENT." + event
        state["context"]["floor"] = 8
        return state

    source = room(SEED)
    cards = {c["id"][5:]: c for c in source["player"]["deck"]}
    assert all(cards[k]["cost"] == n for n, names in [(1, CHEAP), (2, TWO), (3, THREE)] for k in names)
    host.request(dict(cmd="action", action="choose_option", args={"option_index": 0}))
    after = host.request(dict(cmd="action", action="select_cards", args={"indices": "2"}))
    plus = after["player"]["deck"][2]
    assert plus["id"] == "CARD.NEUTRALIZE" and plus["upgrades"] == 1

    def build(template, extra, hp=50, gold=180, upgraded=False):
        state = deepcopy(template)
        player = state["player"]
        deck = [deepcopy(cards[k]) for k in BASE + extra]
        if upgraded:
            deck[8] = deepcopy(plus)
        player.update(deck=deck, deck_size=len(deck), hp=hp, gold=gold)
        assert player["max_hp"] == 70
        return state

    wood, grove = room(WOOD), room(GROVE)
    decks = {"cheap": CHEAP}
    for label, group in [("two", TWO), ("three", THREE), ("power", POWER)]:
        for i in range(1, 4):
            decks[label + str(i)] = group[:i] + CHEAP[i:]
    for label, extra in decks.items():
        for hp in (10, 40, 65, 70):
            for upgraded in (False, True):
                yield label, upgraded, "", "", build(source, extra, hp, upgraded=upgraded)
        yield label, False, "", "", build(wood, extra)
    for gold in (0, 50, 100, 150, 500):
        yield "cheap", False, "", "", build(grove, CHEAP, gold=gold)
    # Synthetic feature ablation only. Hold IDs and upgrade previews fixed.
    for cost in (1, 2, 3):
        for count in (1, 2, 3):
            for template in (wood, source):
                state = build(template, CHEAP, hp=70)
                for card in state["player"]["deck"][10:10 + count]:
                    card["cost"] = cost
                yield f"cost{cost}x{count}", False, "", "", state
    for i, relic in enumerate(RELICS):
        host.reset("SENSITIVITY-A")
        potion = sum(PAIRS, [])[i % 4]
        host.request(dict(cmd="set_player", relics=[relic], potions=[potion], gold=180))
        check = host.request(dict(cmd="enter_room", type="event", event=RAN))
        fields = check["options"][0]["vars"]
        assert fields["Relic"] == relic + ".title" and fields["Potion"] == potion + ".title", fields
    for pair in PAIRS:
        template = room(RAN, pair)
        template["context"].update(act=2, act_name="Hive", floor=24)
        template["context"].pop("boss", None)
        assert {x["id"][6:] for x in template["player"]["relics"]} == set(RELICS + ["RING_OF_THE_SNAKE"])
        assert {x["id"][7:] for x in template["player"]["potions"]} == set(pair)
        for label in ("cheap", "power3", "two3"):
            for relic in RELICS:
                for potion in pair:
                    state = build(template, decks[label])
                    for option in state["options"]:
                        option["vars"].update(Relic=relic + ".title", Potion=potion + ".title")
                    yield label, False, relic, potion, state


def main():
    assert not torch.version.cuda and not torch.version.hip
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        host = _Fast18b(Path(tmp), combat_v2=True, save_bundle=Path("artifacts/perf06-sequence-v1").resolve())
        try:
            panel = list(cases(host))
        finally:
            host.close()
    assert len(panel) == 185
    inventory = panel[-1][-1]["player"]["relics"]
    for deck, upgrade, relic, potion, original in panel[:95]:
        state = deepcopy(original)
        state["player"]["relics"] = deepcopy(inventory)
        panel.append((deck, upgrade, relic, potion, state))
    rows = []
    for version in (29440, 29184, 28836):
        actor, encoder = model(version)
        for deck, upgrade, relic, potion, state in panel:
            probs = score(actor, encoder, state)
            p = state["player"]
            rows.append(dict(version=version, event=state["event_id"][6:], deck=deck, relic_count=len(p["relics"]),
                             neutralize_plus=int(upgrade), hp=p["hp"], gold=p["gold"],
                             relic=relic, potion=potion, top=max(probs, key=probs.get), **probs))
        assert score(actor, encoder, panel[-1][-1]) == probs
    assert len(rows) == 840
    with Path(sys.argv[1]).open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
