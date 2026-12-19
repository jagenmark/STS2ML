"""Controlled offer and gold changes with v29440 EMA. CPU only."""
import csv
import sys
import tempfile
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import torch

from event_sensitivity import BASE, POWER, RELICS, PAIRS, RAN, model, score
from schema14_env import _Fast18b
from schema14_eval import budget

GOLD = (0, 50, 99, 100, 150, 180, 250, 500, 999)
PAIRED = PAIRS + [["BLOCK_POTION", "FIRE_POTION"], ["POISON_POTION", "STRENGTH_POTION"]]
DECKS = dict(original=POWER, poison=["DEADLY_POISON", "BOUNCING_FLASK", "NOXIOUS_FUMES"],
             matched=["BACKFLIP", "LEG_SWEEP", "FOOTWORK"], physical=["DASH", "LEG_SWEEP", "PREDATOR"])


def event(host, gold, deck, pots):
    host.reset("SENSITIVITY-A")
    host.request(dict(cmd="set_player", hp=50, gold=gold, deck=BASE + deck,
                      relics=["RING_OF_THE_SNAKE"] + RELICS, potions=pots))
    s = host.request(dict(cmd="enter_room", type="event", event=RAN))
    p = s["player"]
    assert p["gold"] == gold and p["hp"] == 50
    assert [c["id"][5:] for c in p["deck"]] == BASE + deck
    if deck in (DECKS["poison"], DECKS["matched"]):
        assert [(c["type"], c["cost"]) for c in p["deck"][-3:]] == [("Skill", 1), ("Skill", 2), ("Power", 1)], p["deck"][-3:]
    assert [c["id"][7:] for c in p["potions"]] == pots
    assert [c["id"][6:] for c in p["relics"]] == ["RING_OF_THE_SNAKE"] + RELICS
    assert all(not o["is_locked"] for o in s["options"])
    s["context"].update(act=2, act_name="Hive", floor=24)
    s["context"].pop("boss", None)
    return s


def panel(host, actor, encoder):
    for gold in GOLD:
        s = event(host, gold, POWER, PAIRS[0])
        assert s["options"][1]["text_key"].endswith(".GOLD")
        t = host.request(dict(cmd="action", action="choose_option", args={"option_index": 1}))
        print(gold, t.get("decision"), t.get("player", {}).get("gold"), len(t.get("player", {}).get("relics", [])), flush=True)
    for pair in PAIRED:
        for potion in pair:
            assert event(host, 180, POWER, [potion])["options"][0]["vars"]["Potion"] == potion + ".title"
        for label, deck in DECKS.items():
            budget()
            template = event(host, 180, deck, pair)
            for gold in GOLD:
                for relic in RELICS:
                    for potion in pair:
                        state = deepcopy(template)
                        state["player"]["gold"] = gold
                        for option in state["options"]:
                            option["vars"].update(Relic=relic + ".title", Potion=potion + ".title")
                        probs = score(actor, encoder, state)
                        yield dict(deck=label, gold=gold, relic=relic, potion=potion,
                                   top=max(probs, key=probs.get), **probs)


if __name__ == "__main__":
    assert not torch.version.cuda and not torch.version.hip
    torch.set_num_threads(1)
    budget()
    with tempfile.TemporaryDirectory() as tmp, closing(_Fast18b(Path(tmp), combat_v2=True)) as host:
        rows = list(panel(host, *model(29440)))
    assert len(rows) == 1728
    with Path(sys.argv[1]).open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
