"""Audit the S16 static tables against a local, decompiled v0.114 host.

This reads class declarations, not saves, encounter queues or run state.
The generated JSON is included for workers without a host source tree.
"""

import json
from pathlib import Path
import re

from .base import manifest

CATALOG = Path(__file__).with_name("rooms.json")
CARD_RULES = Path(__file__).with_name("card_rules.json")
ACTS = ("Overgrowth", "Underdocks", "Hive", "Glory")


def inspect_cards(root):
    """Reviewed v114 command calls and the structural flag checked by Nimble.

    A direct trigger proves a possible effect. Its absence cannot disprove
    effects from granted powers, generated cards or other hook paths.
    """
    catalog = {k[5:].replace("_", ""): k for k in manifest.CATALOG if k.startswith("CARD.")}
    gains, plain = [], set()
    commands = {
        "draw": ("CardPileCmd.Draw(",),
        "discard": ("CardCmd.Discard(",),
        "energy": ("PlayerCmd.GainEnergy(", "PowerCmd.Apply<EnergyNextTurnPower>("),
        "weak": ("PowerCmd.Apply<WeakPower>(",),
        "vulnerable": ("PowerCmd.Apply<VulnerablePower>(",),
        "poison": ("PowerCmd.Apply<PoisonPower>(",),
        "shivs": ("Shiv.CreateInHand(",),
    }
    direct = {metric: [] for metric in commands}
    for path in (Path(root) / "MegaCrit.Sts2.Core.Models.Cards").glob("*.cs"):
        key = catalog.get(path.stem.upper())
        if not key:
            continue
        text = path.read_text(encoding="utf-8-sig")
        # Mad Science's mutually exclusive riders are not identified by the
        # canonical card. Doubt weakens its owner, never an enemy.
        if key not in {"CARD.MAD_SCIENCE", "CARD.DOUBT"}:
            for metric, patterns in commands.items():
                if any(command in text for command in patterns):
                    direct[metric].append(key)
        if "override bool GainsBlock => true;" in text:
            gains.append(key)
        elif "override bool GainsBlock" not in text and re.search(r"class \w+ : CardModel\b", text):
            plain.add(key)
    unknown = set(catalog.values()) - set(gains) - plain
    return dict(
        game=manifest.GAME,
        gains_block=sorted(gains),
        unknown_block_flag=sorted(unknown),
        direct={k: sorted(v) for k, v in direct.items()},
    )


def inspect(root):
    def read(group, name):
        return (Path(root) / ("MegaCrit.Sts2.Core." + group) / (name + ".cs")).read_text(
            encoding="utf-8-sig"
        )

    def identity(family, name):
        prefix = family + "."
        (result,) = (
            key.removeprefix(prefix)
            for key in manifest.IDENTITIES
            if key.startswith(prefix) and key.split(".")[1].replace("_", "") == name.upper()
        )
        return result

    def members(body, family):
        return [identity(family.upper(), n) for n in re.findall(family + r"<(\w+)>\(\)", body)]

    shared = read("Models", "ModelDb").split(" AllSharedEvents =>")[1].split("}));")[0]
    out = dict(game=manifest.GAME, shared=members(shared, "Event"), acts={}, tags={}, monsters={})
    for act in ACTS:
        s = read("Models.Acts", act)
        events = s.split(" AllEvents =>")[1].split("});")[0]
        record = out["acts"][act] = dict(
            number=int(re.search(r"Index => (\d+);", s)[1]) + 1,
            weak_quota=int(re.search(r"NumberOfWeakEncounters => (\d+);", s)[1]),
            rooms=int(re.search(r"BaseNumberOfRooms => (\d+);", s)[1]),
            events=members(events, "Event"),
            weak=[],
            normal=[],
            elite=[],
        )
        encounters = s.split("GenerateAllEncounters()")[1].split("GetUnlockedAncients")[0]
        for name in re.findall(r"ModelDb\.Encounter<(\w+)>", encounters):
            model = read("Models.Encounters", name)
            room = re.search(r"RoomType => RoomType\.(\w+)", model)[1]
            if room == "Boss":
                continue
            if room not in ("Elite", "Monster"):
                raise ValueError(f"Unknown room type {room}")
            key = identity("ENCOUNTER", name)
            kind = (
                "elite" if room == "Elite" else ("weak" if "IsWeak => true" in model else "normal")
            )
            record[kind].append(key)
            if tags := re.findall(r"EncounterTag\.(\w+)", model):
                out["tags"][key] = sorted(tags)
            out["monsters"][key] = sorted(set(members(model, "Monster")))
    # RelicModel.IsTradable also checks live used-up and melted state.
    # Neither is inferred from rarity.
    relics = {
        k.split(".")[1].replace("_", ""): k.split(".")[1]
        for k in manifest.IDENTITIES
        if k.startswith("RELIC.")
    }
    trade, dynamic, unknown = [], [], set(relics.values())
    for path in (Path(root) / "MegaCrit.Sts2.Core.Models.Relics").glob("*.cs"):
        key = relics.get(path.stem.upper())
        if not key:
            continue
        text = path.read_text(encoding="utf-8-sig")
        rarity = re.search(r"Rarity => RelicRarity\.(\w+)", text)
        if not rarity or not re.search(r"class \w+ : RelicModel\b", text):
            continue
        unknown.remove(key)
        if (
            rarity[1] not in ("Starter", "Event", "Ancient")
            and "HasUponPickupEffect => true" not in text
            and "SpawnsPets => true" not in text
        ):
            trade.append(key)
            if "override bool IsUsedUp" in text:
                dynamic.append(key)
    out.update(trade=sorted(trade), dynamic=sorted(dynamic), unknown_trade=sorted(unknown))
    return out


if __name__ == "__main__":
    host = Path("artifacts/v114-parity-inspect")
    data = inspect(host)
    if data != json.loads(CATALOG.read_bytes()):
        raise SystemExit("S16 room tables differ from host")
    if inspect_cards(host) != json.loads(CARD_RULES.read_bytes()):
        raise SystemExit("S16 card evidence differs from host")
    print("Verified", len(data["monsters"]), "encounters in", len(data["acts"]), "acts")
