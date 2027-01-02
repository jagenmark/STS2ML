"""Infer PotionRewardOdds transitions from generated public reward counts."""

from dataclasses import dataclass, field
import struct

CONTEXT_FIELDS = tuple(
    "drop." + k
    for k in (
        "known",
        "raw",
        "hallway",
        "elite",
        "boss",
        "forced",
        "observed",
        "rolled",
        "hits",
        "extras",
        "missed",
        "latest_offers",
        "latest_rolled",
        "latest_hit",
    )
)
_ROOMS = ("Monster", "Elite", "Boss")
UNKNOWN_EVENT = "unidentified-scripted-combat"


def f32(n):
    return struct.unpack("<f", struct.pack("<f", n))[0]


@dataclass(frozen=True)
class Offer:
    act: int
    floor: int
    room: str
    potions: int
    statue: bool | None = None

    def __post_init__(self):
        if (
            type(self.act) is not int
            or self.act not in (1, 2, 3)
            or type(self.floor) is not int
            or self.floor < 1
            or type(self.potions) is not int
            or self.potions < 0
            or (self.statue is not None and type(self.statue) is not bool)
            or self.room not in _ROOMS
        ):
            raise ValueError("Bad public potion offer")

    @property
    def key(self):
        return f"{self.act}/{self.floor}/{self.room}"

    @classmethod
    def read(cls, row):
        if type(row) is not dict or type(row.get("version")) is not int:
            raise ValueError("Bad public reward contract")
        fields = {"version", "act", "floor", "room", "potions"}
        if row["version"] == 2 and type(row.get("statue")) is bool:
            fields.add("statue")
        elif row["version"] != 1:
            raise ValueError("Bad public reward contract")
        if set(row) != fields:
            raise ValueError("Bad public reward contract")
        return cls(row["act"], row["floor"], row["room"], row["potions"], row.get("statue"))


def statue(player):
    if player.get("relics") is None:
        return None
    held = any(
        r["id"] == "RELIC.WHITE_BEAST_STATUE"
        and not r.get("is_used_up")
        and r.get("status") not in ("UsedUp", "Disabled")
        for r in player["relics"]
    )
    # ToyBox.AfterCombatEnd can disable a wax statue before reward generation.
    # The status is public at generation. Wax identity need not be public.
    if held and any(
        r["id"] == "RELIC.TOY_BOX"
        and not r.get("is_used_up")
        and r.get("status") != "Disabled"
        and (not r.get("show_counter", True) or r.get("counter") not in (0, 1))
        for r in player["relics"]
    ):
        return None
    return held


def rolls(act, room, event):
    return room in _ROOMS and not (room == "Boss" and act == 3) and event != "BATTLEWORN_DUMMY"


@dataclass
class Drops:
    raw: float | None = f32(0.4)
    seen: dict = field(default_factory=dict)
    rolled: int = 0
    hits: int = 0
    extras: int = 0
    missed: int = 0
    latest: dict = field(default_factory=dict)

    def unknown(self, *, offers=None):
        self.raw = None
        self.missed += 1
        self.latest = {} if offers is None else {"latest_offers": offers}

    def record(self, offer, *, event=None, forced=False):
        """One reward set per completed combat, independent of subsequent menus.

        event is the *public parent* at this floor. forced comes from the
        pre-reward player state. A newly awarded statue is too late.
        """
        key = offer.key
        proof = offer.potions
        if offer.statue is not None:
            forced = offer.statue
            proof = [offer.potions, offer.statue]
        if key in self.seen:
            if self.seen[key] != proof:
                raise ValueError("Contradictory public reward observations")
            return
        self.seen[key] = proof
        self.latest = {"latest_offers": offer.potions}
        if not rolls(offer.act, offer.room, event):
            self.latest["latest_rolled"] = 0
            return
        if event == UNKNOWN_EVENT:
            # One offer could be Punch Off's guaranteed extra alone.
            if forced:
                self.latest["latest_rolled"] = 0
            else:
                self.unknown(offers=offer.potions)
            return
        extra = int(event == "PUNCH_OFF")
        self.extras += extra
        result = offer.potions - extra
        if result not in (0, 1) or forced is None or (forced and not result):
            self.unknown(offers=offer.potions)
            return
        self.latest["latest_rolled"] = int(not forced)
        if forced:
            return
        self.latest["latest_hit"] = result
        self.rolled += 1
        self.hits += result
        if self.raw is not None:
            # Host stores an unclamped float. Only the effective probability
            # is clipped. For example elite successes can drive raw below 0.
            p = self.probability(offer.room)
            if (not result and p == 1) or (result and p == 0):
                self.unknown(offers=offer.potions)
            else:
                self.raw = f32(self.raw + f32(-0.1 if result else 0.1))

    def probability(self, room, forced=False):
        if forced:
            return 1.0
        if self.raw is None or forced is None:
            return None
        return min(1.0, max(0.0, f32(self.raw + (0.125 if room == "Elite" else 0))))

    def describe(self, act, player):
        forced = statue(player)
        data = dict(
            self.latest,
            known=int(self.raw is not None),
            observed=len(self.seen),
            rolled=self.rolled,
            hits=self.hits,
            extras=self.extras,
            missed=self.missed,
        )
        if self.raw is not None:
            data["raw"] = self.raw
        if forced is not None:
            data["forced"] = int(forced)
        for key, room in (("hallway", "Monster"), ("elite", "Elite"), ("boss", "Boss")):
            value = self.probability(room, forced) if rolls(act, room, None) else 0
            if value is not None:
                data[key] = value
        return {"drop." + k: v for k, v in data.items()}
