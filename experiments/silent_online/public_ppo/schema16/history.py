"""One lane's public prefix, including the first frame of nested combat menus.

A saved game by itself does not establish any past draw, skipped reward,
or previous map roll. Use partial() until an observed prefix is available.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
import hashlib
import json

from . import encounters, events, paths, potions, public_codec, shop, travel
from .base import manifest, routes

VERSION = "schema16.public-history.v1"


@lru_cache(maxsize=32)
def _names(cls):
    return tuple(f.name for f in fields(cls))


def _immutable_map(value):
    # Exact types only. Tuple subclasses and lists in decoded test fixtures
    # may expose changed descendants while keeping the same outer identity.
    return type(value) in (str, int) or (
        type(value) is tuple and all(map(_immutable_map, value))
    )


def combat(state):
    return bool(
        state.get("decision") == "combat_play"
        or state.get("combat_state")
        or state.get("in_combat")
    )


def event_name(state):
    name = state.get("event_id") or (state.get("combat_state") or {}).get("event_id") or ""
    return name.removeprefix("EVENT.") or None


def _parent(state):
    if combat(state):
        explicit = event_name(state)
        if explicit in events.NAMES:
            return explicit
        return encounters.event_parent(state)
    return None


def _context(state):
    nested = (state.get("combat_state") or {}).get("context") or {}
    outer = state.get("context") or {}
    if not nested:
        return outer
    for key in ("act", "floor", "act_name"):
        if key in nested and key in outer and nested[key] != outer[key]:
            raise ValueError("Nested combat position differs from its public parent")
    return nested | outer


def location(state):
    ctx = _context(state)
    return (ctx.get("act", state.get("act")), ctx.get("floor", state.get("floor")))


def _act_name(state, number):
    value = _context(state).get("act_name") or state.get("act_name")
    if value:
        if value in encounters.ACTS and encounters.ACTS[value]["number"] != number:
            raise ValueError("Public act number and name disagree")
        return value
    matches = [name for name, a in encounters.ACTS.items() if a["number"] == number]
    return matches[0] if len(matches) == 1 else None


@dataclass
class Visit:
    act: int
    floor: int
    origin: str | None
    event: str | None = None
    observed: bool = False
    scripted: bool = False
    eligible: tuple = ()
    statue: bool | None = None


@dataclass
class PendingReward:
    act: int
    floor: int
    room: str
    event: str | None
    statue: bool | None


@dataclass
class History:
    fresh: bool = False
    pools: encounters.Encounters | None = None
    map: travel.Travel | None = None
    events: events.Events = field(
        default_factory=lambda: events.Events(complete=False, act_complete=False)
    )
    drops: potions.Drops = field(default_factory=lambda: potions.Drops(raw=None))
    visit: Visit | None = None
    arrival: Visit | None = None
    reward: PendingReward | None = None
    merchant: shop.Pending | None = None
    replacement: str | None = None
    same_room: bool = False
    legacy: routes.RouteHistory | None = None

    @classmethod
    def new_game(cls):
        return cls(
            fresh=True, events=events.Events(), drops=potions.Drops(), legacy=routes.RouteHistory()
        )

    @classmethod
    def partial(cls):
        return cls()

    def position(self, state):
        """Only a dispatched command may establish a contextless submenu."""
        number, floor = location(state)
        anchor = self.arrival or self.visit
        if (
            self.same_room
            and anchor
            and state["decision"]
            in (
                "card_select",
                "card_reward",
                "bundle_select",
                "event_choice",
                "shop",
                "rest_site",
                "combat_play",
            )
        ):
            if number is None or floor is None:
                if number not in (None, anchor.act) or floor not in (None, anchor.floor):
                    raise ValueError("Nested choice contradicts the preceding public room")
                return anchor.act, anchor.floor
        return number, floor

    def _gap(self):
        """Retain observed lower bounds, invalidate unobserved draws and changes."""
        self.pools.hallway_known = self.pools.elite_known = False
        self.events.complete = self.events.act_complete = False
        self.events.exchangeable = set()
        self.map = travel.Travel.start(self.map.act, complete=False)
        self.drops.unknown()
        self.legacy = self.merchant = self.replacement = None
        self.same_room = False

    def _enter(self, state, number, floor):
        """A new act resets the room bags and ? odds, never the potion odds."""
        name = _act_name(state, number)
        old = self.map
        full = (number == 1 and self.fresh if not old else number == old.act + 1) and floor <= 1
        # A visible act opening establishes its fresh room bags. It cannot
        # prove that the *previous* act's omitted rewards were observed.
        continuous = full and (
            old is None
            or (self.visit is not None and self.visit.origin == "Boss" and self.visit.observed)
        )
        if not continuous:
            self.events.complete = False
            if old is not None:
                self.drops.unknown()
            else:
                self.drops.raw = None
            self.legacy = None
        self.fresh = False
        self.map = travel.Travel.start(number, full)
        if old is not None and continuous:
            self.map.compass_held = old.compass_held
            self.map.dowsing = old.dowsing
            self.map.dowsing_count = old.dowsing_count
        elif old is not None and full:
            self.map.compass_held = self.map.dowsing = self.map.dowsing_count = None
        self.events.enter(full)
        self.pools = encounters.Encounters.start(name, full)
        self.visit = self.arrival = self.merchant = self.replacement = None
        self.same_room = False

    def _new_offers(self, offers):
        """One observed fight can close once. Repeated receipts carry no new room evidence."""
        new = None
        for offer in offers:
            if not isinstance(offer, potions.Offer):
                raise TypeError("Expected a visible generated offer")
            if offer.key in self.drops.seen:
                self.drops.record(offer)
            elif new is not None and new != offer:
                # Reject an inconsistent batch before applying its first roll.
                raise ValueError("Contradictory combat reward receipts in one frame")
            else:
                new = offer
        return (new,) if new is not None else ()

    def _settle(self, offers, *, leaving, defeated=False):
        for offer in offers:
            r = self.reward
            if not r or (offer.act, offer.floor, offer.room) != (r.act, r.floor, r.room):
                raise ValueError("Offer does not match the observed combat")
            if offer.statue is not None and r.statue is not None and r.statue != offer.statue:
                raise ValueError("Contradictory pre-reward White Beast Statue status")
            self.drops.record(offer, event=r.event, forced=r.statue)
            self.reward = None
        if leaving and self.reward:
            r = self.reward
            if not defeated and potions.rolls(r.act, r.room, r.event) and r.statue is not True:
                self.drops.unknown()
            self.reward = None

    def observe(self, state, *, layout=None, offers=()):
        """Call before projection, including the first selector of a fight."""
        if offers:
            offers = self._new_offers(offers)
        number, floor = self.position(state)
        ctx = _context(state)
        fighting = combat(state)
        player = (state.get("combat_state") or state).get("player") or state.get("player") or {}
        if number is None or floor is None:
            self._settle(offers, leaving=not fighting)
            if self.legacy is not None and state["decision"] not in ("game_over", "combat_play"):
                self.legacy.observe(state)
            return
        if self.visit and (number, floor) < (self.visit.act, self.visit.floor):
            raise ValueError("Prefix rewound without a reset or restore")
        moved = self.visit is None or (number, floor) != (self.visit.act, self.visit.floor)
        # RunSimulator checks death before GenerateCombatRewards. A terminal
        # without an explicit loss still cannot distinguish a missed offer.
        defeated = (
            state["decision"] == "game_over"
            and state.get("victory") is False
            and player.get("hp") == 0
        )
        if self.reward is not None:
            self._settle(offers, leaving=moved or not fighting, defeated=defeated and not moved)
            offers = ()
        if self.map is None or self.map.act != number:
            self._enter(state, number, floor)
        elif self.pools.act is None and (name := _act_name(state, number)):
            self.pools.identify(name)
        elif ctx.get("act_name") and ctx["act_name"] != self.pools.act:
            raise ValueError("Public act identity changed without a reset")
        if moved and self.visit and not self.arrival:
            # Missing commands may conceal a fight, reward or event. Keep
            # observed identities but never infer draws from the saved room.
            self._gap()
        if (
            not moved
            and self.visit.observed
            and state["decision"] == "combat_play"
            and not offers
            and layout is None
        ):
            # Opening rosters and offers are the only combat observations we
            # consume. Resources refresh on the next public macro decision.
            return
        parent = _parent(state) if not self.visit or moved or not self.visit.observed else None
        if moved:
            if self.arrival and (self.arrival.act, self.arrival.floor) != (number, floor):
                raise ValueError("Public destination differs from dispatched command")
            origin = "Ancient" if floor == 1 and not fighting else ctx.get("room_type")
            if parent or state.get("from_event"):
                origin = "Event"
            unresolved_question = self.arrival is not None and self.arrival.origin is None
            self.visit = self.arrival or Visit(number, floor, origin)
            self.arrival = None
            if unresolved_question:
                # The destination of a ? was not publicly resolved. No
                # possible elite or boss could have consumed those bags.
                self.pools.hallway_known = False
                self.events.observe(None)
                self.drops.unknown()
        visit = self.visit
        if (
            not fighting
            and not offers
            and not visit.observed
            and state["decision"] == "event_choice"
            and event_name(state) in encounters.SCRIPTED_EVENTS
            and player.get("relics") is not None
        ):
            # Only a pre-combat event prompt is evidence. A card reward can
            # already display a newly auto-collected White Beast Statue.
            visit.statue = potions.statue(player)
        if self.legacy is not None and state["decision"] not in ("game_over", "combat_play"):
            self.legacy.observe(state)
        self.map.sync(state, layout)
        if ctx.get("room_type") == "Shop":
            self.map.memory = replace(self.map.memory, shop=True)
        name = parent or event_name(state)
        if (
            name
            and name != "POTION_KEEP"
            and visit.event is None
            and visit.origin in ("Event", "Ancient")
        ):
            visit.event = name
            if visit.origin == "Ancient":
                self.events.ancient = name
            elif visit.origin == "Event":
                self.events.observe(name, {"event.eligible." + k: 1 for k in visit.eligible})
                visit.origin = "Event"
        if (
            visit.origin == "Event"
            and not visit.event
            and (fighting or offers or state["decision"] == "map_select")
        ):
            self.events.observe(None)
        if not visit.observed:
            room = ctx.get("room_type")
            if room not in ("Monster", "Elite", "Boss"):
                room = visit.origin
            scripted = bool(
                visit.origin in ("Ancient", "Event")
                or visit.event
                or parent
                or state.get("from_event")
            )
            # A generated receipt can be the first public evidence of a
            # scripted fight. The host can return to its Event parent before
            # another player command. Never debit the hallway bag for this.
            captured_script = (
                bool(offers)
                and visit.origin == "Event"
                and (visit.event is None or visit.event in encounters.SCRIPTED_EVENTS)
            )
            if scripted and (fighting or captured_script) and room in ("Elite", "Boss"):
                raise ValueError("Scripted combat contradicts the public room type")
            if (
                scripted
                and (fighting or captured_script)
                and room not in ("Monster", "Elite", "Boss")
            ):
                # The public parent may stay Event on nested selectors. The
                # standard v114 scripted combat encounters are Monster rooms.
                room = "Monster"
            combat_room = room in ("Monster", "Elite", "Boss")
            finished = bool(
                offers or state["decision"] in ("card_reward", "map_select", "game_over")
            )
            if (
                fighting
                or captured_script
                or (finished and combat_room and visit.origin in ("Monster", "Elite", "Boss"))
            ):
                visit.scripted = scripted
                if not visit.scripted:
                    self.pools.observe(room, state if fighting else {})
                visit.observed = True
                if fighting and player.get("relics") is not None:
                    visit.statue = potions.statue(player)
                if combat_room:
                    event = visit.event or parent or (potions.UNKNOWN_EVENT if scripted else None)
                    self.reward = PendingReward(number, floor, room, event, visit.statue)
        self._settle(offers, leaving=not fighting, defeated=defeated)

    def advance(self, state, base, context, index, after):
        """Called only after the actual command, with the resulting public frame."""
        cmd = base.bindings[index]
        same_room = (
            cmd.kind != "select_map_node"
            and self.visit is not None
            and self.position(state) == (self.visit.act, self.visit.floor)
            and None in location(after)
            and after["decision"] != "game_over"
        )
        replacement = None
        if (
            cmd.kind == "choose_option"
            and event_name(state) == "WOOD_CARVINGS"
            and after.get("decision") == "card_select"
        ):
            option = base.board[base.refs[index][0]]
            target = {c.identity for c in option.children if c.role == "event_gain_item"}
            if len(target) == 1 and target <= {"CARD.PECK", "CARD.TORIC_TOUGHNESS"}:
                replacement = target.pop()
        if cmd.kind == "select_map_node" and self.map:
            # Stage both cursors. A rejected destination must leave the
            # last verified public prefix intact, including S15 route odds.
            future = replace(self.map)
            legacy = copy(self.legacy)
            if legacy is not None:
                legacy.advance(state, cmd, after)
            point = paths.coord(cmd.args)
            (kind,) = (c["type"] for c in state["choices"] if paths.coord(c) == point)
            outcome = _context(after).get("room_type")
            if kind == "Unknown":
                if (
                    event_name(after) in events.NAMES
                    or _parent(after)
                    or after.get("from_event")
                    or (
                        outcome not in routes.ROOMS
                        and after.get("decision") == "event_choice"
                        and event_name(after) != "POTION_KEEP"
                    )
                ):
                    outcome = "Event"
                elif outcome not in routes.ROOMS and after["decision"] == "shop":
                    outcome = "Shop"
                elif (
                    outcome not in routes.ROOMS
                    and combat(after)
                    and encounters.recognize(after) in encounters.HALLS
                ):
                    outcome = "Monster"
                elif outcome not in routes.ROOMS:
                    outcome = None
            future.advance(state["player"], point, kind, outcome)
            act, floor = location(after)
            if (
                None in (act, floor)
                and after["decision"] != "game_over"
                and self.visit
                and self.visit.floor == point[0]
            ):
                # RunManager.EnterMapCoordInternal sets ActFloor = row + 1.
                # This supplies a chronology anchor, never a new S15 field.
                if act not in (None, self.map.act) or floor not in (None, point[0] + 1):
                    raise ValueError("Destination contradicts the public map")
                act, floor = self.map.act, point[0] + 1
                same_room = True
            if act == self.map.act and floor is not None:
                if self.visit and floor <= self.visit.floor:
                    raise ValueError("Map command did not advance")
                if self.visit and floor != self.visit.floor + 1:
                    raise ValueError("Map command skipped a public floor")
                current = tuple(k for k in events.NAMES if context.get("event.eligible." + k))
                self.arrival = Visit(
                    act,
                    floor,
                    outcome if kind == "Unknown" else kind,
                    eligible=current,
                    statue=potions.statue(state["player"]),
                )
            self.map, self.legacy = future, legacy
            self.merchant = None
        self.same_room, self.replacement = same_room, replacement
        if after.get("decision") == "card_select" and not combat(after):
            if state["decision"] == "shop":
                self.merchant = shop.pending(base, index)
            elif not after.get("subset_progress"):
                self.merchant = None
        else:
            self.merchant = None

    def selector(self, state, source):
        """Bind the preceding public option on the S16 side only."""
        source = source or state.get("selection_source") or {}
        if (
            self.replacement is not None
            and state["decision"] == "card_select"
            and source.get("id") == "EVENT.WOOD_CARVINGS"
            and source.get("entry") == "FromDeckGeneric"
        ):
            if source.get("result_id", self.replacement) != self.replacement:
                raise ValueError("Wood Carvings target contradicts the selected option")
            return dict(source, result_id=self.replacement)
        return source

    def _payload(self):
        """A transient view for immediate canonical serialization."""
        def data(obj):
            # Use declared public fields only. The result remains private to
            # this call and is serialized before any references can escape.
            if obj is None:
                return None
            return {key: getattr(obj, key) for key in _names(type(obj))}

        ev = data(self.events)
        ev["seen"] = sorted(ev["seen"])
        if ev["exchangeable"] is not None:
            ev["exchangeable"] = sorted(ev["exchangeable"])
        route = data(self.map)
        if route is not None:
            route["memory"] = data(self.map.memory)
        merchant = data(self.merchant)
        if merchant is not None:
            merchant["stock"] = [data(item) for item in self.merchant.stock]
        legacy = None
        if self.legacy:
            legacy = dict(
                act=self.legacy.act,
                compass=self.legacy.compass,
                boss=self.legacy.boss,
                memory=data(self.legacy.memory),
            )
        return dict(
            version=VERSION,
            game=manifest.GAME,
            fresh=self.fresh,
            pools=data(self.pools),
            map=route,
            events=ev,
            drops=data(self.drops),
            visit=data(self.visit),
            arrival=data(self.arrival),
            reward=data(self.reward),
            merchant=merchant,
            replacement=self.replacement,
            same_room=self.same_room,
            legacy=legacy,
        )

    def _encoded(self):
        return _encode(self._payload())

    def digest(self):
        # Retain only one entry per history. Every mutable field is encoded on
        # each access. Only the deeply immutable, usually much larger, topology
        # may be excluded from a comparison. Hash the original bytes on a miss.
        topology = self.map.topology if self.map is not None else ()
        previous = getattr(self, "_memo", None)
        if previous is None or previous[0] is not topology:
            if not _immutable_map(topology):
                self._memo = None
                return _digest(self._payload())
        codec = public_codec.load()
        if codec is None:
            payload = self._payload()
            if payload["map"] is not None:
                del payload["map"]["topology"]
            remainder = _encode(payload)
        else:
            remainder = codec.history_state(
                (VERSION, manifest.GAME, self), _history_layout(), topology
            )
            if remainder is NotImplemented:
                self._memo = None
                return _digest(self._payload())
        if previous is not None and previous[0] is topology and previous[1] == remainder:
            return previous[2]
        if codec is None:
            if payload["map"] is not None:
                payload["map"]["topology"] = topology
        else:
            payload = self._payload()
        # A map can span hundreds of decisions. Reuse its canonical JSON
        # only for the same deeply immutable tuple. Rebuild the rest even
        # when only a single nested value changed.
        encoded = previous[3] if previous is not None and previous[0] is topology else None
        if topology and payload["map"] is not None and payload["map"]["topology"] is topology:
            if encoded is None:
                encoded = _encode(topology)
            route = payload["map"]
            route["topology"] = ()
            raw = _encode(payload)
            marker = b'"topology":[]'
            if raw.count(marker) == 1:
                raw = raw.replace(marker, b'"topology":' + encoded, 1)
                digest = hashlib.sha256(raw).hexdigest()
            else:
                route["topology"] = topology
                digest = _digest(payload)
        else:
            digest = _digest(payload)
        self._memo = topology, remainder, digest, encoded
        return digest

    def snapshot(self):
        raw = self._encoded()
        return {"payload": json.loads(raw), "sha256": hashlib.sha256(raw).hexdigest()}

    @classmethod
    def restore(cls, saved):
        if saved is None:
            return cls.partial()
        if not isinstance(saved, dict) or not isinstance(saved.get("payload"), dict):
            raise ValueError("Invalid S16 public prefix")
        payload = saved["payload"]
        if (
            set(saved) != {"payload", "sha256"}
            or payload.get("version") != VERSION
            or payload.get("game") != manifest.GAME
            or _digest(payload) != saved["sha256"]
        ):
            raise ValueError("Invalid S16 public prefix")
        # Deserialize into detached lists. Never share a mutable prefix between lanes.
        data = json.loads(_encode(payload))

        def memory(row):
            if row:
                if row["odds"] is not None:
                    row["odds"] = tuple(row["odds"])
                return routes.Memory(**row)
            return None

        def visit(row):
            if row:
                row["eligible"] = tuple(row["eligible"])
                return Visit(**row)
            return None

        ev = data["events"]
        ev["seen"] = set(ev["seen"])
        if ev["exchangeable"] is not None:
            ev["exchangeable"] = set(ev["exchangeable"])
        result = cls(
            fresh=data["fresh"],
            events=events.Events(**ev),
            drops=potions.Drops(**data["drops"]),
            visit=visit(data["visit"]),
            arrival=visit(data["arrival"]),
            replacement=data["replacement"],
            same_room=data["same_room"],
        )
        if row := data["map"]:
            row["memory"] = memory(row["memory"])
            if row["current"] is not None:
                row["current"] = tuple(row["current"])
            row["topology"] = tuple(
                (tuple(key), kind, tuple(map(tuple, targets)))
                for key, kind, targets in row["topology"]
            )
            result.map = travel.Travel(**row)
        if row := data["pools"]:
            result.pools = encounters.Encounters(**row)
        if row := data["reward"]:
            result.reward = PendingReward(**row)
        if row := data["merchant"]:
            row["stock"] = tuple(shop.Stock(**s) for s in row["stock"])
            result.merchant = shop.Pending(**row)
        if row := data["legacy"]:
            legacy = result.legacy = routes.RouteHistory()
            legacy.act, legacy.compass, legacy.boss = row["act"], row["compass"], row["boss"]
            legacy.memory = memory(row["memory"])
        if result.snapshot() != saved:
            raise ValueError("Unexpected public history fields")
        return result


@lru_cache(maxsize=1)
def _history_layout():
    # Include every declared field. RouteHistory is the only non-dataclass
    # and has precisely these four public members in _payload.
    classes = (
        History, Visit, PendingReward, travel.Travel, routes.Memory, events.Events,
        encounters.Encounters, potions.Drops, shop.Pending, shop.Stock,
    )
    result = {cls: (i, *_names(cls)) for i, cls in enumerate(classes)}
    result[routes.RouteHistory] = (len(classes), "act", "compass", "boss", "memory")
    return result


def _encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _digest(data):
    return hashlib.sha256(_encode(data)).hexdigest()
