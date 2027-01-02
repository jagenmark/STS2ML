"""An additive offline schema around a frozen S15 public decision.

No S16 key is inserted into an S15 row. All actions keep the exact order,
references, biases, bindings and mode of the student decision.
"""

from dataclasses import dataclass, field, replace
from functools import lru_cache
import hashlib
import json
from types import SimpleNamespace

from . import additions, encounters, events, paths, potions, public_codec, shop, travel
from .base import calc, calc_macro, manifest, projection
from .deck import FLAGS
from .history import History, combat

if "." in __package__:
    from ..schema14_actions import visit_actions
else:
    from schema14_actions import visit_actions

VERSION = "schema16.public-macro.v1"
CONTEXT_FIELDS = (
    *additions.CONTEXT_FIELDS,
    *travel.CONTEXT_FIELDS,
    *encounters.CONTEXT_FIELDS,
    *events.CONTEXT_FIELDS,
    *potions.CONTEXT_FIELDS,
)
ACTION_FIELDS = (
    *additions.ACTION_FIELDS,
    *shop.ACTION_FIELDS,
    *travel.ACTION_FIELDS,
    *encounters.ACTION_FIELDS,
    *events.ACTION_FIELDS,
    "drop.direct_combat",
)
CONTEXT_INDEX = {k: i for i, k in enumerate(CONTEXT_FIELDS)}
ACTION_INDEX = {k: i for i, k in enumerate(ACTION_FIELDS)}
_NAMES = {key: key for key in (*CONTEXT_FIELDS, *ACTION_FIELDS)}
if len(CONTEXT_INDEX) != len(CONTEXT_FIELDS) or len(ACTION_INDEX) != len(ACTION_FIELDS):
    raise RuntimeError("Aliased S16 columns")


@lru_cache(maxsize=1)
def contract():
    spec = dict(
        version=VERSION,
        base=manifest.manifest_hash(),
        game=manifest.GAME,
        context=CONTEXT_FIELDS,
        action=ACTION_FIELDS,
        rooms=encounters.ROOMS,
        cards=FLAGS,
        encoding="asinh/4 + presence/v1",
    )
    return hashlib.sha256(
        json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def commands(state):
    """For standalone decoded fixtures. Real lanes supply their original commands."""
    menu = []

    def add(kind, args, *refs, **meta):
        menu.append(SimpleNamespace(kind=kind, args=args))

    visit_actions(state, add, potion_extension=True)
    return tuple(menu)


def _check(row, index):
    for k, value in row.items():
        # Side tensors cast to binary32 before asinh. A finite wider input
        # can overflow that cast and turn even a zero projection into NaN.
        if (
            k not in index
            or not isinstance(value, (int, float))
            or not abs(value) <= 3.4028234663852886e38
        ):
            raise ValueError(f"Unknown or nonfinite S16 field {k}")


@dataclass(frozen=True)
class Decision:
    base: projection.Decision
    context: dict
    actions: tuple

    @property
    def macro(self):
        return self.base.macro

    def validate(self):
        if self.base.macro:
            if len(self.actions) != len(self.base.menu):
                raise ValueError("S16 actions lost legal alignment")
            codec = public_codec.load()
            if codec is not None and codec.valid_maps(
                self.context, self.actions, CONTEXT_INDEX, ACTION_INDEX
            ) is True:
                return self
            _check(self.context, CONTEXT_INDEX)
            for row in self.actions:
                _check(row, ACTION_INDEX)
        elif self.context or self.actions:
            raise ValueError("S16 features on a combat frame")
        return self

    def __reduce_ex__(self, protocol):
        # Only selected panel rows travel as Decisions. Let the pickle memo
        # share the contract strings, without retaining any mutable feature map.
        if (
            type(self) is Decision and self.base.macro and protocol >= 4
            and tuple(vars(self)) == ("base", "context", "actions")
        ):
            codec = public_codec.load()
            if codec is not None and type(self.actions) is tuple:
                context = codec.shared_keys(self.context, _NAMES)
                actions = tuple(codec.shared_keys(row, _NAMES) for row in self.actions)
                if context is not NotImplemented and all(r is not NotImplemented for r in actions):
                    return Decision, (self.base, context, actions)
        return super().__reduce_ex__(protocol)


@dataclass(frozen=True)
class Frame:
    """One public student view. Never pass a game save or a private teacher board."""

    state: dict
    actions: tuple | None = None
    source: dict | None = None
    layout: dict | None = None
    offers: tuple = ()
    facts: calc.Facts = field(default_factory=calc.Facts)
    mode: int = 1
    bias: tuple | None = None
    owner_facts: bool = False


def extend(base, state, history, source=None):
    if not base.macro:
        return Decision(base, {}, ())
    inventory = additions.Inventory.read(base)
    position = history.position(state)
    same = (
        history.map
        and history.visit
        and history.pools
        and position == (history.map.act, history.visit.floor)
    )
    context, actions = additions.describe(
        base,
        state,
        history.selector(state, source),
        inventory=inventory,
        dowsing=history.map.dowsing if same else None,
    )
    shop.describe(base, state, actions, history.merchant, inventory=inventory)
    player = state.get("player", {})
    number, _ = position
    if number is not None:
        context.update(history.drops.describe(number, player))
    if same:
        cards = inventory.deck if player.get("deck") is not None else None
        context.update(history.pools.describe())
        event = history.events.describe(history.pools.act, player, history.visit.floor, cards)
        context.update(event)
        shared, branches = history.map.describe(
            state, event, context.get("deck.upgrade_levels"),
            include_actions=any(c.kind == "select_map_node" for c in base.bindings),
        )
        context.update(shared)
        for action, cmd in zip(actions, base.bindings, strict=True):
            if cmd.kind != "select_map_node":
                continue
            branch = branches[paths.coord(cmd.args)]
            action.update(branch)
            action.update(history.pools.immediate(branch, context))
            # Direct fights only. Rewards inside a possible future event are
            # unknown and are not included in this per-destination term.
            if "next.Monster" in action:
                terms = [
                    (action["next." + room], context.get("drop." + key))
                    for room, key in (("Monster", "hallway"), ("Elite", "elite"), ("Boss", "boss"))
                ]
                if all(not p or q is not None for p, q in terms):
                    action["drop.direct_combat"] = sum(p * q for p, q in terms if p)
    return Decision(base, context, actions).validate()


class Lane:
    """A lane accepts observations and completed commands in chronological order."""

    def __init__(self, history=None, *, projector=projection.project):
        self.history = history or History.partial()
        self.projector = projector
        self.last = None

    @classmethod
    def new_game(cls, **kwargs):
        return cls(History.new_game(), **kwargs)

    @classmethod
    def restore(cls, prefix, **kwargs):
        return cls(History.restore(prefix), **kwargs)

    def reset(self, *, fresh=False):
        self.history = History.new_game() if fresh else History.partial()
        self.last = None

    def observe(self, frame, *, prepared=None, cache=None):
        # A failed publication must never leave the old command dispatchable.
        self.last = None
        state = frame.state
        self.history.observe(state, layout=frame.layout, offers=frame.offers)
        return self._project(frame, prepared=prepared, cache=cache)

    def _project(self, frame, *, prepared=None, cache=None):
        """Project one received frame. Paired owners align the teacher after receipt."""
        state = frame.state
        if state["decision"] == "game_over":
            self.last = None
            return None
        facts = frame.facts
        legacy = self.history.legacy
        if not frame.owner_facts and legacy and state["decision"] in ("map_select", "rest_site"):
            facts = replace(facts, memory=legacy.memory, boss=legacy.boss)
        menu = frame.actions
        if menu is None:
            menu = prepared.bindings if prepared is not None else commands(state)
        base = (
            prepared
            if prepared is not None
            else self.projector(
                state,
                menu,
                mode=frame.mode,
                selection_source=frame.source,
                event_bias=frame.bias,
                calculate=True,
                facts=facts,
                cache=cache,
            )
        )
        expected = calc_macro.filter_rest(
            state, menu, night_terrors=facts.night_terrors, mimicked=facts.mimicked
        )
        if (
            base.macro == combat(state)
            or base.mode != frame.mode
            or len(expected) != len(base.menu)
            or any(a is not b for a, b in zip(expected, base.bindings, strict=True))
        ):
            raise ValueError("S15 and S16 public command alignment failed")
        result = extend(base, state, self.history, frame.source)
        self.last = (frame, result)
        return result

    def advance(self, decision, index, after):
        if not self.last or self.last[1] is not decision:
            raise ValueError("Missing or stale public decision")
        if type(index) is not int or not 0 <= index < len(decision.base.bindings):
            raise ValueError("Invalid legal action index")
        frame, _ = self.last
        self.last = None
        self.history.advance(frame.state, decision.base, decision.context, index, after)

    def snapshot(self):
        return self.history.snapshot()
