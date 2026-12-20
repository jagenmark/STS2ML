"""Decoded public state -> one owner-local tree forest and ordered legal menu.

Commands and engine addresses are external metadata. Calc consumes the typed
forest before tensorization. No information is recovered from a pooled teacher.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from typing import Callable, Mapping

if "." in __package__:
    from ..schema14_actions import encode_actions
else:
    from schema14_actions import encode_actions

from .manifest import (
    events,
    PILES,
    schema,
    MAIN,
    LAYOUTS,
    ENUMS,
    VERBS,
    REFERENCES,
    VOCAB,
    ITEM_VARS,
    EXPORT,
    IDENTITIES,
    CATALOG,
    public,
)
from .dispatch import current, replace, scoped
from .static_prior import StaticPrior, priors
from .staging import Sparse, flags


@dataclass(frozen=True)
class Record:
    role: str
    tags: tuple[int, ...]
    live: Sparse
    prior: StaticPrior | None = None
    children: tuple[Record, ...] = ()
    relation: str | None = None
    target: int | None = None
    # Audit metadata only. Never staged or used as an actor feature.
    reasons: tuple[str, ...] = ()

    @property
    def fields(self):
        names = LAYOUTS[self.live.layout_id].fields
        if (fast := current.get()) is not None:
            return fast.native.fields(names, self.live.pairs)
        return {names[j]: x for j, x in self.live.pairs}

    @property
    def identity(self):
        return self.prior.identity if self.prior else None

    @property
    def extra(self):
        return self.role in ("overflow", "prior")

    def public_key(self):
        """A stable multiset ordering, independent of host addresses and prior floats."""
        return (
            self.identity or "",
            self.prior.level if self.prior else 0,
            self.tags,
            self.live.layout_id,
            self.live.pairs,
            self.live.mask,
            tuple(sorted(c.public_key() for c in self.children if c.role != "prior")),
        )

    def walk(self, depth=0):
        if depth > 2:
            raise ValueError("Ownership depth exceeds two")
        yield self
        for child in self.children:
            yield from child.walk(depth + 1)


@dataclass(frozen=True)
class Decision:
    board: tuple[Record, ...]
    menu: tuple[Record, ...]
    refs: tuple[tuple[int, int], ...]
    bindings: tuple
    macro: bool
    event_bias: tuple[float, ...]
    mode: int = 1

    def validate(self):
        n = len(self.menu)
        if (
            not self.board
            or not n
            or (n > 1024 and any(r.role == "select_cards" for r in self.menu))
            or type(self.macro) is not bool
            or self.mode not in (0, 1)
            or not n == len(self.refs) == len(self.bindings) == len(self.event_bias)
            or not all(math.isfinite(b) for b in self.event_bias)
        ):
            raise ValueError("Invalid owner or menu alignment")
        for record in (*self.board, *self.menu):
            if record.extra or record.target is not None:
                raise ValueError("Invalid root")
            for child in record.walk():
                if child.extra and child.children:
                    raise ValueError("Extra rows must be leaves")
                if any(type(t) is not int or not 1 <= t <= len(VOCAB) for t in child.tags):
                    raise ValueError("Out-of-domain public tag")
                j = child.target
                if child.role == "preview" or j is not None:
                    if (
                        child.role != "preview"
                        or type(j) is not int
                        or not 0 <= j < len(self.board)
                        or self.board[j].role != "enemy"
                        or record.role == "enemy"
                    ):
                        raise ValueError("Invalid owner-local target link")
        for action, pair, cmd in zip(self.menu, self.refs, self.bindings, strict=True):
            if action.role not in VERBS or action.role != cmd.kind or len(pair) != 2:
                raise ValueError("Invalid menu row")
            for j in pair:
                if (
                    type(j) is not int
                    or not -1 <= j < len(self.board)
                    or (j >= 0 and self.board[j].role in ("history", "past_enemy"))
                ):
                    raise ValueError("Invalid local reference")
            first, second = REFERENCES[action.role]
            a, b = (self.board[j].role if j >= 0 else None for j in pair)
            if a != first or b not in second or (pair[0] >= 0 and pair[0] == pair[1]):
                raise ValueError("Wrong reference role or repeated referent")
        return self


@dataclass(frozen=True)
class Forecast:
    move: str
    intent: str
    fields: Mapping[str, int | float]


@dataclass(frozen=True)
class Hooks:
    """Phase 1B returns None for unknown forecasts, () for a proven empty set.

    Calc returns a new decision with aligned references and bindings. Use
    enrich() for closed numeric groups, e.g. calc.hp_loss or calc.valid.
    """

    forecast: Callable[[Mapping, int], tuple[Forecast, ...] | None] | None = None
    calc: Callable[[Decision], Decision] | None = None


def tag(path, value):
    try:
        return VOCAB[f"{path}:{value}"]
    except KeyError as exc:
        raise ValueError(f"Unknown public {path}={value!r}") from exc


def numeric(role, fields, *, width=128):
    if width == 128 and (fast := current.get()) is not None and isinstance(fields, dict):
        return fast.numeric(role, fields)
    layouts, primary, index = schema(width)
    pages = defaultdict(list)
    main = primary[role]
    for k, x in fields.items():
        if (role, k) not in index:
            raise ValueError(f"Unknown scalar {role}.{k}")
        if x is None:
            continue
        if type(x) not in (int, float, bool) or not math.isfinite(x):
            raise ValueError(f"Invalid scalar {role}.{k}")
        layout, j = index[role, k]
        pages[layout.layout_id].append((j, int(x) if type(x) is bool else x))
    live = Sparse(
        main.layout_id,
        tuple(sorted(pages.pop(main.layout_id, ()))),
        flags(main, {k: v for k, v in fields.items() if v is not None}),
    )
    overflow = []
    for lid, pairs in sorted(pages.items()):
        layout = layouts[lid]
        overflow.append(
            Record(
                "overflow",
                (
                    tag("role", "overflow"),
                    tag("role" if role not in VERBS else "verb", role),
                    tag("page", f"{layout.group}.{layout.page}"),
                ),
                Sparse(lid, tuple(sorted(pairs))),
            )
        )
    return live, overflow


def record(
    role, fields=None, *, identity=None, relation=None, categories=(), children=(), target=None
):
    fields = fields or {}
    tags = [tag("verb" if role in VERBS else "role", role)]
    if relation:
        tags.append(tag("relation", relation))
    tags.extend(tag(k, v) for k, v in categories if v is not None)
    if len(set(tags)) != len(tags):
        raise ValueError("Duplicate record tag")
    live, extras = numeric(role, fields)
    prior = None
    if identity is not None:
        tags.append(tag("id", identity))
        prior, *extra = priors(identity, fields.get("upgrades", 0))
        for p in extra:
            extras.append(
                Record(
                    "prior",
                    (tag("role", "prior"), tag("static", p.group)),
                    Sparse(MAIN["prior"].layout_id, ()),
                    p,
                )
            )
    root = Record(
        role, tuple(sorted(tags)), live, prior, tuple(children) + tuple(extras), relation, target
    )
    if any(c.children for child in root.children for c in child.children):
        raise ValueError("Depth-2 leaves cannot emit children")
    return root


def enrich(row, fields, children=()):
    values = row.fields
    for child in row.children:
        if child.role == "overflow":
            values.update(child.fields)
    if values.keys() & fields.keys():
        raise ValueError("Calc field collision")
    live, extra = numeric(row.role, values | fields)
    return replace(
        row,
        live=live,
        children=tuple(c for c in row.children if c.role != "overflow")
        + tuple(children)
        + tuple(extra),
    )


def calc_fields(row, values, *, current_hp=None):
    """Attach verified Phase 1B values. Unknown quantities stay absent."""
    data = {"calc." + k: v for k, v in values.items() if v is not None}
    if "calc.hp_loss" in data:
        if current_hp is None:
            raise ValueError("Loss projection requires starting HP")
        data["calc.hp_loss_ratio"] = data["calc.hp_loss"] / max(1, current_hp)
    return enrich(row, data)


# Display labels are accepted only in the declared family, with no first-match fallback.
LABELS = defaultdict(set)
for key, title in EXPORT["titles"].items():
    if key in IDENTITIES:
        LABELS[title].add(key)
for key in IDENTITIES:
    family, name = key.split(".", 1)
    LABELS[name].add(key)
    if family in ("ORB", "INTENT"):
        LABELS["".join(w.title() for w in name.removesuffix("_ORB").split("_"))].add(key)


def resolve(value, *families):
    if not isinstance(value, str):
        raise ValueError("Expected public model ID")
    name = value.removesuffix(".title")
    choices = {name} if name in IDENTITIES else LABELS.get(name, ())
    matches = [k for k in choices if not families or k.partition(".")[0] in families]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous identity {value!r}")
    return matches[0]


def pick(raw, names):
    return {k: raw[k] for k in names if raw.get(k) is not None}


def cats(raw, names):
    return list(pick(raw, names.split()).items())


# Never use localized prose, storage order, instance handles or hidden state.
EXTERNAL = set(
    """index instance_id guid deck_index save_id handle seed private rng rng_state future_ids
hidden_draw_order save act_list future_rewards schema12_end_combat_hp schema12_enemy_hp_loss schema12_target_index schema12_legacy_repeat next_roll target_index card_index
potion_index relic_index bundle_index name title description visible""".split()
)


ROOT_KEYS = set(
    """type decision context player victory abandoned act3_boss1_cleared act act_name floor
hand enemies round energy max_energy stars max_stars orb_slots orbs osty player_powers
draw_pile discard_pile exhaust_pile play_pile draw_pile_count discard_pile_count exhaust_pile_count play_pile_count
pile_order combat_state public_combat_history observation_version in_combat
choices current_coord options cards relics potions bundles card_removal_cost card_removal_available
event_id event_name can_leave can_skip min_select max_select card_selection selection_source
from_event gold_earned reward_alternatives prompt map_rows map_boss known_draw observed_history
subset_progress selection_purpose targets""".split()
)


def check(raw, keys):
    if unknown := raw.keys() - set(keys) - EXTERNAL:
        raise ValueError(f"Unclassified public paths: {sorted(unknown)}")


def displayed_item(value, family, board=()):
    """The host appends a visible + to upgraded card names in event variables."""
    attrs = {}
    if family == "CARD" and isinstance(value, str):
        if value.endswith("+"):
            value = value[:-1]
            attrs = {"upgrades": 1}
        if value in ("Strike", "Defend"):
            # Multiple classes share the same localized title. Only a unique public
            # deck match can disambiguate a displayed basic card in an event.
            matches = {
                r.identity for r in board if r.role == "deck" and r.identity in LABELS[value]
            }
            if len(matches) == 1:
                return matches.pop(), attrs
    return resolve(value, family), attrs


def dynamic(raw, prefix="vars", *, items=None, categories=None, board=()):
    fields = {}
    seen = set()
    for key, x in (raw or {}).items():
        name = key.lower()
        if name in ("rng", "seed", "private"):
            continue
        if name in seen:
            raise ValueError("DynamicVar collision")
        seen.add(name)
        path = prefix + "." + name
        if isinstance(x, str) and prefix == "vars" and items is not None:
            if name in ITEM_VARS:
                if x in ("TOY_BOX.waxRelicPrefix", "Potion", "Relic"):
                    fields["missing_item"] = True
                    continue
                ident, attrs = displayed_item(x, ITEM_VARS[name], board)
                items.append(record("binding", attrs, identity=ident, relation=path))
            elif name in ("type", "rarity"):
                categories.append((name, x.split(".")[-1].title()))
            else:
                if name in ("currentdishtitle", "lastdishtitle") and x.startswith(
                    "ENDLESS_CONVEYOR.DISHES."
                ):
                    x = x.split(".")[2].replace("_", " ").title()
                if path not in ENUMS:
                    raise ValueError(f"Unknown string {path}")
                categories.append((path, x))
        else:
            fields[path] = x
    return fields


def health(raw):
    f = pick(raw, ("hp", "max_hp", "block"))
    if "hp" in f and "max_hp" in f:
        f["hp_fraction"] = f["hp"] / max(1, f["max_hp"])
    return f


def powers(raw, role):
    for power in raw or ():
        if not power.get("visible", True):
            continue
        check(power, (*MAIN[role].fields, "id", "vars", "status"))
        fields = pick(power, MAIN[role].fields) | dynamic(power.get("vars"))
        yield record(
            role, fields, identity=resolve(power["id"], "POWER"), categories=cats(power, "status")
        )


def enemy(raw, age=None, round_=None, forecast=None):
    role = "past_enemy" if age is not None else "enemy"
    check(raw, (*MAIN[role].fields, "id", "intents", "powers"))
    fields = pick(raw, MAIN[role].fields) | health(raw)
    fields["targetable"] = bool(
        raw.get("targetable", True) and raw.get("hp", 1) > 0 and not raw.get("is_reviving")
    )
    children = list(powers(raw.get("powers"), "enemy_power"))
    for rank, intent in enumerate(raw.get("intents") or (), 1):
        check(intent, (*MAIN["intent"].fields, "type"))
        children.append(
            record(
                "intent",
                dict(pick(intent, MAIN["intent"].fields), rank=rank),
                identity=resolve(intent["type"], "INTENT"),
            )
        )
    if age is not None:
        fields.update(age=age, round=round_)
    else:
        fields["forecast_valid"] = forecast is not None
        for f in forecast or ():
            children.append(
                record(
                    "enemy_forecast",
                    f.fields,
                    identity=resolve(f.intent, "INTENT"),
                    categories=[("move", f.move)],
                )
            )
    return record(role, fields, identity=resolve(raw["id"], "MONSTER"), children=children)


def modifier(raw, kind):
    state = raw.get(kind + "_state") or {}
    check(state, ("id", "amount", "counter", "show_counter", "status", "vars", "count"))
    label = state.get("id") or raw.get(kind)
    if not label:
        if state or raw.get(kind + "_amount"):
            raise ValueError("Missing modifier ID")
        return None
    ident = resolve(label, kind.upper())
    if raw.get(kind) and resolve(raw[kind], kind.upper()) != ident:
        raise ValueError("Modifier conflict")
    fields = pick(state, ("amount", "counter", "show_counter", "count")) | dynamic(
        state.get("vars")
    )
    if raw.get(kind + "_amount") is not None:
        if fields.setdefault("amount", raw[kind + "_amount"]) != raw[kind + "_amount"]:
            raise ValueError("Modifier amount conflict")
    return record(
        "deck_modifier", fields, identity=ident, relation=kind, categories=cats(state, "status")
    )


def previews(raw, refs):
    seen = set()
    counts = {}
    for t in (raw.get("sequence") or {}).get("target_plays") or ():
        check(t, ("play_count",))
        idx = t["target_index"]
        n = t["play_count"]
        if (
            type(idx) is not int
            or idx in counts
            or ("enemy", idx) not in refs
            or type(n) is not int
            or n < 1
        ):
            raise ValueError("Invalid target play count")
        counts[idx] = n
    for p in raw.get("damage_by_target") or ():
        check(p, MAIN["preview"].fields)
        idx = p["target_index"]
        if type(idx) is not int or idx in seen or ("enemy", idx) not in refs:
            raise ValueError("Missing or ambiguous preview target")
        seen.add(idx)
        values = pick(p, MAIN["preview"].fields)
        if idx in counts:
            n = counts.pop(idx)
            if values.setdefault("play_count", n) != n:
                raise ValueError("Conflicting play count")
        yield record("preview", values, target=refs["enemy", idx])
    for idx, n in counts.items():
        yield record("preview", {"play_count": n}, target=refs["enemy", idx])


def card(raw, role, refs, *, membership=None, rank=None):
    check(
        raw,
        (
            *MAIN[role].fields,
            *public._CARD,
            "upgraded",
            "after_upgrade",
            "stats",
            "base_stats",
            "enhanced_stats",
            "enchantment_state",
            "affliction_state",
            "keywords",
            "damage_by_target",
            "upgrade_level",
            "sequence",
        ),
    )
    identity = resolve(raw["id"], "CARD") if raw.get("id") else None
    if not identity and raw.get("is_stocked") is not False:
        raise ValueError("Missing card")
    f = pick(raw, MAIN[role].fields)
    level = raw.get("upgrades", raw.get("upgrade_level", int(bool(raw.get("upgraded")))))
    if type(level) is not int or raw.get("upgrade_level", level) != level:
        raise ValueError("Invalid upgrade level")
    if identity:
        f["upgrades"] = level
        if identity in CATALOG:
            v = CATALOG[identity]
            if level < 0 or level > v["max"]:
                raise ValueError("Invalid card level")
            f.setdefault("nominal_cost", v["variants"][min(level, 7)]["cost"])
    if rank:
        f["draw_rank"] = rank
    if role == "shop_card":
        if raw.get("cost") is not None:
            f["price"] = raw["cost"]
        cost = raw.get("card_cost")
    else:
        cost = raw.get("cost", raw.get("card_cost"))
    if cost is not None:
        f.setdefault("displayed_cost", cost)
        f.setdefault("payable_cost", cost)
    seq = raw.get("sequence") or {}
    check(seq, ("cost_without_free", "play_count", "target_plays"))
    if seq.get("cost_without_free") is not None:
        before = seq["cost_without_free"]
        if f.setdefault("pre_waiver_cost", before) != before:
            raise ValueError("Conflicting pre-waiver cost")
        if f.get("payable_cost") == 0 and before > 0:
            f["free_by_waiver"] = True
    if "play_count" in seq:
        if type(seq["play_count"]) is not int or seq["play_count"] < 1:
            raise ValueError("Invalid play count")
        f["play_count"] = seq["play_count"]
    categories = cats(raw, "type target_type rarity stats_mode")
    if membership:
        categories.append(("membership", membership))
    for group in ("stats", "base_stats", "enhanced_stats"):
        f.update(dynamic(raw.get(group), group))
    upgrade = raw.get("after_upgrade") or {}
    check(upgrade, "before_cost cost stats before_stats added_keywords removed_keywords".split())
    for k in ("cost", "before_cost"):
        if upgrade.get(k) is not None:
            f["upgrade." + k] = upgrade[k]
    for k in ("stats", "before_stats"):
        f.update(dynamic(upgrade.get(k), "upgrade." + k))
    words = raw.get("keywords") or ()
    categories.extend(("keywords", k) for k in words)
    for k in ("added_keywords", "removed_keywords"):
        categories.extend((k, w) for w in upgrade.get(k) or ())
    if "Unplayable" in words:
        f["is_unplayable"] = True
    if raw.get("type", CATALOG.get(identity, {}).get("type")) == "Curse":
        f.update(
            is_unremovable="Eternal" in words or raw.get("is_removable") is False,
            is_ethereal_curse="Ethereal" in words,
            is_innate_curse="Innate" in words,
            is_temporary_curse="stats.combats" in f,
        )
        if "stats.combats" in f:
            f["combats"] = f["stats.combats"]
        if not (f["is_unremovable"] or f["is_ethereal_curse"] or f["is_temporary_curse"]):
            categories.append(("curse_persistence", "permanent_removable"))
    children = [m for k in ("enchantment", "affliction") if (m := modifier(raw, k))]
    children.extend(previews(raw, refs))
    return record(role, f, identity=identity, categories=categories, children=children)


def counted(cards, role, refs):
    groups = Counter(card(c, role, refs) for c in cards)
    return tuple(enrich(c, {"count": n}) for c, n in groups.items())


def equipment(raw, role, refs):
    check(
        raw, (*MAIN[role].fields, *public._EQUIP_FIELDS, "vars", "counter_rule", "damage_by_target")
    )
    identity = resolve(raw["id"], role.removeprefix("shop_").upper()) if raw.get("id") else None
    if not identity and raw.get("is_stocked") is not False:
        raise ValueError("Missing equipment")
    f = pick(raw, MAIN[role].fields)
    if raw.get("cost") is not None:
        f["price"] = raw["cost"]
    rule = raw.get("counter_rule") or {}
    check(rule, "threshold remaining effect_amount unit effect".split())
    f.update(
        {"rule." + k: v for k, v in pick(rule, ("threshold", "remaining", "effect_amount")).items()}
    )
    categories = cats(raw, "status target_type") + [
        ("rule." + k, v) for k, v in cats(rule, "unit effect")
    ]
    children = list(previews(raw, refs))
    f.update(dynamic(raw.get("vars"), items=children, categories=categories))
    return record(role, f, identity=identity, categories=categories, children=children)


def routes(state, fast=None):
    def point(row):
        if type(row["row"]) is not int or type(row["col"]) is not int:
            raise ValueError("Invalid map coordinate")
        return row["row"], row["col"]

    nodes = {}
    for level in state.get("map_rows") or ():
        for row in level:
            if point(row) in nodes:
                raise ValueError("Duplicate map coordinate")
            nodes[point(row)] = row
    boss = state.get("map_boss") or {}
    if "row" in boss:
        nodes.setdefault(point(boss), boss)
    roots = list(state.get("choices") or ())
    for root in roots:
        check(root, (*MAIN["map"].fields, "children", "type", "id"))
        node = nodes.setdefault(point(root), root)
        if root.get("type", node["type"]) != node["type"]:
            raise ValueError("Inconsistent map root")
    if not roots:
        current = state.get("current_coord") or next(
            (r for r in nodes.values() if r.get("current")), None
        )
        if current:
            roots = (
                [n for k, n in nodes.items() if k[0] == 1]
                if current["row"] == 0
                else nodes[point(current)].get("children") or ()
            )
    reach = defaultdict(set)
    if fast:
        fast.graph = {}
    for root in roots:
        reach[point(root)].add(point(root))
    for k, node in sorted(nodes.items()):
        if not fast:
            check(node, (*MAIN["map_node"].fields, "children", "type", "id"))
        targets = [point(c) for c in node.get("children") or ()]
        if node["type"] == "Ancient" and not targets:
            targets = [x for x in nodes if x[0] == 1]
        if len(set(targets)) != len(targets):
            raise ValueError("Duplicate edge")
        if fast:
            fast.graph[k] = (node["type"], targets)
        children = []
        for t in targets:
            if t not in nodes or t[0] <= k[0]:
                raise ValueError("Invalid map edge")
            reach[t].update(reach[k])
            children.append(
                fast.map_link("edge", t) if fast else record("edge", dict(row=t[0], col=t[1]))
            )
        if fast:
            children.extend(fast.map_link("root", pt) for pt in sorted(reach[k]))
            yield k, fast.map_node(node, children)
            continue
        children.extend(record("root", dict(row=r, col=c)) for r, c in sorted(reach[k]))
        yield (
            k,
            record(
                "map_node",
                pick(node, MAIN["map_node"].fields),
                categories=cats(node, "type"),
                children=children,
            ),
        )
    for root in roots:
        yield (
            point(root),
            record(
                "map", pick(root, MAIN["map"].fields), categories=cats(nodes[point(root)], "type")
            ),
        )


def event_legs(event, raw, offer, board=()):
    """Resolve displayed item identities. Scalar consequences belong to Calc."""
    result = {"gains": [], "losses": []}
    if "gains" in raw or "losses" in raw:
        return raw
    if not event or raw.get("is_locked") or not raw.get("is_enabled", True):
        return result
    key = raw.get("text_key") or ""
    parts = key.split(".")
    rules = events.RULES.get(event, {})
    rule = rules.get(".".join(parts[-3::2]), rules.get(parts[-1], ""))
    if event in events.ANCIENTS:
        rule = events.GIFTS.get(parts[-1], "")
    data = {name.lower(): x for name, x in (raw.get("vars") or {}).items()}
    if offer.get("display"):
        data["relic"] = offer["display"]
    if offer.get("potion"):
        result["losses"].append(dict(id=offer["potion"], family="POTION", slot=offer["slot"]))
    if offer.get("card"):
        result["losses"].append(dict(id=offer["card"], family="CARD", upgrades=offer["upgrades"]))
    if offer.get("relic"):
        result["gains"].append(dict(id=offer["relic"], family="RELIC"))
    if event == "DOLL_ROOM" and key.endswith(".title"):
        rule = "relic=" + key
    terms = dict(token.split("=", 1) for token in rule.split())

    def lookup(value):
        return data.get(value[1:].lower()) if value.startswith("$") else value

    for term, value in terms.items():
        name = term.removeprefix("lose_")
        if name not in ("card", "relic", "potion", "curse", "into"):
            continue
        if term == "lose_potion" and offer.get("potion"):
            continue
        if term == "lose_card" and offer.get("card"):
            continue
        if term == "relic" and offer.get("relic"):
            continue
        model = lookup(value)
        quantity = lookup(terms.get("curses" if name == "curse" else "quantity", "1"))
        if not model or model in ("TOY_BOX.waxRelicPrefix", "Potion", "Relic") or quantity is None:
            result["missing_item"] = True
            continue
        family = "CARD" if name in ("curse", "into") else name.upper()
        ident, attrs = displayed_item(model, family, board)
        result["losses" if term.startswith("lose_") else "gains"].append(
            dict(id=ident, family=family, quantity=int(quantity), from_rule=True, **attrs)
        )
    return result


def option(raw, board, refs, event):
    check(raw, "id text_key option_id is_enabled is_locked vars gains losses offer".split())
    children = []
    categories = cats(raw, "option_id")
    title = raw.get("text_key") or raw.get("id")
    if title:
        suffix = title.split(".pages.INITIAL.options.")[-1]
        if suffix in ENUMS["option_id"]:
            categories.append(("option_id", suffix))
        elif title in ENUMS["text_key"]:
            categories.append(("text_key", title))
        else:
            children.append(
                record(
                    "binding",
                    identity=resolve(suffix, "RELIC", "CARD", "POTION"),
                    relation="initial_option",
                )
            )
    if not categories and not children:
        raise ValueError("Missing option identity")
    fields = pick(raw, MAIN["option"].fields) | dynamic(
        raw.get("vars"), items=children, categories=categories, board=board
    )
    offer = raw.get("offer") or {}
    check(offer, "slot potion rarity type card upgrades display relic".split())
    for k in ("type", "rarity"):
        if k in offer:
            value = (k, offer[k].split(".")[-1].title())
            if value not in categories:
                categories.append(value)
    legs = event_legs(event, raw, offer, board)
    if legs.get("missing_item"):
        fields["missing_item"] = True
    sacrifice = -1
    for direction, key in (("gain", "gains"), ("loss", "losses")):
        for leg in legs.get(key) or ():
            check(leg, ("id", "quantity", "slot", "upgrades", "amount", "family", "from_rule"))
            identity = resolve(leg["id"], *([leg["family"].upper()] if leg.get("family") else []))
            family = identity.partition(".")[0].lower()
            attrs = pick(leg, ("upgrades", "quantity", "amount"))
            attrs.setdefault("quantity", 1)
            children.append(
                record(
                    "event_gain_item" if direction == "gain" else "event_lose_item",
                    attrs,
                    identity=identity,
                    relation=direction,
                )
            )
            if direction == "loss" and family in ("relic", "potion"):
                matches = [
                    i for i, r in enumerate(board) if r.role == family and r.identity == identity
                ]
                if "slot" in leg:
                    slot = leg["slot"]
                    if type(slot) is not int:
                        raise ValueError("Invalid sacrifice slot")
                    index = refs.get(("potion_slot" if family == "potion" else family, slot))
                    matches = [i for i in matches if i == index]
                if len(matches) == 0 and not raw.get("is_enabled", True):
                    continue
                if leg.get("from_rule") and len(matches) > 1 and len({board[i] for i in matches}) == 1:
                    matches = [matches[0]]
                if len(matches) != 1 or sacrifice != -1:
                    raise ValueError(
                        f"Ambiguous sacrifice event={event!r} key={raw.get('text_key')!r} "
                        f"leg={leg!r} matches={len(matches)} prev={sacrifice}"
                    )
                sacrifice = matches[0]
    return record("option", fields, categories=categories, children=children), sacrifice


def context(state, combat, source):
    ctx = state.get("context") or combat.get("context") or {}
    check(ctx, (*public._CTX_KEYS, "boss", "second_boss", "schema12_final_boss_cleared"))
    check(state.get("card_selection") or {}, ("kind", "amount", "enchantment_id"))
    check(state.get("subset_progress") or {}, ("cursor", "selected"))
    fields = {}
    for raw in (ctx, combat, state):
        fields.update(pick(raw, MAIN["context"].fields))
    if "play_pile" in combat:
        fields.setdefault("play_pile_count", len(combat["play_pile"] or ()))
    categories = cats(state, "decision") + cats(ctx, "act_name room_type")
    if state.get("act_name") and not ctx.get("act_name"):
        categories += cats(state, "act_name")
    children = []
    for relation, raw in (
        ("boss", ctx.get("boss")),
        ("map_boss", state.get("map_boss")),
        ("second_boss", ctx.get("second_boss_id") or ctx.get("second_boss")),
    ):
        key = raw.get("id") if isinstance(raw, dict) else raw
        if key:
            children.append(
                record("binding", identity=resolve(key, "ENCOUNTER"), relation=relation)
            )
    if state.get("event_id"):
        children.append(
            record("binding", identity=resolve(state["event_id"], "EVENT"), relation="event")
        )
    selection = state.get("card_selection") or {}
    if selection.get("kind"):
        categories.append(("selection.kind", selection["kind"]))
    if selection.get("amount") is not None:
        fields["selection.amount"] = selection["amount"]
    if selection.get("enchantment_id"):
        children.append(
            record(
                "binding",
                identity=resolve(selection["enchantment_id"], "ENCHANTMENT"),
                relation="selection.enchantment",
            )
        )
    if source:
        check(
            source,
            (
                "id",
                "family",
                "level",
                "upgrades",
                "amounts",
                "kind",
                "purpose",
                "entry",
                "result_id",
            ),
        )
        ident = (
            resolve(source["id"], *([source["family"].upper()] if "family" in source else []))
            if source.get("id")
            else None
        )
        attrs = dict(source.get("amounts") or {})
        if "level" in source or "upgrades" in source:
            attrs["upgrades"] = source.get("level", source.get("upgrades"))
        source_cats = cats(source, "kind")
        if source.get("entry"):
            source_cats.append(("selector_entry", source["entry"]))
        children.append(
            record("binding", attrs, identity=ident, relation="source", categories=source_cats)
        )
    progress = {}
    if state["decision"] == "card_select":
        p = state.get("subset_progress") or {}
        n = len(p.get("selected", ()))
        remaining = len(state["cards"]) - p.get("cursor", 0)
        progress = dict(
            selected_count=n,
            undecided_count=remaining,
            remaining_min=max(0, state["min_select"] - n),
            remaining_max=min(remaining, state["max_select"] - n),
        )
        fields.update(progress)
    return record("context", fields, categories=categories, children=children), progress


def history_row(kind, raw, age):
    check(raw, (*public._HIST_KEYS, "upgrades"))
    children = []
    for name, relation in (("id", "source"), ("target_id", "target")):
        if raw.get(name):
            children.append(
                record(
                    "binding",
                    pick(raw, ("upgrades",)) if name == "id" else {},
                    identity=resolve(raw[name]),
                    relation=relation,
                )
            )
    return record(
        "history",
        dict(pick(raw, ("round", "row", "col")), age=age),
        categories=[("kind", kind), *cats(raw, "phase option_id")],
        children=children,
    )


def deck_pool(items, size):
    levels = [(c.fields["upgrades"], c.fields["count"]) for c in items]
    return record(
        "deck_pool",
        dict(
            count=size,
            upgraded_copies=sum(n for level, n in levels if level),
            level_sum=sum(level * n for level, n in levels),
        ),
        children=items,
    )


@scoped
def project(
    state,
    actions,
    *,
    mode=1,
    event_bias=None,
    selection_source=None,
    hooks=Hooks(),
    calculate=False,
    facts=None,
    on_projected=None,
    cache=None,
):
    """Project a single decoded decision. Supply verified purpose on every selector."""
    fast = cache if getattr(cache, "native", None) else None
    validate = fast.validate if fast else Decision.validate
    check(state, ROOT_KEYS)
    phase = state["decision"]
    b = state.get("combat_state") or state
    macro = not (phase == "combat_play" or state.get("combat_state") or state.get("in_combat"))
    if b is not state:
        check(b, ROOT_KEYS)
    if b.get("pile_order", "unordered") != "unordered":
        raise ValueError("Unreviewed pile visibility")
    player = b["player"]
    check(player, "hp max_hp block gold deck_size deck potions potion_slots relics".split())
    source = selection_source or state.get("selection_source") or {}
    if calculate:
        from .calc import calculator_hooks

        if hooks != Hooks():
            raise ValueError("Choose either built-in or custom hooks")
        hooks, source = calculator_hooks(state, source, facts, fast)
    elif facts is not None:
        raise ValueError("Calc facts require calculate=True")
    ctx, progress = fast.context(state, b, source) if fast else context(state, b, source)
    board = [ctx]
    refs = {}
    sacrifices = {}

    def add(row, *address):
        if address:
            key = (row.role, *address)
            if key in refs:
                raise ValueError("Duplicate local address")
            refs[key] = len(board)
        board.append(row)

    if not macro:
        for i, raw in enumerate(b.get("enemies") or ()):
            row = fast.enemy(raw) if fast else enemy(raw)
            add(row, *([public._index(raw, i)] if row.fields["targetable"] else []))
    get_card, get_pile = cache.projectors(refs) if cache else (card, counted)
    get_item = get_card if cache else equipment
    get_past = cache.past if cache else enemy
    deck = player.get("deck") or ()
    if len(deck) != player.get("deck_size", len(deck)):
        raise ValueError("Incomplete deck")
    belt = player.get("potions") or ()
    slots = player.get("potion_slots")
    info = dict(
        health(player), deck_size=len(deck), potion_occupancy=len(belt), **pick(player, ("gold",))
    )
    if slots is not None:
        if any(type(x) is not int for x in slots) or sorted(x for x in slots if x != -1) != sorted(
            public._index(p, i) for i, p in enumerate(belt)
        ):
            raise ValueError("Invalid potion slots")
        info["potion_capacity"] = len(slots)
    if fast:
        add(fast.player(info, player, b.get("player_powers")))
    else:
        add(
            record(
                "player",
                info,
                categories=cats(player, "name"),
                children=powers(b.get("player_powers"), "player_power"),
            )
        )
    for i, p in enumerate(belt):
        idx = public._index(p, i)
        if slots is not None:
            refs["potion_slot", slots.index(idx)] = len(board)
        add(get_item(p, "potion", refs), idx)
    for i, r in enumerate(player.get("relics") or ()):
        add(get_item(r, "relic", refs), i)
    if macro:
        targets = state.get("targets")
        if targets is not None and len(targets) != len(deck):
            raise ValueError("Mismatched event targets")
        for i, c in enumerate(deck):
            row = get_card(c, "deck", refs)
            if targets is not None:
                t = targets[i]
                check(t, "tags type cost upgraded enchanted".split())
                if (
                    c.get("type", t["type"]) != t["type"]
                    or bool(row.fields["upgrades"]) != t["upgraded"]
                ):
                    raise ValueError("Misaligned event target")
                row = enrich(
                    row, {"eligibility_" + k: t[k] for k in ("cost", "upgraded", "enchanted")}
                )
                row = replace(
                    row,
                    tags=tuple(sorted((*row.tags, *(tag("eligibility", v) for v in t["tags"])))),
                )
            add(row, i)
    else:
        items = get_pile(deck, "deck_pool_item", refs)
        add(fast.pool(items, len(deck)) if fast else deck_pool(items, len(deck)))
        if fast:
            fast.hand(b.get("hand") or (), board, refs, get_card)
        else:
            for i, c in enumerate(b.get("hand") or ()):
                add(get_card(c, "hand", refs), public._index(c, i))
        for role in PILES:
            board.extend(get_pile(b.get(role) or (), role, refs))
        for i, c in enumerate(state.get("known_draw", b.get("known_draw")) or (), 1):
            add(card(c, "known_draw", refs, rank=i))
        for i, orb in enumerate(b.get("orbs") or (), 1):
            check(orb, ("type", "passive", "evoke"))
            add(
                record(
                    "orb",
                    dict(pick(orb, ("passive", "evoke")), evoke_rank=i),
                    identity=resolve(orb["type"], "ORB"),
                )
            )
        if osty := b.get("osty"):
            add(record("osty", health(osty) | pick(osty, ("alive",))))
        history = state.get("public_combat_history", b.get("public_combat_history")) or ()
        if fast:
            board.extend(fast.past_rows(history))
        else:
            for i, turn in enumerate(history):
                for raw in turn["enemies"]:
                    add(get_past(raw, len(history) - i, turn["round"]))
    if phase in ("card_reward", "shop", "card_select"):
        role = {"card_reward": "reward", "shop": "shop_card", "card_select": "selectable"}[phase]
        p = state.get("subset_progress")
        for i, c in enumerate(state.get("cards") or ()):
            key = public._index(c, i)
            status = None
            if phase == "card_select":
                if not p or i > p["cursor"]:
                    status = "undecided"
                elif i == p["cursor"]:
                    status = "cursor"
                elif key in p["selected"]:
                    status = "selected"
            make_card = get_card if fast else card
            add(make_card(c, role, refs, membership=status), key)
    if phase == "card_reward":
        for i, value in enumerate(state.get("reward_alternatives") or ()):
            add(record("alternative", categories=[("option_id", value)]), i)
    if phase == "shop":
        for role in ("relic", "potion"):
            for i, r in enumerate(state.get(role + "s") or ()):
                add(equipment(r, "shop_" + role, refs), public._index(r, i))
    if phase == "bundle_select":
        for i, offer in enumerate(state["bundles"]):
            check(offer, ("cards",))
            add(
                record(
                    "bundle",
                    {"count": len(offer["cards"])},
                    children=counted(offer["cards"], "bundle_card", refs),
                ),
                i,
            )
    if phase in ("event_choice", "rest_site"):
        for i, o in enumerate(state["options"]):
            row, sacrifices[len(board)] = option(
                o, board, refs, (state.get("event_id") or "").removeprefix("EVENT.")
            )
            add(row, public._index(o, i))
    if macro and (phase == "map_select" or state.get("map_rows")):
        for key, row in routes(state, fast):
            add(row, *key)
    history = state.get("observed_history", b.get("observed_history")) or ()
    if fast:
        board.extend(fast.history(history))
    else:
        for i, (kind, raw) in enumerate(history):
            age = len(history) - i
            if cache:
                key = ("history", kind, age, cache.encode(raw))
                add(cache.lookup(key, history_row, kind, raw, age))
            else:
                add(history_row(kind, raw, age))

    if fast and phase == "combat_play":
        menu = fast.encode_actions(state, actions, dict(records=board, refs=refs))
        candidates, pairs = fast.combat_menu(menu, board)
        bindings = tuple(menu["bindings"])
    elif (
        fast
        and phase == "card_select"
        and state.get("subset_progress") is None
        and state["min_select"] == state["max_select"] == 2
        and not state.get("can_skip")
    ):
        bindings = tuple(actions)
        candidates, pairs = fast.pairs(state, bindings, board, refs, source, progress)
    else:
        encode = fast.encode_actions if fast else encode_actions
        menu = encode(state, actions, dict(records=board, refs=refs))
        order = {i: r.public_key() for i, r in enumerate(board) if r.role == "selectable"}
        candidates = []
        pairs = []
        for raw, (a, z) in zip(menu["records"], menu["refs"], strict=True):
            kind = raw["kind"]
            if fast and kind in ("play_card", "use_potion"):
                candidates.append(fast.command(kind, raw, board[a], z))
                pairs.append((a, z))
                continue
            categories = []
            fields = pick(raw, ("preview_damage",))
            if "cost" in raw:
                fields["price"] = raw["cost"]
            if kind in ("play_card", "use_potion"):
                source_row = board[a]
                fields.update(
                    pick(
                        source_row.fields,
                        (
                            "pre_waiver_cost",
                            "payable_cost",
                            "free_by_waiver",
                            "charges_consumed",
                            "charges_granted",
                            "play_count",
                        ),
                    )
                )
                if z >= 0:
                    for preview in source_row.children:
                        if preview.target == z:
                            fields.update(preview.fields)
            if kind == "choose_option":
                z = sacrifices[a]
            if kind in ("include_card", "omit_card", "skip_select", "select_cards"):
                purpose = source.get("purpose") or state.get("selection_purpose")
                if not purpose:
                    raise ValueError("Missing verified selection purpose")
                categories.append(("selection_purpose", purpose))
                fields.update(progress)
                if z >= 0 and order[z] < order[a]:
                    a, z = z, a
            if kind.startswith("skip"):
                fields["is_skip"] = 1
            if kind == "leave_room":
                fields["is_leave"] = 1
            make = fast.make if fast else record
            candidates.append(make(kind, fields, categories=categories))
            pairs.append((a, z))
        bindings = tuple(menu["bindings"])
    bias = tuple(event_bias) if event_bias is not None else (0.0,) * len(candidates)
    result = validate(
        Decision(tuple(board), tuple(candidates), tuple(pairs), bindings, macro, bias, mode)
    )
    if on_projected:
        on_projected()
    if hooks.forecast and not macro:
        if fast and calculate:
            fast.predict_all(b, board, hooks.forecast)
        else:
            for i, raw in enumerate(b.get("enemies") or ()):
                if (candidates := hooks.forecast(b, i)) is not None:
                    board[i + 1] = enemy(raw, forecast=candidates)
        result = replace(result, board=tuple(board))
    if hooks.calc:
        updated = validate(hooks.calc(result))
        if (updated.bindings, updated.refs, updated.macro, updated.mode) != (
            result.bindings,
            result.refs,
            result.macro,
            result.mode,
        ):
            raise ValueError("Calc changed legal bindings")
        if calculate and phase == "rest_site":
            from .calc_macro import filter_rest
            from .calc import Facts

            proof = facts or Facts()
            keep = filter_rest(
                state, updated.bindings, night_terrors=proof.night_terrors, mimicked=proof.mimicked
            )
            if len(keep) != len(updated.bindings):
                indices = [i for i, cmd in enumerate(updated.bindings) if cmd in keep]
                updated = replace(
                    updated,
                    bindings=keep,
                    **{
                        key: tuple(getattr(updated, key)[i] for i in indices)
                        for key in ("refs", "menu", "event_bias")
                    },
                ).validate()
        return updated
    return result
