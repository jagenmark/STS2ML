"""Public option, route, deck and inventory consequences (v0.114.0)."""

from collections import Counter
from .dispatch import replace
from . import routes, selection
from .manifest import CATALOG, HISTOGRAM, EVENT_CATS, ENUMS, events
from .projection import tag, enrich
from .static_prior import OPS, variant


def attach(row, group, values, *, children=(), reasons=(), categories=()):
    fields = {group + "." + k: v for k, v in values.items() if v is not None}
    result = enrich(row, fields, children)
    return replace(
        result,
        reasons=tuple(sorted(set(row.reasons + tuple(reasons)))),
        tags=tuple(sorted(set((*row.tags, *(tag(k, v) for k, v in categories))))),
    )


def gold_delta(gold, displayed, relics):
    if displayed < 0:
        effective = -min(gold, -displayed)
    else:
        numerator, denominator = displayed, 1
        for key in relics:
            if key == "RELIC.ECTOPLASM":
                numerator = 0
            elif key == "RELIC.BOWLER_HAT":
                numerator *= 5
                denominator *= 4
        effective = numerator // denominator
    return dict(
        gold_delta_displayed=displayed,
        gold_delta_effective=effective,
        gold_after=gold + effective,
        gold_share=max(0, -effective) / max(1, gold),
    )


def cost_bucket(n):
    return "cost_" + ("x" if n < 0 else "4plus" if n >= 4 else str(int(n)))


def histogram(rows, deck=()):
    out = Counter()
    unknown = set()
    for r in rows:
        n = r.fields.get("count", 1)
        m = CATALOG[r.identity]
        level = r.prior.level
        v = variant(r.identity, level)
        stats = v["stats"]
        name = r.identity.removeprefix("CARD.")
        ops = OPS.get(name, "").split()
        cost = r.fields.get("nominal_cost", v["cost"])
        values = dict(
            size=1,
            upgraded=int(level > 0),
            zero_cost=cost == 0 and not v["x"],
            block="block" in stats,
            poison="poisonpower" in stats,
            weak="weakpower" in stats or "malaise" in ops,
            vulnerable="vulnerablepower" in stats or "vulnerable" in ops,
            artifact_strip=bool(
                {"weak", "poison", "vulnerable", "strip", "malaise", "strangle"} & set(ops)
            )
            or any(k in stats for k in ("weakpower", "poisonpower", "vulnerablepower")),
            aoe=m["target"] == "AllEnemies",
            energy="energy" in stats,
            retain="Retain" in v["keywords"],
            exhaust="Exhaust" in v["keywords"],
        )
        for k in ("draw", "discard", "shivs", "shiv_payoff", "scaling"):
            value = r.prior.value(k)
            values[k] = bool(value)
        # A partial sum over unreviewed mechanics is not a deck count.
        if not ops and name not in ("TACTICIAN", "REFLEX"):
            for k in (
                "draw",
                "discard",
                "shivs",
                "shiv_payoff",
                "scaling",
                "block",
                "poison",
                "weak",
                "vulnerable",
                "artifact_strip",
                "energy",
            ):
                if not values[k]:
                    unknown.add(k)
        if m["type"] in ("Attack", "Skill", "Power", "Curse", "Status"):
            values[m["type"].lower()] = 1
        values[cost_bucket(-1 if v["x"] else cost)] = 1
        for key, value in values.items():
            out[key] += n * value
        if deck:
            for card in deck:
                if card.identity == r.identity:
                    out["copies_upgraded" if card.prior.level else "copies_base"] += n
    for k in unknown:
        out.pop(k, None)
    out["upgrade_fraction"] = out["upgraded"] / max(1, out["size"])
    return dict(out)


def targets(deck, kind):
    out = dict.fromkeys([*HISTOGRAM, "eligible", "enchanted", "basic", "removable_curse"], 0)
    for row in deck:
        if tag("eligibility", kind) not in row.tags:
            continue
        model = CATALOG[row.identity]
        out["eligible"] += 1
        out["upgraded"] += row.fields["eligibility_upgraded"]
        out["enchanted"] += row.fields["eligibility_enchanted"]
        out["basic"] += model["rarity"] == "Basic"
        out["removable_curse"] += (
            model["type"] == "Curse" and tag("eligibility", "remove") in row.tags
        )
        if model["type"] in ("Skill", "Attack", "Power"):
            out[model["type"].lower()] += 1
        out[cost_bucket(row.fields["eligibility_cost"])] += 1
    return out


def event_option(row, raw, event, player, relics, deck, bound):
    """EVENT-06 rule strings supply quantities. Projection owns all item bindings."""
    key = raw.get("text_key") or raw.get("id") or ""
    parts = key.split(".")
    rules = events.RULES.get(event, {})
    rule = rules.get(".".join(parts[-3::2]), rules.get(parts[-1]))
    if parts[-1] == "PROCEED" or event in events.SPECIAL:
        rule = "leave=1"
    elif event in events.ANCIENTS:
        rule = "ancient=1 " + events.GIFTS.get(parts[-1], "missing=1")
    elif event == "DOLL_ROOM" and key.endswith(".title"):
        rule = "relic=" + key[:-6]
    if rule is None:
        if not ("gains" in raw or "losses" in raw):
            raise ValueError("Unreviewed event option " + key)
        rule = ""
    data = {k.lower(): v for k, v in (raw.get("vars") or {}).items()}
    offer = raw.get("offer") or {}
    if offer.get("display"):
        data["relic"] = offer["display"]
    categories = {}
    out = dict(offer=1, bound=bound)
    if row.fields.get("missing_item"):
        out["missing"] = 1
    for term in rule.split():
        name, value = term.split("=", 1)
        if name in EVENT_CATS:
            categories[name] = value
        elif name in (
            "relic",
            "lose_relic",
            "card",
            "lose_card",
            "potion",
            "lose_potion",
            "curse",
            "into",
        ):
            out[name] = 1
        elif "$" in value:
            x = data.get(value.split("$")[1].lower())
            if x is None:
                out["missing"] = 1
            else:
                out[name] = -x if value.startswith("-") else x
        else:
            out[name] = int(value)
    if event == "TINKER_TIME" and ".CHOOSE_RIDER." in key:
        if parts[-1] in ("SAPPING", "VIOLENCE", "CHOKING"):
            categories["type"] = "Attack"
            out["base_damage"] = data["damage"]
        elif parts[-1] in ("ENERGIZED", "WISDOM", "CHAOS"):
            categories["type"] = "Skill"
            out["block"] = data["block"]
        else:
            categories["type"] = "Power"
    if offer.get("card"):
        out["displayed_upgrades"] = offer.get("upgrades", 0)
    if offer.get("potion"):
        out["lose_potion"] = 1
    if offer.get("relic"):
        out["relic"] = 1
    if "curse" in out:
        out.setdefault("curses", 1)
    if "all_gold" in out and "gold" in player:
        out["gold"] = -player["gold"]
    if "gold" in out:
        out["gold_delta_displayed"] = out["gold"]
        if "gold" in player:
            out.update(gold_delta(player["gold"], out["gold"], relics))
    if "hp" in player and "max_hp" in player:
        hp, maximum = player["hp"], player["max_hp"]
        if "max_hp" in out:
            maximum = max(0, maximum + out["max_hp"])
            out["max_hp_after"] = maximum
            hp = min(maximum, hp + max(0, out["max_hp"]))
        if "heal" in out or "full_heal" in out:
            out["effective_heal"] = min(maximum - hp, out.get("heal", maximum))
        if {"hp", "max_hp", "effective_heal"} & out.keys():
            out["hp_after"] = max(
                0, min(maximum, hp + out.get("hp", 0) + out.get("effective_heal", 0))
            )
    if "potion_slots" in player and {"lose_potion", "potion", "random_potions"} & out.keys():
        out["empty_slots"] = player["potion_slots"].count(-1)
        n = out.get("random_potions", out.get("quantity", out.get("potion", 0)))
        out["overflow"] = max(
            0, n - out["empty_slots"] - out.get("slots", 0) - out.get("lose_potion", 0)
        )
    wanted = categories.get("target", categories.get("enchant"))
    for name in (
        "upgrade",
        "remove",
        "transform",
        "random_upgrade",
        "upgrade_all",
        "random_downgrade",
    ):
        if name in out:
            wanted = wanted or name.removeprefix("random_").removesuffix("_all")
            group = "downgrade" if name == "random_downgrade" else "target"
            if all("eligibility_cost" in r.fields for r in deck):
                out.update(
                    {
                        group + "." + k: x
                        for k, x in targets(
                            deck, "downgrade" if group == "downgrade" else wanted
                        ).items()
                    }
                )
            else:
                out["missing"] = 1
    if wanted and "target.eligible" not in out and "downgrade.eligible" not in out:
        if all("eligibility_cost" in r.fields for r in deck):
            out.update({"target." + k: x for k, x in targets(deck, wanted).items()})
        else:
            out["missing"] = 1
    return attach(
        row,
        "event",
        out,
        categories=[("event." + k, v) for k, v in categories.items()],
        reasons=("missing_event_fact",) if out.get("missing") else (),
    )


def rest(player, relics, *, boss=False, night_terrors=False, mimicked=False):
    hp, cap = player["hp"], player["max_hp"]
    nominal = cap if night_terrors else cap * 3 // 10 + 15 * relics.count("RELIC.REGAL_PILLOW")
    actual = min(cap - hp, nominal)
    upcoming = 2 * relics.count("RELIC.BLOOD_VIAL") + relics.count("RELIC.FAKE_BLOOD_VIAL")
    if boss:
        upcoming += 25 * relics.count("RELIC.PANTOGRAPH")
    gain = 5 * relics.count("RELIC.STONE_HUMIDIFIER")
    loss = min(5, cap - 1) if night_terrors and not mimicked else 0
    after = cap + gain - loss
    marginal = min(after, hp + actual + gain + upcoming) - min(cap, hp + upcoming)
    result = dict(
        actual=actual,
        nominal=nominal,
        actual_fraction=actual / cap,
        nominal_fraction=nominal / cap,
        upcoming=upcoming,
        marginal=marginal,
        marginal_fraction=marginal / cap,
        max_hp_delta=gain - loss,
        card_rewards=relics.count("RELIC.DREAM_CATCHER"),
        potion_rewards=2 * relics.count("RELIC.TINY_MAILBOX"),
    )
    if boss is None and "RELIC.PANTOGRAPH" in relics:
        for key in ("upcoming", "marginal", "marginal_fraction"):
            del result[key]
    return result


def filter_rest(state, actions, *, night_terrors=False, mimicked=False):
    """Shared pre-projection teacher/student filter. Preserve original command arguments."""
    actions = tuple(actions)
    if state["decision"] != "rest_site":
        return actions
    player = state["player"]
    options = {
        x.get("index", i): x["option_id"]
        for i, x in enumerate(state["options"])
        if x.get("is_enabled", True) and not x.get("is_locked")
    }
    kinds = [
        options.get(a.args["option_index"]) if a.kind == "choose_option" else None for a in actions
    ]
    if "SMITH" not in kinds or "HEAL" not in kinds or not {"hp", "max_hp"} <= player.keys():
        return actions
    info = rest(
        player,
        [r["id"] for r in player.get("relics", ())],
        night_terrors=night_terrors,
        mimicked=mimicked,
    )
    if any(info[k] for k in ("actual", "card_rewards", "potion_rewards", "max_hp_delta")):
        return actions
    return tuple(a for a, k in zip(actions, kinds) if k != "HEAL")


def map_features(board, memory, fast=None):
    graph = {}
    roots = {}

    def point(r):
        return r.fields["row"], r.fields["col"]

    for i, r in enumerate(board):
        if r.role == "map":
            roots[point(r)] = i
        elif not fast and r.role == "map_node":
            kind = next(k for k in ENUMS["type"] if tag("type", k) in r.tags)
            graph[point(r)] = (kind, tuple(point(c) for c in r.children if c.role == "edge"))
    summary = fast.summaries(roots, memory) if fast else routes.summaries(graph, roots, memory)
    for pos, i in roots.items():
        values = summary.get(pos, {})
        row = board[i]
        # Original map aliases may carry the same public prefix values.
        for k in row.fields.keys() & values.keys():
            if row.fields[k] != values[k]:
                raise ValueError("Inconsistent route fact")
        row = enrich(row, {k: v for k, v in values.items() if k not in row.fields})
        if "odds.Event" not in values or memory.fire is None:
            row = replace(row, reasons=("room_history" if values else "no_boss_path",))
        board[i] = row


def calculate(decision, state, source, facts, fast=None):
    board = list(decision.board)
    menu = list(decision.menu)
    phase = state["decision"]
    player = (state.get("combat_state") or state)["player"]
    deck = [r for r in board if r.role == "deck"]
    relics = [r.identity for r in board if r.role == "relic"]
    gold = player.get("gold")
    empty = player["potion_slots"].count(-1) if "potion_slots" in player else None
    sozu = "RELIC.SOZU" in relics
    if decision.macro:
        board[0] = attach(board[0], "deck", fast.histogram(deck) if fast else histogram(deck))
    if any(r.role == "map" for r in board):
        memory = routes.modifiers(
            facts.memory or routes.Memory(odds=None, fire=None), player, board[0].fields.get("act")
        )
        map_features(board, memory, fast)
    if phase == "shop" and empty is not None:
        for i, row in enumerate(board):
            if row.role == "shop_potion" and row.identity:
                board[i] = attach(
                    row,
                    "shop",
                    dict(
                        empty_slots=empty,
                        overflow=int(not empty),
                        can_procure=bool(
                            empty
                            and not sozu
                            and row.fields.get("can_procure", True)
                            and row.fields.get("is_stocked", True)
                        ),
                    ),
                )
    options = {o.get("index", i): o for i, o in enumerate(state.get("options") or ())}
    if (
        fast
        and phase == "card_select"
        and source["purpose"] == "remove"
        and menu[0].role == "select_cards"
        and all(row is menu[0] for row in menu)
        and all(b >= 0 for _, b in decision.refs)
    ):
        return replace(
            decision, board=tuple(board), menu=fast.removals(source, menu[0], board, decision.refs)
        )
    for i, (row, (a, b), cmd) in enumerate(
        zip(menu, decision.refs, decision.bindings, strict=True)
    ):
        kind = row.role
        first = board[a] if a >= 0 else None
        if kind == "choose_option":
            raw = options[cmd.args["option_index"]]
            if phase == "event_choice":
                board[a] = event_option(
                    first,
                    raw,
                    (state.get("event_id") or "").removeprefix("EVENT."),
                    player,
                    relics,
                    deck,
                    b >= 0,
                )
            else:
                name = raw["option_id"]
                values = dict(
                    remaining=sum(
                        o.get("is_enabled", True) and not o.get("is_locked")
                        for o in options.values()
                    )
                    - 1
                )
                if name == "HEAL" and {"hp", "max_hp"} <= player.keys():
                    values.update(
                        rest(
                            player,
                            relics,
                            boss=facts.boss,
                            night_terrors=facts.night_terrors,
                            mimicked=facts.mimicked,
                        )
                    )
                elif name == "SMITH":
                    n = sum(
                        c.prior.level < c.fields.get("max_upgrades", CATALOG[c.identity]["max"])
                        for c in deck
                    )
                    values.update(upgradeable=n, upgrade_fraction=n / max(1, len(deck)))
                elif name in (
                    "DIG",
                    "COOK",
                    "KINDLE",
                    "EVOLVE",
                    "RESTORE",
                    "HATCH",
                    "CLONE",
                    "MEND",
                    "LIFT",
                ):
                    values["strength" if name == "LIFT" else name.lower()] = 1
                board[a] = attach(first, "rest", values)
        elif kind in ("include_card", "select_cards", "omit_card", "skip_select"):
            selected = (
                [board[j] for j in (a, b) if j >= 0]
                if kind in ("include_card", "select_cards")
                else []
            )
            own = player.get("name", "").removeprefix("The ").upper()
            values, children, reasons = selection.delta(
                source,
                selected,
                own,
                state.get("card_selection") or {},
                combat=state.get("combat_state") or state,
            )
            menu[i] = attach(row, "selection", values, children=children, reasons=reasons)
        elif kind in ("select_card_reward", "select_bundle", "buy_card", "skip_card_reward"):
            rows = (
                [r for r in first.children if r.role == "bundle_card"]
                if kind == "select_bundle"
                else [first]
                if first
                else []
            )
            menu[i] = attach(row, "deck", histogram(rows, deck))
        if kind.startswith("buy_") or kind == "remove_card":
            price = first.fields["price"] if first else state["card_removal_cost"]
            after = gold - price
            available = bool(kind != "remove_card" and state.get("card_removal_available"))
            values = dict(
                gold_after=after,
                gold_after_ratio=after / max(1, gold),
                removal_available=available,
                removal_affordable=available and after >= state["card_removal_cost"],
            )
            if first:
                values["on_sale"] = first.fields.get("on_sale", False)
                if "price" not in menu[i].fields:
                    menu[i] = enrich(menu[i], {"price": price})
            if kind == "buy_potion":
                if sozu or empty == 0:
                    raise ValueError("Impossible potion purchase")
                values["potion_delta"] = 1
            if kind == "buy_relic":
                values["relic_delta"] = 1
            menu[i] = attach(menu[i], "shop", values)
        if kind in ("discard_potion", "use_potion"):
            values = dict(potion_delta=-1)
            if empty is not None:
                values["empty_slots"] = empty + 1
                if phase == "shop" and kind == "discard_potion":
                    values["frees_slot_for_affordable_shop_potion"] = (
                        empty == 0
                        and not sozu
                        and gold is not None
                        and any(
                            r.role == "shop_potion"
                            and r.fields.get("is_stocked")
                            and r.fields.get("can_procure", True)
                            and r.fields["price"] <= gold
                            for r in board
                        )
                    )
            menu[i] = attach(row, "shop", values)
    return replace(decision, board=tuple(board), menu=tuple(menu))
