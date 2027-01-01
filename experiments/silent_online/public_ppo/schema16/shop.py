"""Public v0.114 shop consequences, isolated from the pinned S15 actor."""

from dataclasses import dataclass, replace

from .additions import Owner
from .base import calc, manifest, projection
from .deck import Card, EGGS

values = calc.values
numeric = projection.numeric


def _correct(row, changes):
    fields = values(row)
    if all(fields[key] == value for key, value in changes.items()):
        return row
    fields.update(changes)
    live, pages = numeric(row.role, fields)
    children = tuple(c for c in row.children if c.role != "overflow")
    return replace(row, live=live, children=children + tuple(pages))


def shop_consequences(decision):
    """Correct a calculated shop projection without changing its legal bindings.

    Keep the input decision for inherited weights. The paired output identifies
    corrections for a future zero-initialized action feature path.
    """
    player = next(r for r in decision.board if r.role == "player")
    gold = player.fields.get("gold")
    relics = [r.identity for r in decision.board if r.role == "relic"]
    # MerchantEntry checks the full price up front. Every deck copy pays
    # Lucky Fysh via a separate GainGold before the purchase is charged.
    refund = Owner.read(decision).proceeds(1, 0)["gold"]
    # The host reports HasOpenPotionSlots && ShouldProcurePotion. After a
    # legal discard the first guard passes. Sozu is the only procurement
    # veto in the pinned single-player game.
    can_replace = (
        gold is not None
        and "RELIC.SOZU" not in relics
        and any(
            r.role == "shop_potion"
            and r.identity
            and r.fields.get("is_stocked")
            and r.fields["price"] <= gold
            for r in decision.board
        )
    )
    menu = list(decision.menu)
    for i, (row, (first, _)) in enumerate(zip(menu, decision.refs, strict=True)):
        if row.role == "discard_potion":
            # empty_slots is the count AFTER discarding.
            if values(row).get("shop.empty_slots") == 1:
                menu[i] = _correct(row, {"shop.frees_slot_for_affordable_shop_potion": can_replace})
        elif (
            row.role == "use_potion"
            and first >= 0
            and (
                decision.board[first].identity == "POTION.ENTROPIC_BREW"
                and "RELIC.SOZU" not in relics
                and "shop.empty_slots" in values(row)
            )
        ):
            menu[i] = _correct(
                row,
                {
                    "shop.empty_slots": 0,
                    "shop.potion_delta": values(row)["shop.empty_slots"] - 1,
                },
            )
        elif row.role == "buy_card" and refund:
            after = gold - row.fields["price"] + refund
            available = values(row)["shop.removal_available"]
            menu[i] = _correct(
                row,
                {
                    "shop.gold_after": after,
                    "shop.gold_after_ratio": after / max(1, gold),
                    "shop.removal_affordable": available
                    and after >= decision.board[0].fields["card_removal_cost"],
                },
            )
        elif (
            row.role == "buy_relic"
            and first >= 0
            and decision.board[first].identity == "RELIC.MEMBERSHIP_CARD"
        ):
            fields = values(row)
            if fields["shop.removal_available"]:
                # MerchantEntry truncates the discounted nonnegative price.
                price = decision.board[0].fields["card_removal_cost"] // 2
                menu[i] = _correct(
                    row, {"shop.removal_affordable": fields["shop.gold_after"] >= price}
                )
    return replace(decision, menu=tuple(menu)).validate()


_TYPES = ("card", "potion", "relic")
FIELDS = (
    "gold_after",
    "gold_after_ratio",
    "spend",
    "refunded",
    "discount",
    "removal_available",
    "removal_cost",
    "removal_affordable",
    "empty_slots",
    "potion_delta",
    "slot_gain",
    "procurement_blocked",
    "frees_slot",
    "can_replace",
    "courier_unknown",
    "upgraded_stock",
    "affordable_upgraded",
    "maw_breaks",
    "maw_active_after",
    "random_potions",
    "offered_potions",
    "potion_overflow",
    "potion_keep_capacity",
    "heal",
    "max_hp",
    "gold_gain",
    "fake_fight",
    "belt_buckle_ready",
    "next_removal",
    "cancel",
    "pending",
    "nested",
    "unknown_effect",
    *(
        f"{group}_{kind}"
        for group in ("visible", "cheapest", "affordable", "within_gold")
        for kind in _TYPES
    ),
)
ACTION_FIELDS = tuple("shop." + k for k in FIELDS)


@dataclass(frozen=True)
class Stock:
    kind: str
    price: int
    card_type: str | None = None
    upgradeable: bool = False


@dataclass(frozen=True)
class Pending:
    """Public inventory carried only across the initiating merchant prompt."""

    kind: str
    stock: tuple[Stock, ...]
    price: int
    available: bool
    removal: int | None
    relic: str | None


def _stock(decision, inventory=None):
    for i, row in enumerate(decision.board):
        if not row.role.startswith("shop_") or not row.identity:
            continue
        fields = row.fields
        if fields.get("is_stocked") and "price" in fields:
            card = None
            if row.role == "shop_card":
                card = inventory.cards[i] if inventory else Card.read(row)
            yield (
                i,
                Stock(
                    row.role[5:],
                    fields["price"],
                    card.type if card else None,
                    card is not None and card.level < manifest.CATALOG[card.key]["max"],
                ),
            )


def pending(decision, index):
    """Called after the original host command, never manufacture a selector."""
    row = decision.menu[index]
    if row.role not in ("remove_card", "buy_relic"):
        return None
    left = decision.refs[index][0]
    ctx = decision.board[0].fields
    item = decision.board[left] if left >= 0 else None
    return Pending(
        row.role,
        tuple(s for j, s in _stock(decision) if j != left),
        item.fields["price"] if item else ctx["card_removal_cost"],
        bool(ctx.get("card_removal_available")),
        ctx.get("card_removal_cost"),
        item.identity if item else None,
    )


def _potion(out, key, owner, room, empty, known):
    """Only for an actual, bound out-of-combat use. Slot frees before OnUse."""
    if key == "POTION.ENTROPIC_BREW":
        if not known or (empty is None and "RELIC.SOZU" not in owner.relics):
            out.pop("potion_delta")
            out["unknown_effect"] = True
            return None
        if "RELIC.SOZU" in owner.relics:
            out["random_potions"] = 0
            return empty
        if empty is not None:
            out.update(random_potions=empty, potion_delta=empty - 1)
            return 0
    elif key == "POTION.FRUIT_JUICE":
        gain = 5 if owner.maximum is None else min(5, 999_999_999 - owner.maximum)
        out.update(max_hp=gain, heal=gain)
    elif key in ("POTION.AMBERGRIS", "POTION.BLOOD_POTION"):
        if owner.hp is not None and owner.maximum is not None:
            amount = owner.maximum // (2 if key == "POTION.AMBERGRIS" else 5)
            out.update(heal=min(amount, owner.maximum - owner.hp))
    elif key == "POTION.FOUL_POTION":
        if room == "FakeMerchant":
            out["fake_fight"] = True
        elif room == "Shop" and known:
            gold = owner.gain(100)
            gain = owner.relics.count("RELIC.DRAGON_FRUIT") if gold else 0
            out.update(gold_gain=gold, max_hp=gain, heal=gain)
        else:
            out["unknown_effect"] = True
    else:
        out["unknown_effect"] = True
    return empty


def _stock_after(out, stock, gold, removal, available, empty, blocked, discount, eggs):
    # floor(floor(price) / 2) is exact even with an existing Courier.
    def price(value):
        return value // 2 if discount else value

    out.update(discount=discount, removal_available=available)
    if available and removal is not None:
        out["removal_cost"] = price(removal)
    if not available:
        out["removal_affordable"] = False
    elif removal is not None and gold is not None:
        out["removal_affordable"] = gold >= price(removal)
    for kind in _TYPES:
        prices = [price(s.price) for s in stock if s.kind == kind]
        out["visible_" + kind] = len(prices)
        if prices:
            out["cheapest_" + kind] = min(prices)
        if gold is not None:
            n = sum(p <= gold for p in prices)
            out["within_gold_" + kind] = n
            if (
                kind != "potion"
                or (empty is not None and blocked is not None)
                or empty == 0
                or blocked
                or not n
            ):
                out["affordable_" + kind] = n if kind != "potion" or (empty and not blocked) else 0
    if eggs:
        improved = [s for s in stock if s.upgradeable and s.card_type in eggs]
        out["upgraded_stock"] = len(improved)
        if gold is not None:
            out["affordable_upgraded"] = sum(price(s.price) <= gold for s in improved)


def describe(decision, state, actions, nested=None, *, inventory=None):
    """Append S16 consequences only. S15 records and the legal action list stay frozen."""
    shop = state["decision"] == "shop"
    if not (
        shop or nested or any(r.role in ("use_potion", "discard_potion") for r in decision.menu)
    ):
        return
    owner = inventory.owner if inventory else Owner.read(decision)
    known = state["player"].get("relics") is not None
    listed = tuple(_stock(decision, inventory)) if shop else ()
    player = next(r.fields for r in decision.board if r.role == "player")
    gold = player.get("gold")
    slots = player.get("potion_capacity")
    occupancy = player["potion_occupancy"]
    room = (state.get("context") or {}).get("room_type")
    if state.get("event_id") in ("FAKE_MERCHANT", "EVENT.FAKE_MERCHANT"):
        room = "FakeMerchant"
    elif shop and not room:
        room = "Shop"
    active = []
    for r in decision.board:
        if r.identity != "RELIC.MAW_BANK" or r.role != "relic":
            continue
        spent = r.fields.get("is_used_up")
        if projection.tag("status", "Disabled") in r.tags:
            active.append(False)
        elif spent is not None:
            active.append(not spent)
        elif projection.tag("status", "Normal") in r.tags:
            active.append(True)
    for i, (row, (left, _), action) in enumerate(
        zip(decision.menu, decision.refs, actions, strict=True)
    ):
        kind = row.role
        use = kind in ("use_potion", "discard_potion")
        buy = kind in ("buy_card", "buy_relic", "buy_potion", "remove_card")
        if not (use or (shop and buy) or nested):
            continue
        item = decision.board[left] if left >= 0 else None
        ctx = decision.board[0].fields
        cancel = kind == "skip_select"
        out = {}
        fee = 0
        owned = list(owner.relics)
        bought = None
        if nested:
            stock, available, removal = nested.stock, nested.available, nested.removal
            bought = nested.relic
            out.update(nested=True, cancel=cancel, pending=False)
            if nested.kind == "remove_card" and not cancel:
                fee, available = nested.price, False
            # Relics are paid before AfterObtained. A cancelled Mirror does
            # not undo that purchase. Removal charges only on confirmation.
            if nested.kind == "buy_relic":
                buy = True
        else:
            removal, available = (
                ctx.get("card_removal_cost"),
                bool(ctx.get("card_removal_available")),
            )
            stock = tuple(s for j, s in listed if j != left)
            if kind == "remove_card":
                fee, available = removal, False
                out.update(pending=True, next_removal=True)
            elif buy:
                fee = item.fields["price"]
                if kind == "buy_relic":
                    bought = item.identity
                    owned.append(bought)
                    if bought in ("RELIC.DOLLYS_MIRROR", "RELIC.CAULDRON", "RELIC.EMPTY_CAGE"):
                        out["pending"] = True
        blocked = "RELIC.SOZU" in owned if known or bought == "RELIC.SOZU" else None
        empty = None if slots is None else slots - occupancy
        out["spend"] = fee
        if blocked is not None:
            out["procurement_blocked"] = blocked
        if use:
            out["potion_delta"] = -1
            if empty is not None:
                empty += 1
            if kind == "use_potion":
                empty = _potion(out, item.identity, owner, room, empty, known)
        elif kind == "buy_potion":
            out["potion_delta"] = 1
            if empty is not None:
                empty -= 1
        elif not nested and bought in (
            "RELIC.STRAWBERRY",
            "RELIC.PEAR",
            "RELIC.MANGO",
            "RELIC.LEES_WAFFLE",
        ):
            amount = {
                "RELIC.STRAWBERRY": 7,
                "RELIC.PEAR": 10,
                "RELIC.MANGO": 14,
                "RELIC.LEES_WAFFLE": 7,
            }[bought]
            gain = amount if owner.maximum is None else min(amount, 999_999_999 - owner.maximum)
            out["max_hp"] = gain
            if bought != "RELIC.LEES_WAFFLE":
                out["heal"] = gain
            elif owner.maximum is not None and owner.hp is not None:
                out["heal"] = owner.maximum + gain - owner.hp
        elif bought == "RELIC.POTION_BELT" and not nested:
            out["slot_gain"] = 2
            if empty is not None:
                empty += 2
        elif bought == "RELIC.CAULDRON" and not nested:
            out["offered_potions"] = 5
            if blocked is None:
                empty = None
            elif empty is not None or blocked:
                capacity = 0 if blocked else min(empty, 5)
                out.update(potion_keep_capacity=capacity, potion_overflow=5 - capacity)
                if capacity:
                    empty = None  # The player may skip or swap rewards.
        if empty is not None:
            out["empty_slots"] = empty
            if use:
                out["frees_slot"] = empty > slots - occupancy
            if "RELIC.BELT_BUCKLE" in owned:
                out["belt_buckle_ready"] = empty == slots + out.get("slot_gain", 0)
        refund = None if action.get("add.unknown_relics") else action.get("add.gold", 0)
        if kind == "buy_card" and refund is not None:
            out["refunded"] = refund
        gold_unknown = (
            kind == "use_potion"
            and out.get("unknown_effect")
            and item.identity != "POTION.ENTROPIC_BREW"
        )
        after = (
            None
            if gold is None or refund is None or gold_unknown
            else gold - fee + refund + out.get("gold_gain", 0)
        )
        if after is not None:
            out.update(gold_after=after, gold_after_ratio=after / max(1, gold))
        if (shop or nested) and not out.get("fake_fight"):
            discount = bought == "RELIC.MEMBERSHIP_CARD" and room != "FakeMerchant"
            # MerchantRelicEntry returns Cost again after obtaining the relic.
            spent = nested.price if nested and nested.kind == "buy_relic" else fee
            if discount:
                spent //= 2
            if active:
                out.update(
                    maw_breaks=bool(any(active) and spent > 0),
                    maw_active_after=bool(any(active) and spent == 0),
                )
            if known or not buy or kind == "remove_card":
                out["courier_unknown"] = bool(
                    buy
                    and kind != "remove_card"
                    and "RELIC.THE_COURIER" in owned
                    and room != "FakeMerchant"
                )
            eggs = {t for k, t in EGGS.items() if k in owned and (buy or (nested and not cancel))}
            _stock_after(out, stock, after, removal, available, empty, blocked, discount, eggs)
            if use and "frees_slot" in out and "affordable_potion" in out:
                out["can_replace"] = bool(
                    slots == occupancy and out["frees_slot"] and out["affordable_potion"]
                )
        action.update(("shop." + k, v) for k, v in out.items())
