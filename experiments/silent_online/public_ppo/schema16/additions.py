"""One v114 consequence model for every permanent card addition.

CardCmd.Transform calls ModifyCardBeingAddedToDeck and AfterCardChangedPiles
with null clonedBy, just like ordinary CardPileCmd.Add. Dolly's Mirror also
adds its copied card with null clonedBy. Only Bing Bong's *own* copies bypass
further duplication. Lucky Fysh pays each grant via PlayerCmd.GainGold.
"""

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from operator import attrgetter

from . import public_codec
from .base import calc, calc_macro, manifest, projection, selection
from .deck import Card, EGGS, SUMMARY, _MODIFIERS, counts, summarize

ADD_FIELDS = (
    "originals",
    "added",
    "removed",
    "extra_copies",
    "egg_upgrades",
    "gold",
    "grants",
    "dragon_fruit",
    "periapt",
    "book_triggers",
    "book_after",
    "book_heal",
    "max_hp",
    "hp",
    "unrevealed",
    "incremental",
    "copies_base",
    "copies_upgraded",
    "after_size",
    "after_upgrade_fraction",
    "skip",
    "pending_return",
    "pending_choice",
    "pending_relic",
    "unknown_relics",
)
ACTION_FIELDS = tuple("add." + k for k in ADD_FIELDS) + tuple("delta." + k for k in SUMMARY)
CONTEXT_FIELDS = tuple("deck." + k for k in (*SUMMARY, "upgrade_fraction", "upgrade_levels"))


@dataclass(frozen=True)
class Owner:
    relics: tuple
    books: tuple
    hp: int | None
    maximum: int | None

    @classmethod
    def read(cls, decision):
        p = next(r.fields for r in decision.board if r.role == "player")
        # Toy Box leaves melted relics in the public inventory. The hooks
        # used below are inactive when Player.MeltRelicInternal disables them.
        disabled = projection.tag("status", "Disabled")
        rows = [r for r in decision.board if r.role == "relic" and disabled not in r.tags]
        books = []
        for r in rows:
            if r.identity == "RELIC.BOOK_OF_FIVE_RINGS":
                f = calc.values(r)
                counter = f.get("counter") if f.get("show_counter", True) else None
                # Five is the transient activation display. A later addition
                # may already have advanced the counter behind that display.
                books.append(counter if counter is not None and 0 <= counter < 5 else None)
        return cls(tuple(r.identity for r in rows), tuple(books), p.get("hp"), p.get("max_hp"))

    def gain(self, displayed):
        return calc_macro.gold_delta(0, displayed, self.relics)["gold_delta_effective"]

    def proceeds(self, originals, curses, *, prior=0, cloned=False):
        """For sequential include/omit, prior counts already committed original additions."""
        copies = 1 if cloned else 1 + self.relics.count("RELIC.BING_BONG")
        added = copies * originals
        per_grant = self.gain(15)
        grants = added * self.relics.count("RELIC.LUCKY_FYSH") if per_grant else 0
        # GainGold returns before AfterGoldGained on an Ectoplasm veto.
        dragon = grants * self.relics.count("RELIC.DRAGON_FRUIT")
        periapt = 6 * copies * curses * self.relics.count("RELIC.DARKSTONE_PERIAPT")
        gain = dragon + periapt
        out = dict(
            originals=originals,
            added=added,
            extra_copies=added - originals,
            gold=grants * per_grant,
            grants=grants,
            dragon_fruit=dragon,
            periapt=periapt,
        )
        if self.maximum is None or self.maximum + gain < 999_999_999:
            out["max_hp"] = gain
        else:
            out["max_hp"] = 999_999_999 - self.maximum
        if None not in self.books:
            old = [b + prior * copies for b in self.books]
            before = sum(x // 5 for x in old)
            triggers = sum((x + added) // 5 for x in old) - before
            out["book_triggers"] = triggers
            if len(old) == 1:
                out["book_after"] = (old[0] + added) % 5
            if self.hp is not None and self.maximum is not None:
                out["book_heal"] = min(max(0, self.maximum - self.hp - before * 20), triggers * 20)
        elif not added:
            out["book_triggers"] = 0
        if not out.get("book_triggers", 1):
            out["book_heal"] = 0
        if "book_heal" in out:
            out["hp"] = out["max_hp"] + out["book_heal"]
        return out


def _replacement(card, source, owner):
    ident = source.get("id")
    if ident == "RELIC.CLAWS":
        target = Card("CARD.MAUL", int(bool(card.level)))
        if card.enchant:
            compatible = (source.get("amounts") or {}).get("compatible")
            if compatible is None and card.enchant in _MODIFIERS:
                # Maul is a non-basic, playable attack, with a fixed energy
                # cost, no block, no Defend tag and no local Exhaust.
                compatible = card.enchant not in {
                    "GOOPY",
                    "IMBUED",
                    "NIMBLE",
                    "SOULS_POWER",
                    "SPIRAL",
                }
            if compatible:
                target = replace(
                    target, enchant=card.enchant, amount=card.amount, disabled=card.disabled
                )
            elif compatible is None:
                # The identity is known but the carried modifier is not.
                target = replace(target, enchant="UNRESOLVED")
        return target
    if ident == "EVENT.WOOD_CARVINGS":
        fixed = source.get("result_id")
        if fixed in ("CARD.PECK", "CARD.TORIC_TOUGHNESS"):
            return Card(fixed)
        # A standalone save can lack the previous Bird/Torus choice. Either
        # card is upgradable and only Attack and Skill are possible here.
        upgrades = {egg in owner.relics for egg in ("RELIC.MOLTEN_EGG", "RELIC.TOXIC_EGG")}
        return Card(None, int(upgrades.pop()) if len(upgrades) == 1 else None, "Normal")
    pool = selection.transform_pool(card.key)
    if not pool:
        return Card(None, None)
    if pool in ("CURSE", "STATUS"):
        return Card(None, 0, pool.title())
    level = (
        1
        if ident == "RELIC.ASTROLABE" or all(k in owner.relics for k in EGGS)
        else (None if any(k in owner.relics for k in EGGS) else 0)
    )
    return Card(None, level, "Normal")


_REMOVAL_REWARD = {
    "EVENT.WELLSPRING": "CARD.GUILTY",
    "EVENT.FIELD_OF_MAN_SIZED_HOLES": "CARD.NORMALITY",
    "EVENT.LUMINOUS_CHOIR": "CARD.SPORE_MIND",
    "RELIC.PRESERVED_FOG": "CARD.FOLLY",
}


def _after_remove(selected, source, state):
    """Some selectors have one deterministic grant after the entire removal."""
    if not selected or (state.get("subset_progress") or {}).get("selected"):
        return ()
    ident = source.get("id")
    if ident in _REMOVAL_REWARD:
        return (Card(_REMOVAL_REWARD[ident]),)
    if ident == "EVENT.AMALGAMATOR":
        for kind in ("STRIKE", "DEFEND"):
            if all(c.key.startswith("CARD." + kind + "_") for c in selected):
                return (Card("CARD.ULTIMATE_" + kind),)
        return (Card(None, None, "Normal"),)
    return ()


def _selector(selected, source, state, owner):
    """Return cards out, additions, and in-place edits. Only deck abilities qualify."""
    purpose, entry = source["purpose"], source.get("entry")
    if purpose == "remove":
        return selected, _after_remove(selected, source, state), ()
    if purpose in ("upgrade", "smith"):
        return selected, (), tuple(c.upgrade() for c in selected)
    if purpose == "enchant":
        offer = state.get("card_selection") or {}
        if offer.get("enchantment_id") and "amount" in offer:
            name = projection.resolve(offer["enchantment_id"], "ENCHANTMENT").split(".")[-1]
            reset = (source.get("amounts") or {}).get("replace", False)
            return (
                selected,
                (),
                tuple(
                    replace(
                        c,
                        enchant=name,
                        amount=offer["amount"]
                        + (c.amount or 0 if c.enchant == name and not reset else 0),
                        disabled=False,
                    )
                    for c in selected
                ),
            )
    if purpose == "duplicate" and source.get("id") == "RELIC.DOLLYS_MIRROR":
        return (), selected, ()
    if purpose == "choose_add" and entry == "FromSimpleGridForRewards":
        return (), selected, ()
    if purpose == "choose_add" and entry == "FromChooseACardScreen":
        if source.get("id") in (
            "RELIC.MASSIVE_SCROLL",
            "RELIC.LEAD_PAPERWEIGHT",
            "RELIC.HEFTY_TABLET",
        ):
            return (
                (),
                selected + ((Card("CARD.INJURY"),) if source["id"] == "RELIC.HEFTY_TABLET" else ()),
                (),
            )
    if purpose == "transform" and (
        entry == "FromDeckForTransformation"
        or source.get("id") in {"EVENT.WOOD_CARVINGS", "RELIC.CLAWS", "RELIC.ASTROLABE"}
    ):
        return selected, tuple(_replacement(c, source, owner) for c in selected), ()
    return None


def _change(decision, i, source, state, owner, cards, dowsing):
    row = decision.menu[i]
    left, right = decision.refs[i]
    kind = row.role
    if (
        kind in ("select_card_reward", "skip_card_reward", "skip_select")
        and source
        and source.get("entry") == "FromChooseACardScreen"
    ):
        selected = (cards[left],) if kind == "select_card_reward" else ()
        return _selector(selected, source, state, owner)
    if kind in ("skip_card_reward", "skip_select", "omit_card", "choose_card_reward_alternative"):
        return (), (), ()
    if kind in ("select_card_reward", "buy_card"):
        return (), (cards[left],), ()
    if kind == "select_bundle":
        return (
            (),
            tuple(
                Card.read(r)
                for r in decision.board[left].children
                if r.role == "bundle_card"
                for _ in range(int(r.fields["count"]))
            ),
            (),
        )
    if kind in ("include_card", "select_cards"):
        return _selector(tuple(cards[j] for j in (left, right) if j >= 0), source, state, owner)
    if kind == "select_map_node" and projection.tag("type", "Unknown") in decision.board[left].tags:
        # Dowsing transforms on the fourth ? before entering that room.
        # A single copy can also be followed from its public acquisition.
        # The minimum of several counters never proves how many will finish.
        deck = [c for j, c in cards.items() if decision.board[j].role == "deck"]
        quests = [
            (c, raw.get("stats") or {})
            for c, raw in zip(deck, state["player"].get("deck") or (), strict=True)
            if c.key == "CARD.DOWSING"
        ]
        finished = []
        for quest, stats in quests:
            left = stats.get("rooms", stats.get("Rooms", dowsing if len(quests) == 1 else None))
            if type(left) not in (int, float) or left not in (1, 2, 3, 4):
                return None
            if left == 1:
                finished.append(quest)
        if finished:
            return tuple(finished), (Card("CARD.ABUNDANCE"),) * len(finished), ()
    if kind == "choose_option" and state["decision"] == "rest_site":
        if state.get("player", {}).get("deck") is not None:
            deck = tuple(c for j, c in cards.items() if decision.board[j].role == "deck")
            if projection.tag("option_id", "CLONE") in decision.board[left].tags:
                return (), tuple(c for c in deck if c.enchant == "CLONE"), ()
            if projection.tag("option_id", "HATCH") in decision.board[left].tags:
                # Byrdpip.AfterObtained transforms every egg in the deck.
                eggs = tuple(c for c in deck if c.key == "CARD.BYRDONIS_EGG")
                return eggs, (Card("CARD.BYRD_SWOOP"),) * len(eggs), ()
    if kind == "choose_option" and state["decision"] == "event_choice":
        # Only an unambiguous, displayed, immediate grant. A transform target
        # or a dynamic name in event text alone is not an acquisition.
        option = decision.board[left]
        facts = calc.values(option)
        additions = [
            r
            for r in option.children
            if r.role == "event_gain_item" and (r.identity or "").startswith("CARD.")
        ]
        if (
            additions
            and not any(
                k in facts
                for k in (
                    "event.transform",
                    "event.lose_card",
                    "event.remove",
                    "event.missing",
                    "event.into",
                    "event.fight",
                )
            )
            and not any(r.role == "event_lose_item" for r in option.children)
        ):
            gains = tuple(
                Card(r.identity, r.prior.level)
                for r in additions
                for _ in range(int(r.fields.get("quantity", 1)))
            )
            if facts.get("event.duplicate_deck"):
                # Reflections.Shatter uses the original size and clones each
                # card via CardPileCmd.Add before granting Bad Luck.
                if state["player"].get("deck") is None:
                    return None
                gains = (
                    tuple(c for j, c in cards.items() if decision.board[j].role == "deck") + gains
                )
            if facts.get("event.random_curses"):
                # Distinguished Cape exposes the number and pool, never the draws.
                gains = (Card(None, 0, "Curse"),) * int(facts["event.random_curses"]) + gains
            return (), gains, ()
    return None


_card_fields = attrgetter(*Card.__dataclass_fields__)
_cards = {}
_CARD_LIMIT = 1024


@lru_cache(maxsize=1)
def _card_prefixes(codec):
    # Prefixes retain only exact immutable fields. The card key is still the
    # complete canonical encoding including all descendants, in owner order.
    return codec.make_cache()


def _read_card(row, codec, key=None):
    # Include every overflow, enchantment and affliction, even on a hit.
    # Cache only the small immutable Card fields, never a public Record.
    if codec is None or type(row) is not projection.Record:
        return Card.read(row)
    if key is None:
        data = public_codec._records(codec, (row,), (), _card_prefixes(codec))
        if data is NotImplemented:
            return Card.read(row)
        key = data[0]
    if len(key) > 4096:
        return Card.read(row)
    cached = _cards.get(key)
    if cached is not None:
        return Card(*cached)
    card = Card.read(row)
    values = _card_fields(card)
    if all(v is None or type(v) in (int, float, str, bool, frozenset) for v in values):
        if len(_cards) >= _CARD_LIMIT:
            _cards.clear()
        _cards[key] = values
    return card


@dataclass(frozen=True)
class Inventory:
    """One local read of the projected inventory. Never persist host rows."""

    owner: Owner
    cards: dict
    deck: tuple

    @classmethod
    def read(cls, decision):
        codec = public_codec.load()
        rows = {i: r for i, r in enumerate(decision.board)
                if r.role in ("deck", "reward", "shop_card", "selectable") and r.identity}
        keys = NotImplemented
        if codec is not None and rows:
            keys = codec.card_keys(tuple(rows.values()), _card_prefixes(codec), public_codec._types())
        if keys is NotImplemented:
            cards = {i: _read_card(r, codec) for i, r in rows.items()}
        else:
            cards = {i: _read_card(rows[i], codec, k) for i, k in zip(rows, keys, strict=True)}
        deck = tuple(c for i, c in cards.items() if decision.board[i].role == "deck")
        return cls(Owner.read(decision), cards, deck)


def describe(decision, state, source=None, *, inventory=None, dowsing=None):
    """Align deck change vectors with the supplied, unmodified legal menu."""
    inventory = inventory or Inventory.read(decision)
    owner, cards, deck = inventory.owner, inventory.cards, inventory.deck
    copies = Counter((c.key, bool(c.level)) for c in deck)
    has_deck = state.get("player", {}).get("deck") is not None
    summary = summarize(deck) if has_deck else {}
    if summary:
        summary["upgrade_fraction"] = summary["upgraded"] / max(1, summary["size"])
        summary["upgrade_levels"] = sum(manifest.CATALOG[c.key]["max"] - c.level for c in deck)
    context = {"deck." + k: v for k, v in summary.items()}
    source = source or state.get("selection_source") or {}
    if state["decision"] == "card_select" or source.get("entry") == "FromChooseACardScreen":
        source = selection.provenance(state, source)
    prior = len((state.get("subset_progress") or {}).get("selected", ()))
    outputs = []
    for i, row in enumerate(decision.menu):
        result = {}
        outputs.append(result)
        change = _change(decision, i, source, state, owner, cards, dowsing)
        if change is None:
            continue
        removed, original, edited = change
        if original and state.get("player", {}).get("relics") is None:
            # Missing inventory cannot establish the copy multiplier, Eggs or
            # per-copy payments. The original acquisition count remains public.
            result.update({"add.originals": len(original), "add.unknown_relics": 1})
            continue
        new = tuple(c.acquired(owner.relics) for c in original)
        n = 1 + owner.relics.count("RELIC.BING_BONG")
        incremental = row.role in ("include_card", "omit_card")
        prior_adds = (
            prior
            if incremental and source["purpose"] in ("transform", "duplicate", "choose_add")
            else 0
        )
        info = owner.proceeds(len(new), sum(c.type == "Curse" for c in new), prior=prior_adds)
        info.update(
            removed=len(removed) - len(edited),
            incremental=incremental,
            skip=row.role in ("skip_card_reward", "skip_select", "omit_card"),
            unrevealed=sum(c.key is None for c in new) * n,
        )
        if source.get("id") == "RELIC.PAELS_TOOTH":
            info["pending_return"] = len(removed)
        settled = True
        if row.role == "choose_card_reward_alternative":
            # Reroll leaves the reward open. Pael's Wing completes it and
            # obtains a random relic on every second sacrifice. Never infer
            # the deck after that relic's (possibly interactive) pickup.
            option = decision.bindings[i].args["option_id"]
            settled = False
            if option == "REROLL":
                info["pending_choice"] = True
            elif option == "SACRIFICE":
                info["skip"] = True
                wings = [
                    calc.values(r)
                    for r in decision.board
                    if r.role == "relic" and r.identity == "RELIC.PAELS_WING"
                ]
                if len(wings) == 1 and wings[0].get("show_counter", True):
                    counter = wings[0].get("counter")
                    if counter in (0, 1):
                        info["pending_relic"] = counter == 1
                        settled = counter == 0
        if (
            row.role == "choose_option"
            and state["decision"] == "event_choice"
            and calc.values(decision.board[decision.refs[i][0]]).get("event.choose")
        ):
            info["pending_choice"] = True
        if all(c.key is not None for c in new):
            if not any(c.uncertain_upgrade for c in new):
                info["egg_upgrades"] = sum(
                    a.level != b.level for a, b in zip(original, new, strict=True)
                )
            if has_deck:
                for upgraded, key in ((False, "copies_base"), (True, "copies_upgraded")):
                    info[key] = sum(copies[c.key, upgraded] for c in new)
        if (
            any(c.key is None and c.type is None for c in new)
            and "RELIC.DARKSTONE_PERIAPT" in owner.relics
        ):
            for k in ("hp", "max_hp", "periapt"):
                info.pop(k, None)
        delta = counts(
            [*((c, -1) for c in removed), *((c, 1) for c in edited), *((c, n) for c in new)]
        )
        if has_deck and settled and not incremental and not info.get("pending_choice"):
            info["after_size"] = len(deck) + delta["size"]
            if not delta["unresolved.upgraded"]:
                info["after_upgrade_fraction"] = (summary["upgraded"] + delta["upgraded"]) / max(
                    1, info["after_size"]
                )
        result.update(("delta." + k, delta[k]) for k in SUMMARY)
        result.update(("add." + k, v) for k, v in info.items())
    return context, tuple(outputs)
