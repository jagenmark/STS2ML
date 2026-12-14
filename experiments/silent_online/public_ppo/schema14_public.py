"""S14-01 public host projection for the isolated Schema 14 CPU reference.

Only records and the macro flag are model inputs. refs resolves command indices
to local rows. Never put an engine handle, seed, save or opaque nested object
in a record. The public host exports pile multisets. A public memory adapter
may additionally provide known_draw (a list of revealed cards, next first).
No knowledge is inferred from host storage order.

Combat pools the permanent deck into counts. Each distinct modifier with its
amount has a separate sparse histogram over affected identities. Public piles
group exact visible duplicates. Macro deck cards, offers, hands and targets retain their own
rows. Attach intents and powers to the enemy row so even equal species with
different effects have distinct representations without a target index.
"""

from collections import Counter
from functools import lru_cache
import math


_PHASES = {"card_reward", "combat_play", "card_select", "map_select", "shop",
           "rest_site", "event_choice", "bundle_select"}
_PILES = ("draw_pile", "discard_pile", "exhaust_pile", "play_pile")
MAX_INTENTS = 8
MAX_CHILDREN = 7
MAX_SAME_POWER = 2
_CARD = tuple("""id type cost card_cost rarity can_play target_type upgrades max_upgrades
           costs_x star_cost stars_x exhaust_on_next_play retain_this_turn sly_this_turn
           enchantment enchantment_amount affliction affliction_amount stats_mode
           is_stocked on_sale""".split())
# DynamicVars in the reviewed card, equipment and event exports. Keep an
# explicit vocabulary at this nested boundary as well as at the document root.
_VARS = frozenset("""
accelerant accuracypower afterimagepower ancientcard block blur bombdamage bufferpower
calculatedblock calculateddamage calculatedhits calculatedshivs calculationbase calculationextra
cards cardthreshold cardtitles chobarbspower chokingdamage claritypower combats corrosivewave
curiousreduction damage damagedecrease damageturn dansemacabrepower demise dexteritypower
discount doompower elites enchantmentname energizedenergy energy equilibrium exhaustamount
expertisedexterity expertisestrength extrablock extradamage forge frail gold goldincrease heal
hitcount hploss hplossreduction hpthreshold incrementamount intangiblepower maxhp maxhploss
panachedamage phantombladespower platingpower poisonperturn poisonpower potions potionslots
power preptimepower radiancepower regenpower relics repeat replay ritualpower rollingboulderpower
rooms sappingvulnerable sappingweak serpentformpower shivs speedsterpower starnextturnpower
stars startercard starterrelic stranglepower strengthloss strengthpower summon swift thornspower
turns upgradedrelic vigorpower violencehits vulnerablepower weakpower wisdomcards
enchantment1 enchantment2 enchantment3 enchantment1amount enchantment2amount enchantment3amount
card card1 card2 cursetitle weapontitle wingstitle shieldtitle resistcurse currentdishtitle lastdishtitle
bathrobesdescription bathtoweldescription drinkrelicname relicname randomrelic
toprelicnew toprelicowned middlerelicnew middlerelicowned bottomrelicnew bottomrelicowned
prize1 prize2 prize3 negotiatecostkey paymentplancount thermalbathscost taketimehploss
birdcard toriccard snakeenchantment boneteacost emberteacost boneteadescription emberteadescription teaofdiscourtesydescription
curse enchantment envenompower foulpotions potion pricklyspongegold relic times visits wishes randomcard
""".split())
_MOD_FIELDS = ("id", "amount", "show_counter", "counter", "status")
_MOD_PAIRS = {name: tuple((k, name + "." + k) for k in _MOD_FIELDS)
              for name in ("enchantment_state", "affliction_state")}
_UPGRADE_COST_PAIR = (("cost", "upgrade.cost"),)
_EQUIP_FIELDS = ("id", "cost", "is_stocked", "can_use", "can_discard", "can_procure",
                 "target_type", "show_counter", "counter", "status", "is_used_up", "stack_count")
_RULE_PAIRS = tuple((k, "rule." + k) for k in ("unit", "threshold", "remaining", "effect", "effect_amount"))
_HEALTH_FIELDS = ("hp", "max_hp", "block")
_POWER_FIELDS = ("amount", "display_amount")
_ENEMY_FIELDS = ("is_reviving", "intends_attack", "form")
_INTENT_KEYS = ("type", "damage", "hits", "total_damage", "status_count")
_INTENT_PAIRS = tuple(tuple((k, f"intent.{i}.{k}") for k in _INTENT_KEYS) for i in range(MAX_INTENTS))
_CTX_KEYS = ("act", "act_name", "floor", "room_type", "second_boss_id")
_BOARD_CTX_KEYS = ("round", "energy", "max_energy", "stars", "max_stars", "orb_slots",
                   "draw_pile_count", "discard_pile_count", "exhaust_pile_count")
_STATE_CTX_KEYS = ("decision", "act", "act_name", "floor", "event_id",
                   "min_select", "max_select", "can_skip", "can_leave", "gold_earned",
                   "card_removal_cost", "card_removal_available", "from_event")
_SEL_PAIRS = tuple((k, "selection." + k) for k in ("kind", "enchantment_id", "amount"))
_SRC_PAIRS = tuple((k, "source." + k) for k in ("id", "kind"))
_HIST_KEYS = ("id", "round", "phase", "option_id", "row", "col", "target_id")
_VAR_KEY_CACHE = {}


def _var_out_key(prefix, name):
    k = (prefix, name)
    res = _VAR_KEY_CACHE.get(k)
    if res is None:
        res = _VAR_KEY_CACHE[k] = prefix + name
    return res


def _put_fields(result, item, keys):
    for key in keys:
        value = item.get(key)
        if value is None:
            continue
        t = type(value)
        if t is int or t is str:
            result[key] = value
        elif t is bool:
            result[key] = int(value)
        elif t is float:
            if not math.isfinite(value):
                raise ValueError(f"Invalid public scalar {key}")
            result[key] = value
        elif isinstance(value, (str, int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"Invalid public scalar {key}")
            result[key] = int(value) if isinstance(value, bool) else value
        else:
            raise ValueError(f"Invalid public scalar {key}")


def _put_prefixed(result, item, pairs):
    for key, out_key in pairs:
        value = item.get(key)
        if value is None:
            continue
        t = type(value)
        if t is int or t is str:
            result[out_key] = value
        elif t is bool:
            result[out_key] = int(value)
        elif t is float:
            if not math.isfinite(value):
                raise ValueError(f"Invalid public scalar {out_key}")
            result[out_key] = value
        elif isinstance(value, (str, int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"Invalid public scalar {out_key}")
            result[out_key] = int(value) if isinstance(value, bool) else value
        else:
            raise ValueError(f"Invalid public scalar {out_key}")


def _fields(item, keys, prefix=""):
    result = {}
    if not prefix:
        _put_fields(result, item, keys)
        return result
    for key in keys:
        value = item.get(key)
        if value is None:
            continue
        if not isinstance(value, (str, int, float)) or isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Invalid public scalar {prefix}{key}")
        result[prefix + key] = int(value) if isinstance(value, bool) else value
    return result


def _put_variables(result, item, key="vars", prefix=""):
    data = item.get(key)
    if not data:
        return
    full_prefix = prefix + key + "."
    seen = None
    is_top_vars = (key == "vars" and not prefix)
    for k, v in data.items():
        name = k.lower()
        if is_top_vars:
            if name == "drinkrandompotion":
                # Stone of All Time displays the potion sacrificed by LIFT.
                name = "potion"
            if (v == "TOY_BOX.waxRelicPrefix"
                    and name in ("relic", "toprelicowned", "middlerelicowned", "bottomrelicowned")):
                # These fields expose only the Wax {Title} wrapper, without the inner title.
                v = "TOY_BOX.title"
        if name not in _VARS:
            if isinstance(v, str):
                raise ValueError(f"Unreviewed public string variable {k!r}")
            continue
        if seen is None:
            seen = {name}
        elif name in seen:
            raise ValueError(f"Duplicate public variable {name!r}")
        else:
            seen.add(name)
        if v is None:
            continue
        out_key = _var_out_key(full_prefix, name)
        t = type(v)
        if t is int or t is str:
            result[out_key] = v
        elif t is bool:
            result[out_key] = int(v)
        elif t is float:
            if not math.isfinite(v):
                raise ValueError(f"Invalid public scalar {out_key}")
            result[out_key] = v
        elif isinstance(v, (str, int, float)):
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(f"Invalid public scalar {out_key}")
            result[out_key] = int(v) if isinstance(v, bool) else v
        else:
            raise ValueError(f"Invalid public scalar {out_key}")


def _variables(item, key="vars", prefix=""):
    result = {}
    _put_variables(result, item, key, prefix)
    return result


def _identity(item):
    val = item.get("id")
    if type(val) is str and val:
        return val
    if not isinstance(val, str) or not val:
        raise ValueError("Missing public model id")
    return val


def _card(item):
    if item.get("is_stocked") is not False:
        _identity(item)
    row = {}
    _put_fields(row, item, _CARD)
    if "upgrades" not in row:
        row["upgrades"] = int(bool(item.get("upgraded")))
    _put_variables(row, item, "stats")
    for name in ("enchantment_state", "affliction_state"):
        mod = item.get(name)
        if mod:
            _put_prefixed(row, mod, _MOD_PAIRS[name])
            _put_variables(row, mod, "vars", name + ".")
    preview = item.get("after_upgrade")
    if preview:
        _put_prefixed(row, preview, _UPGRADE_COST_PAIR)
        _put_variables(row, preview, "stats", "upgrade.")
    kw = item.get("keywords")
    if kw:
        for word in sorted(kw):
            row["keywords." + word] = 1
    if preview:
        for field in ("added_keywords", "removed_keywords"):
            words = preview.get(field)
            if words:
                for word in sorted(words):
                    row[field + "." + word] = 1
    return row


def _equipment(item):
    if item.get("is_stocked") is not False:
        _identity(item)
    row = {}
    _put_fields(row, item, _EQUIP_FIELDS)
    _put_variables(row, item)
    rule = item.get("counter_rule")
    if rule:
        _put_prefixed(row, rule, _RULE_PAIRS)
    return row


def _put_health(row, item):
    _put_fields(row, item, _HEALTH_FIELDS)
    max_hp = row.get("max_hp")
    if max_hp and "hp" in row:
        row["hp_fraction"] = row["hp"] / max_hp


def _health(item):
    row = {}
    _put_health(row, item)
    return row


def _powers(items):
    for power in items or ():
        if power.get("visible", True):
            row = {"id": _identity(power)}
            _put_fields(row, power, _POWER_FIELDS)
            yield row


def _enemy(item):
    row = {"id": _identity(item)}
    _put_health(row, item)
    _put_fields(row, item, _ENEMY_FIELDS)
    row["targetable"] = int(bool(item.get("targetable", True)) and not item.get("is_reviving")
                            and item.get("hp", 1) > 0)
    intents = item.get("intents")
    if intents:
        for i, intent in enumerate(intents):
            if i >= MAX_INTENTS:
                raise ValueError("Public intent count exceeds vocabulary contract")
            if not intent.get("type"):
                raise ValueError("Missing public intent type")
            _put_prefixed(row, intent, _INTENT_PAIRS[i])
    powers = item.get("powers")
    if powers:
        seen = {}
        for power in powers:
            if not power.get("visible", True):
                continue
            name = _identity(power)
            cnt = seen.get(name, 0)
            if cnt >= MAX_SAME_POWER:
                raise ValueError("Repeated power exceeds vocabulary contract")
            seen[name] = cnt + 1
            pfx = f"power.{name}.{cnt}."
            row[pfx + "id"] = name
            for pk in _POWER_FIELDS:
                val = power.get(pk)
                if val is None:
                    continue
                t = type(val)
                if t is int or t is str:
                    row[pfx + pk] = val
                elif t is bool:
                    row[pfx + pk] = int(val)
                elif isinstance(val, (int, float, str)):
                    if isinstance(val, float) and not math.isfinite(val):
                        raise ValueError(f"Invalid public scalar {pfx}{pk}")
                    row[pfx + pk] = int(val) if isinstance(val, bool) else val
                else:
                    raise ValueError(f"Invalid public scalar {pfx}{pk}")
    return row


def _pool(items, modifiers=None):
    """Keep magnitudes numeric. No card x modifier or card x level vocabulary."""
    counts = Counter()
    for card in items:
        ident = _identity(card)
        counts["copies." + ident] += 1
        level = card.get("upgrades", int(bool(card.get("upgraded"))))
        if type(level) is not int or level < 0:
            raise ValueError("Invalid public upgrade level")
        if level:
            counts[f"upgraded.{ident}"] += 1
            counts[f"levels.{ident}"] += level
        for kind in ("enchantment", "affliction"):
            mod = card.get(kind + "_state") or {}
            name = _identity(mod) if mod else card.get(kind)
            if name:
                if modifiers is None:
                    raise ValueError("Modified bundles require a public binding")
                field = kind + "_state.id" if mod else kind
                amount = mod.get("amount", card.get(kind + "_amount")) or 0
                if not isinstance(name, str) or type(amount) not in (int, float) or not math.isfinite(amount):
                    raise ValueError(f"Invalid public {kind} or amount")
                modifiers.setdefault((field, name, amount), Counter())["copies." + ident] += 1
    return dict(count=len(items), **dict(sorted(counts.items())))


def _pile_key(card):
    t = tuple(sorted(_card(card).items()))
    return repr(t), t


def _pile(items, lookup=None):
    # Project before grouping. Input indices, internal handles and even hidden
    # differences between otherwise equal copies must have no effect on order.
    grouped = Counter(lookup(c, _pile_key) if lookup else _pile_key(c) for c in items)
    for _, key in sorted(grouped):
        yield dict(key, count=grouped[(_, key)])


def _point(node):
    return node["row"], node["col"]


def _routes(state):
    """Summarize real paths by destination and retain reachable public edges.

    For each exact combination of shop and rest before the first elite, carry
    the least mandatory Monster count. An elite-free branch cannot contribute
    a cheaper prefix. Unknown rooms never count as Monsters.
    """
    choices = state.get("choices") or ()
    nodes = {}
    for level in state.get("map_rows") or ():
        for node in level:
            key = _point(node)
            if key in nodes:
                raise ValueError("Duplicate public map coordinate")
            nodes[key] = node
    if boss := state.get("map_boss"):
        if "row" in boss and "col" in boss:
            nodes.setdefault(_point(boss), boss)
    roots = list(map(_point, choices))
    if not choices:
        current = state.get("current_coord") or next((n for n in nodes.values() if n.get("current")), None)
        if current:
            roots = ([k for k in nodes if k[0] == 1] if current["row"] == 0 else
                     [_point(c) for c in nodes[_point(current)].get("children") or ()])
    for choice in choices:
        key = _point(choice)
        if key not in nodes and key[0] == 0 and choice["type"] == "Ancient":
            nodes[key] = dict(choice, children=[n for k, n in nodes.items() if k[0] == 1])
        nodes.setdefault(key, choice)

    edges = {}

    @lru_cache(None)
    def visit(key):
        node = nodes[key]
        kind = node["type"]
        children = sorted(_point(c) for c in node.get("children") or ())
        if len(children) > MAX_CHILDREN:
            raise ValueError("Map child count exceeds vocabulary contract")
        if any(c not in nodes or c[0] <= key[0] for c in children) or len(set(children)) != len(children):
            raise ValueError("Invalid public map edge")
        edges[key] = children
        if kind == "Boss":
            return 1, 0, 0, {}
        paths = lo = hi = 0
        costs = {}
        flag = {"Shop": 1, "RestSite": 2}.get(kind, 0)
        for child in children:
            count, low, high, options = visit(child)
            if not count:
                continue
            lo = min(lo, low) if paths else low
            hi = max(hi, high)
            paths += count
            for mask, cost in options.items():
                cost += int(kind == "Monster")
                costs[mask | flag] = min(costs.get(mask | flag, cost), cost)
        if kind == "Elite" and paths:
            return paths, lo + 1, hi + 1, {0: 0}
        return paths, lo, hi, costs

    for key in roots:
        node = nodes[key]
        paths, low, high, costs = visit(key)
        row = _fields(node, ("row", "col", "type"))
        if paths:
            row.update(paths_to_boss=paths, min_elites_on_path=low, max_elites_on_path=high)
        if costs:
            row["min_monsters_before_elite"] = min(costs.values())
            for mask, cost in costs.items():
                label = ("neither", "shop", "rest", "shop_rest")[mask]
                row["before_elite." + label] = cost
        yield "map", key, row
    # Release the recursive path memo before emitting individual map nodes.
    visit.cache_clear()
    visit = None
    for key, children in sorted(edges.items()):
        row = _fields(nodes[key], ("row", "col", "type"))
        for i, (r, c) in enumerate(children):
            row[f"child.{i}.row"], row[f"child.{i}.col"] = r, c
        yield "map_node", key, row


def _context(state, board):
    ctx = state.get("context") or board.get("context") or {}
    row = {}
    _put_fields(row, ctx, _CTX_KEYS)
    _put_fields(row, board, _BOARD_CTX_KEYS)
    _put_fields(row, state, _STATE_CTX_KEYS)
    boss = ctx.get("boss")
    if boss:
        _put_prefixed(row, boss, (("id", "boss.id"),))
    map_boss = state.get("map_boss")
    if map_boss:
        _put_prefixed(row, map_boss, (("id", "map_boss.id"),))
    sel = state.get("card_selection")
    if sel:
        _put_prefixed(row, sel, _SEL_PAIRS)
    src = state.get("selection_source")
    if src:
        _put_prefixed(row, src, _SRC_PAIRS)
    return row


def _index(item, offset):
    index = item.get("index", offset)
    if type(index) is not int or index < 0:
        raise ValueError(f"Invalid public address {index!r}")
    return index


def _menu(state, add):
    phase = state["decision"]
    if phase in ("card_reward", "card_select", "shop"):
        role = {"card_reward": "reward", "card_select": "selectable", "shop": "shop_card"}[phase]
        progress = state.get("subset_progress")
        for i, card in enumerate(state.get("cards") or ()):
            key = _index(card, i)
            row = _card(card)
            if progress:
                selected = progress["selected"]
                row["selection_step"] = i - progress["cursor"]
                if key in selected:
                    row["chosen_order"] = selected.index(key) + 1
            add(role, row, key)
    if phase == "card_reward":
        for i, option in enumerate(state.get("reward_alternatives") or ()):
            if option not in ("REROLL", "SACRIFICE"):
                raise ValueError("Unsupported reward alternative")
            add("alternative", {"option_id": option}, i)
    elif phase == "shop":
        for role in ("relic", "potion"):
            for i, item in enumerate(state.get(role + "s") or ()):
                add("shop_" + role, _equipment(item), _index(item, i))
    elif phase in ("event_choice", "rest_site"):
        for i, item in enumerate(state["options"]):
            # Use stable option identifiers. Localized fallback titles can
            # include display indices or substitutions from the current run.
            row = _fields(item, ("id", "option_id", "text_key", "is_enabled", "is_locked"))
            if not any(row.get(k) for k in ("id", "option_id", "text_key")):
                raise ValueError("Missing public option identity")
            # The event ID is already on context. Factor its initial option
            # key to avoid a separate embedding for every Ancient x relic.
            # Some event choices expose a bare model title. The frozen
            # initial_option vocabulary still validates the complete model ID.
            title = row.get("text_key", "")
            if phase == "event_choice" and title.endswith(".title") and title.count(".") == 1:
                row["initial_option"] = row.pop("text_key").removesuffix(".title")
            elif (event := state.get("event_id")) and "text_key" in row:
                prefix = event.removeprefix("EVENT.") + ".pages.INITIAL.options."
                if row["text_key"].startswith(prefix):
                    row["initial_option"] = row.pop("text_key")[len(prefix):]
            row.update(_variables(item))
            add("option", row, _index(item, i))
    elif phase == "bundle_select":
        for i, bundle in enumerate(state["bundles"]):
            add("bundle", _pool(bundle["cards"]), i)


def _combat(state, board, add, pile_record=None, row_cache=None):
    for power in _powers(board.get("player_powers")):
        add("player_power", power)
    for i, card in enumerate(board.get("hand") or ()):
        add("hand", _card(card), _index(card, i))
    for i, enemy in enumerate(board.get("enemies") or ()):
        row = _enemy(enemy)
        if row["targetable"]:
            add("enemy", row, _index(enemy, i))
        else:
            add("enemy", row)
    for name in _PILES:
        for row in _pile(board.get(name) or (), pile_record):
            add(name, row)
    for i, card in enumerate(state.get("known_draw", board.get("known_draw")) or ()):
        row = _card(card)
        row["draw_rank"] = i + 1
        add("known_draw", row)
    for i, orb in enumerate(board.get("orbs") or ()):
        row = _fields(orb, ("type", "passive", "evoke"))
        row["evoke_rank"] = i + 1
        add("orb", row)
    if osty := board.get("osty"):
        row = _health(osty)
        _put_fields(row, osty, ("alive",))
        add("osty", row)
    # Combat selectors receive the history on the outer decision.
    history = state.get("public_combat_history", board.get("public_combat_history")) or ()
    n_hist = len(history)
    if row_cache is not None:
        hist_enemies = row_cache.history_enemies
        for i, turn in enumerate(history):
            age = n_hist - i
            rnd = turn["round"]
            for erow in hist_enemies(turn, _enemy):
                row = erow.copy()
                row["age"] = age
                row["round"] = rnd
                add("past_enemy", row)
    else:
        for i, turn in enumerate(history):
            age = n_hist - i
            rnd = turn["round"]
            for enemy in turn["enemies"]:
                row = _enemy(enemy)
                row["age"] = age
                row["round"] = rnd
                add("past_enemy", row)


def encode_public(state, *, pile_record=None, row_cache=None):
    """Project one public decision. Return fresh flat records, refs and macro.

    Command keys are (role, host_index), except for ("map", row, col).
    Deck and bundle commands use list positions. A potion uses the host's
    compact command index, even with holes in the physical belt. Negative
    revival sentinels never become legal target addresses.
    """
    phase = state.get("decision")
    if phase not in _PHASES:
        raise ValueError(f"Unsupported decision {phase!r}")
    board = state.get("combat_state") or state
    macro = not (phase == "combat_play" or state.get("combat_state") or state.get("in_combat"))
    player = board["player"]
    records, refs = [], {}

    def add(role, row, *address):
        if not row:
            raise ValueError(f"Empty public {role} record")
        if address:
            key = (role, *address)
            if key in refs:
                raise ValueError(f"Duplicate public binding {key}")
            refs[key] = len(records)
        if "role" in row:
            raise TypeError("Duplicate role key in public record")
        row["role"] = role
        records.append(row)

    def add_copy(role, row, *address):
        if not row:
            raise ValueError(f"Empty public {role} record")
        if address:
            key = (role, *address)
            if key in refs:
                raise ValueError(f"Duplicate public binding {key}")
            refs[key] = len(records)
        records.append(dict(role=role, **row))

    add("context", _context(state, board))
    deck = player.get("deck") or ()
    if len(deck) != player.get("deck_size", len(deck)):
        raise ValueError("Incomplete public deck")
    slots = player.get("potion_slots")
    potions = player.get("potions") or ()
    info = _health(player)
    info["deck_size"] = len(deck)
    _put_fields(info, player, ("name", "gold"))
    if slots is not None:
        occupied = [s for s in slots if s != -1]
        if any(type(s) is not int for s in slots) or (
                sorted(occupied) != sorted(_index(p, i) for i, p in enumerate(potions))):
            raise ValueError("Inconsistent potion slots")
        info["potion_capacity"] = len(slots)
    add("player", info)
    for i, potion in enumerate(potions):
        key = _index(potion, i)
        if slots is not None:
            refs["potion_slot", slots.index(key)] = len(records)
        add("potion", _equipment(potion), key)
    if row_cache is not None:
        relic_lookup = row_cache.relic_record
        for i, relic in enumerate(player.get("relics") or ()):
            add_copy("relic", relic_lookup(relic, _equipment), i)
    else:
        for i, relic in enumerate(player.get("relics") or ()):
            add("relic", _equipment(relic), i)
    if macro:
        if row_cache is not None:
            card_lookup = row_cache.card_record
            for i, card in enumerate(deck):
                add_copy("deck", card_lookup(card, _card), i)
        else:
            for i, card in enumerate(deck):
                add("deck", _card(card), i)
    else:
        if row_cache is not None:
            pooled, mod_rows = row_cache.deck_pool(deck, _pool)
            add_copy("deck_pool", pooled)
            for mod_row in mod_rows:
                add_copy("deck_modifier", mod_row)
        else:
            modifiers = {}
            add("deck_pool", _pool(deck, modifiers))
            for (field, name, amount), counts in sorted(modifiers.items()):
                add("deck_modifier", {field: name, "amount": amount, **dict(sorted(counts.items()))})
        _combat(state, board, add, pile_record, row_cache)
    _menu(state, add)
    if macro and (phase == "map_select" or state.get("map_rows")):
        for role, key, row in _routes(state):
            add(role, row, *key)
    history = state.get("observed_history", board.get("observed_history")) or ()
    n_h = len(history)
    for i, (kind, item) in enumerate(history):
        row = {"kind": kind, "age": n_h - i}
        _put_fields(row, item, _HIST_KEYS)
        add("history", row)
    return dict(records=records, refs=refs, macro=macro)
