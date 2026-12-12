# cython: language_level=3, infer_types=False, nonecheck=True, annotation_typing=False
"""Schema 12/13 FP32 observations with the same sketch and correction order as Python."""
from libc.math cimport isfinite
from libc.string cimport memset, memcpy
from cpython.bytes cimport PyBytes_AS_STRING
from cpython.bytearray cimport PyByteArray_AS_STRING
from cpython.pyport cimport PY_SSIZE_T_MAX
from cpython.long cimport PyLong_AsLongAndOverflow
from cpython.bytes cimport PyBytes_FromStringAndSize
import math
import schema10_features as base
import schema11_features as previous
import schema12_features as wire

cdef int fields = wire.WIRE_FIELDS, offset = previous.SKETCH_OFFSET, bins = base.SKETCH
cdef dict axes = dict(previous.FIELD_INDEX), extra = {k: i+previous.FIELDS for k,i in wire._EXTRA_INDEX.items()}
cdef dict roles = dict(wire.ROLE_IDS)
# Only "skills" also participates in the inherited sketch.
cdef dict typed = {**axes, **extra}
cdef object omit = previous.SKETCH_OMIT, code = base.code, transform = base.transform, models = previous.MODEL_IDS
cdef object model_id = base.model_id
DEF CAPACITY = 512
if (bins <= 0 or offset < 1 or min(min(axes.values()), min(extra.values())) < 1
        or fields > CAPACITY or max(max(axes.values()), max(extra.values()), offset+bins-1) >= fields):
    raise ValueError("Unexpected Schema 12 wire layout")

# Use the Python transform also for lookup initialization. This preserves
# its libm rounding and the special transform of zero, including False.
cdef double transforms[320]
cdef int idx
for idx in range(320):
    transforms[idx] = transform(idx - 64)

cdef inline double normalized(object value) except? -1:
    cdef int overflow = 0
    cdef long x
    if type(value) is int or type(value) is bool:
        x = PyLong_AsLongAndOverflow(value, &overflow)
        if overflow == 0 and -64 <= x < 256:
            return transforms[x + 64]
    return transform(value)

cdef void sketch(double* values, str path, object value, list terms) except *:
    cdef unsigned long sig
    cdef int index
    cdef double x, term
    cdef dict data
    if isinstance(value, dict):
        data = value
        for key, child in data.items():
            if key not in omit:
                sketch(values, path + "/" + key, child, terms)
    elif isinstance(value, (tuple,list)):
        for child in value:
            sketch(values, path + "/*", child, terms)
    elif value is not None:
        if isinstance(value, (int,float)):
            sig = code(path + "=#")
            x = normalized(value)
        else:
            sig = code(path + "=" + str(value))
            x = 1.0
        index = offset + sig % bins
        term = x if sig & 256 else -x
        values[index] += term
        if terms is not None:
            terms.append((index, term))


# Target rules are repeated across actions and consecutive turns. Cache only
# immutable scalar operations. Retain every addition in the original order:
# pre-summing bins would change rounding in the presence of sketch collisions.
from threading import local as _local
cdef object _rules = _local()


cdef inline void field_sketch(double* values, str path, object value) except *:
    cdef dict cache
    cdef tuple ops, pair
    cdef list terms
    cdef int index
    cdef double term
    if path != "target_rule" or type(value) is not dict:
        sketch(values, path, value, None)
        return
    try:
        # Keep the entire ordered and typed public field, not the monster ID.
        key = wire._cache_key(value)
    except (TypeError, ValueError, OverflowError, RecursionError):
        sketch(values, path, value, None)
        return
    if type(key) is not bytes or len(key) > 16384:
        sketch(values, path, value, None)
        return
    try:
        cache = _rules.items
    except AttributeError:
        _rules.items = cache = {}
    ops = cache.get(key)
    if ops is None:
        terms = []
        sketch(values, path, value, terms)
        if len(cache) >= 128:
            cache.clear()
        cache[key] = tuple(terms)
    else:
        for pair in ops:
            index, term = pair
            values[index] += term

cdef int inherited = previous.FIELDS, correction = wire.FIELDS
cdef int first = wire.FIELD_INDEX['second_boss_id']
cdef int ncorrection = len(wire.CORRECTION_INDICES)
cdef int indices[CAPACITY]
cdef dict bosses = {name: wire.FIELD_INDEX["second_boss_" + name] for name in wire.SECOND_BOSSES}
if (max(bosses.values()) >= correction or min(bosses.values()) < inherited
        or max(axes.values()) >= inherited or offset + bins > inherited
        or max(extra.values()) >= correction or ncorrection + correction != fields
        or max(wire.CORRECTION_INDICES) >= inherited or min(wire.CORRECTION_INDICES) < 0):
    raise ValueError("Unexpected Schema 12 correction layout")
for i in range(ncorrection):
    indices[i] = wire.CORRECTION_INDICES[i]

cdef inline void add_legacy(double* values, str key, object value) except *:
    cdef int i = axes.get(key, -1)
    if i >= 0 and isinstance(value, (int,float)):
        values[i] = normalized(value)
    elif key not in omit and key != "count" and (key != "id" or value not in models):
        field_sketch(values, key, value)

cdef void corrections(float* packed, dict payload, dict overrides) except *:
    cdef double values[CAPACITY]
    cdef float old, new
    cdef dict revised = payload.copy()
    cdef str key
    cdef int i
    # Start with exactly the inherited fields, then apply replacements
    # without moving keys. Sketch collisions accumulate in insertion order.
    for key in payload:
        if ((key in extra and key != "skills") or key == "schema12_final_boss_cleared"
                or key.startswith("_schema12_")):
            del revised[key]
    for key, value in overrides.items():
        if value is None:
            revised.pop(key, None)
        else:
            revised[key] = value
    memset(values, 0, inherited * sizeof(double))
    values[0] = math.log1p(revised.get("count", 0))
    for key, value in revised.items():
        add_legacy(values, key, value)
    model_id(revised)  # Reject unknown revised IDs as previous.record does.
    # struct.pack rounds each operand before Python subtracts them.
    for i in range(ncorrection):
        old = packed[indices[i]]
        new = <float>values[indices[i]]
        packed[correction + i] = <float>(<double>new - <double>old)

def pack(str role not None, dict payload not None, event_odds=None):
    cdef double values[CAPACITY]
    cdef float packed[CAPACITY+1]
    cdef int i
    cdef str key
    cdef object overrides = payload.get("_schema12_overrides")
    if role == "event_odds" and event_odds is not None:
        probability = event_odds.get(payload["id"].removeprefix("EVENT."), 0.0)
        if probability != payload["probability"]:
            overrides = {"probability": probability}
    if role.endswith("/choose_card_reward_alternative"):
        role = role.replace("choose_card_reward_alternative", "choose_option")
    if role == "enemy" and "target_index" in payload:
        payload = payload.copy()
        payload.setdefault("schema12_target_index", payload.pop("target_index"))
    memset(values, 0, correction * sizeof(double))
    values[0] = math.log1p(payload.get("count", 0))
    for key, value in payload.items():
        i = typed.get(key, -1)
        if i >= inherited:
            if isinstance(value, (int, float)):
                values[i] = normalized(value)
            if key == "skills":
                add_legacy(values, key, value)
        elif i >= 0 and isinstance(value, (int, float)):
            values[i] = normalized(value)
        elif (key != "schema12_final_boss_cleared" and not key.startswith("_schema12_")
              and key not in omit and key != "count" and (key != "id" or value not in models)):
            field_sketch(values, key, value)
    if boss := payload.get("second_boss_id"):
        values[first] = 1.0
        if boss in wire.SECOND_BOSSES:
            values[bosses[boss]] = 1.0
    (<unsigned short*>packed)[0] = roles[role]
    (<unsigned short*>packed)[1] = model_id(payload)
    for i in range(correction):
        packed[i + 1] = <float>values[i]
    if overrides:
        corrections(packed + 1, payload, overrides)
    else:
        memset(packed + correction + 1, 0, ncorrection * sizeof(float))
    return PyBytes_FromStringAndSize(<char*>packed, (fields + 1) * 4)

cpdef freeze(object value):
    """Match schema10_features.freeze for public model payloads."""
    cdef dict data
    if isinstance(value, dict):
        data = value
        return frozenset([(key, freeze(child)) for key, child in data.items()])
    if isinstance(value, (tuple,list)):
        return tuple([freeze(child) for child in value])
    if isinstance(value, float) and not isfinite(value):
        raise ValueError("Nonfinite schema 10 feature")
    return value


cpdef unfreeze(object value):
    """Match base.unfreeze, including lexical dictionary order for sketch collisions."""
    if isinstance(value, frozenset):
        return {key: unfreeze(child) for key, child in sorted(value)}
    if isinstance(value, tuple):
        return [unfreeze(child) for child in value]
    return value


cdef object skip_model = base.OMIT | {"stats", "vars"}


def model_payload(fallback, item):
    """Keep the original sketch order. Upgrade previews use the full Python path."""
    cdef dict data, payload, children
    cdef str ident
    if type(item) is not dict or "after_upgrade" in item:
        return fallback(item)
    data = item
    payload = {k: v for k, v in data.items() if k not in skip_model}
    for kind in ("stats", "vars"):
        if values := data.get(kind):
            if type(values) is not dict:
                return fallback(item)
            children = values
            for key, value in children.items():
                payload.setdefault(key.lower(), value)
    if data.get("max_hp") and "hp" in data:
        payload["hp_fraction"] = data["hp"] / data["max_hp"]
    ident = str(data.get("id", ""))
    card = ident.startswith("CARD.")
    if card:
        keywords = data.get("keywords") or ()
        payload["upgrades"] = int(data.get("upgrades", data.get("upgraded", 0)))
        payload["sly"] = bool(data.get("sly_this_turn", False) or "Sly" in keywords)
        payload["retain"] = bool("Retain" in keywords or data.get("retain_this_turn"))
        payload["exhaust"] = bool("Exhaust" in keywords or data.get("exhaust_on_next_play"))
        payload["ethereal"] = "Ethereal" in keywords
    if "is_reviving" in data:
        payload["is_reviving"] = data["is_reviving"]
        payload["targetable"] = data["targetable"]
    if card:
        payload["is_curse"] = data.get("type") == "Curse"
        payload["unplayable"] = "Unplayable" in keywords
        if ident in ("CARD.MALAISE", "CARD.CASCADE"):
            payload["current_x_bonus"] = int(payload["upgrades"] > 0)
    return payload


def board_frame(bint combat, list groups not None, commands, cached_record,
                Py_ssize_t size, Py_ssize_t age, tuple ages not None):
    """Build the same history and token groups into one private byte buffer.

    Snapshot all input chunks and verify lengths before allocating. The last
    command comes after the board as its own group, at age one.
    """
    cdef Py_ssize_t n = len(commands), g = len(groups), h = n - 1 if n else 0
    cdef Py_ssize_t count, i, offset, total, header_size
    cdef bytes stamp, raw, row
    cdef char *dst
    cdef list rows = []
    cdef bytearray header
    if n > 65536 or n >= len(ages) or g + bool(n) > 65535 or size < 4 or age < 0 or age > size - 4:
        raise ValueError("Invalid history or board dimensions")
    header_size = 5 + 2 * (g + bool(n))
    header = bytearray(header_size)
    header[0] = combat
    header[1] = <unsigned char>(g + bool(n))
    header[2] = <unsigned char>((g + bool(n)) >> 8)
    header[3] = <unsigned char>h
    header[4] = <unsigned char>(h >> 8)
    for kind, _, key in commands:
        rows.append(cached_record("history/" + kind, key))
    if len(rows) != n:
        raise ValueError("History changed during encoding")
    latest = rows.pop() if n else None
    for i, group in enumerate(groups):
        if i >= g:
            raise ValueError("Board changed during encoding")
        if type(group) is bytes:
            if len(group) % size:
                raise ValueError("Incomplete token")
            count = len(group) // size
            rows.append(group)
        else:
            count = len(group)
            rows.extend(group)
        if count <= 0 or count > 65535:
            raise ValueError("Invalid group size")
        header[5 + i*2] = <unsigned char>count
        header[6 + i*2] = <unsigned char>(count >> 8)
    if n:
        rows.append(latest)
        header[5 + g*2] = 1

    total = header_size
    for i, row in enumerate(rows):
        if row is None:
            raise TypeError("Expected bytes")
        if i < h or (n and i == len(rows) - 1):
            stamp = ages[n - i if i < h else 1]
            if stamp is None or len(row) != size or len(stamp) != 4:
                raise ValueError("Incompatible history fields")
        if len(row) > PY_SSIZE_T_MAX - total:
            raise OverflowError("Board too large")
        total += len(row)
    raw = PyBytes_FromStringAndSize(NULL, total)
    dst = PyBytes_AS_STRING(raw)
    memcpy(dst, PyByteArray_AS_STRING(header), header_size)
    offset = header_size
    for i, row in enumerate(rows):
        memcpy(dst + offset, PyBytes_AS_STRING(row), len(row))
        if i < h or (n and i == len(rows) - 1):
            stamp = ages[n - i if i < h else 1]
            memcpy(dst + offset + age, PyBytes_AS_STRING(stamp), 4)
        offset += len(row)
    return raw

cdef class Models:
    """Private model documents. Keep only the immutable records between decisions."""
    cdef dict groups, payloads, seen, hand, piles
    cdef object make_key, cache_record, make_model, make_payload

    def __init__(self):
        if not hasattr(wire._card_groups, "recent"):
            wire._card_groups.recent = {}
        if not hasattr(wire._repeated, "records"):
            wire._repeated.records = {}
        self.groups = wire._card_groups.recent
        self.hand = self.groups.setdefault("hand", {})
        self.piles = self.groups.setdefault("pile-items", {})
        self.seen = wire._repeated.records
        self.payloads = {}
        self.make_key = wire._cache_key
        self.make_payload = wire.model_payload
        self.cache_record = wire.cached_record
        self.make_model = wire.model_record

    def payload(self, item):
        key = id(item)
        hit = self.payloads.get(key)
        if hit is None:
            hit = item, self.make_payload(item)
            self.payloads[key] = hit
        return hit[1]

    cdef inline object regular(self, role, item):
        key = self.make_model, role, self.make_key(item)
        packed = self.seen.get(key)
        if packed is None:
            packed = self.make_model(role, item)
            if len(self.seen) >= 1024:
                self.seen.clear()
            self.seen[key] = packed
        return packed

    def record(self, role, item):
        if role != "hand":
            return self.regular(role, item)
        # Per-target damage is bound outside model_payload.
        keyed = item
        if "damage_by_target" in item:
            keyed = item.copy()
            del keyed["damage_by_target"]
        key = self.make_key(keyed)
        hit = self.hand.get(key)
        if hit is not None:
            return hit
        payload = self.make_payload(item)
        self.payloads[id(item)] = item, payload
        packed = self.cache_record(role, freeze(payload))
        if len(self.hand) >= 512:
            self.hand.clear()
        self.hand[key] = packed
        return packed

    def equipment(self, player):
        cdef dict cache = self.groups.setdefault("equipment", {})
        key = self.make_key((player.get("relics"), player.get("potions"), player.get("potion_slots")))
        hit = cache.get(key)
        if hit is not None:
            return hit
        packed = b"".join(base.equipment_group(player, wire.record, self.record))
        if len(cache) >= 8:
            del cache[next(iter(cache))]
        cache[key] = packed
        return packed

    def group(self, name, cards):
        cdef dict cache
        cdef list rows = []
        if name != "deck" and not cards:
            return b""
        if name == "discard_pile":
            # A discard usually changes by one card. Key each immutable record
            # once, and rebuild in observed order with all duplicate copies.
            for card in cards:
                key = self.make_key(card)
                packed = self.piles.get(key)
                if packed is None:
                    packed = self.make_model("pile_card", card)
                    if len(self.piles) >= 512:
                        self.piles.clear()
                    self.piles[key] = packed
                rows.append(packed)
            return b"".join(rows)
        key = self.make_key(cards)
        cache = self.groups.get(name)
        if cache is None:
            self.groups[name] = cache = {}
        hit = cache.get(key)
        if hit is not None:
            return hit
        role = "deck_card" if name == "deck" else "pile_card"
        for card in cards:
            rows.append(self.regular(role, card))
        packed = b"".join(rows)
        if name == "deck":
            packed = wire.record("deck", base.deck_summary(cards)) + packed
        if cards:
            if len(cache) >= 4:
                del cache[next(iter(cache))]
            cache[key] = packed
        return packed


def bind(state, actions, reference):
    """Match duplicate detection for the usual string/int command domain.

    Any non-exact fields use the existing canonical-wire check for *all*
    candidates together, so mixed types and unknown future commands do not
    weaken the duplicate test. Bounds have the same order/error precedence.
    """
    cdef list bounds = [candidate_fields(state, action) for action in actions]
    cdef set keys = set()
    cdef dict data
    for action in actions:
        kind, args = action.kind, action.args
        if type(kind) is not str or type(args) is not dict or not kind.isascii():
            break
        data = args
        if not data:
            keys.add((kind,))
        elif len(data) == 1:
            k, = data
            v = data[k]
            if type(k) is not str or type(v) is not int or not k.isascii() or not -2147483648 <= v <= 2147483647:
                break
            keys.add((kind, k, v))
        elif len(data) == 2:
            k, q = data
            v, z = data[k], data[q]
            if (type(k) is not str or type(q) is not str or type(v) is not int or type(z) is not int
                    or not k.isascii() or not q.isascii() or not -2147483648 <= v <= 2147483647
                    or not -2147483648 <= z <= 2147483647):
                break
            keys.add((kind, k, v, q, z) if k < q else (kind, q, z, k, v))
        else:
            break
    else:
        return bounds, keys
    return bounds, {reference([action.kind, action.args]) for action in actions}
