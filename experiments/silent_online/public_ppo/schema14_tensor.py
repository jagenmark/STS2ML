"""Schema 14 frozen public vocabulary and CPU reference batch (S14-02).

examples = [(public, actions), ...] from encode_public and encode_actions.
vocab = build_vocab(examples) returns a JSON-safe dict[str, int] including pad 0.
batch = collate_public(examples, vocab) returns only contiguous CPU tensors.

    public_ids      long [B,T,F]    public_weights   float32 [B,T,F]
    action_ids      long [N,A]      action_weights   float32 [N,A]
    valid           bool [B,T]      macro            bool    [B]
    mode            long [B]        0 practice, 1 full game (including combat)
    history_age     long [B,T]      zero for current rows and padding
    owner           long [N]        refs             long    [N,2]

B observations, T maximum public records, F/A maximum feature terms per
public/action record. Zero pad both IDs and weights. True means valid.
N packed legal actions in input order grouped by owner, no dummy rows.
refs index local current records (no CLS offset), -1 for a missing reference.
Historical command and past-enemy rows form two suffixes in that order. Their
signed ages (positive commands, negative enemies) also appear unsigned in the
original feature terms. The model projects and pools each suffix before CLS.
Bindings stay with the caller. No features from bindings or physical keys.
String features use one ID per (field, value). Numbers use a presence ID
and a signed log1p coefficient on a field-specific ID. Freeze the sorted
mapping with the checkpoint. Unseen terms fail instead of growing the table.
Use PublicTrunk(len(vocab), width=256, layers=4, heads=4, ffn=512).
"""

import json
import math
from collections.abc import Mapping
from functools import lru_cache
from numbers import Integral, Real

import numpy as np


_PAD = "<pad>"
_DAGGER_TITLES = {"Dingy Dagger": 0, "Fine Dagger": 1, "Pristine Dagger": 2}


@lru_cache(maxsize=32768)
def _term_key(*parts):
    return json.dumps(parts)


def _terms(record):
    """Sort by field for reproducible sums. Numeric zero still signals presence."""
    if not isinstance(record, Mapping) or not record:
        raise ValueError("Expected a nonempty public feature dictionary")
    if any(not isinstance(key, str) or not key for key in record):
        raise ValueError("Expected nonempty string feature names")
    for key in sorted(record):
        value = record[key]
        if isinstance(value, str):
            yield _term_key("str", key, value), 1.0
        elif isinstance(value, Real) and math.isfinite(value):
            number = float(value)
            yield _term_key("present", key), 1.0
            yield _term_key("number", key), math.copysign(math.log1p(abs(number)), number)
        else:
            raise ValueError(f"Expected a string or finite number for {key!r}")


def build_vocab(examples):
    """Assign stable IDs to field-qualified terms. Numeric magnitudes need no IDs."""
    names = {name for pair in examples for side in pair for row in side["records"]
             for name, _ in _terms(row)}
    if not names:
        raise ValueError("Cannot build a vocabulary without records")
    return {_PAD: 0, **{name: i for i, name in enumerate(sorted(names), 1)}}


_EVENT_TABLES = {
    "potions": "potion",
    "relics": ("relic randomrelic drinkrelicname relicname wingstitle toprelicnew "
               "toprelicowned middlerelicnew middlerelicowned bottomrelicnew bottomrelicowned"),
    "cards": "card card1 card2 curse cursetitle weapontitle shieldtitle resistcurse birdcard toriccard",
    "enchantments": "enchantment enchantment1 enchantment2 enchantment3 snakeenchantment",
}
_TITLE_TABLE = {"vars." + field: table for table, names in _EVENT_TABLES.items()
                for field in names.split()}
_EMPTY_EVENT_FIELDS = frozenset("vars." + field for field in (
    "bathtoweldescription bathrobesdescription drinkrelicname potion randomcard randomrelic "
    "currentdishtitle lastdishtitle toprelicowned toprelicnew middlerelicowned middlerelicnew "
    "bottomrelicowned bottomrelicnew").split())


def _event_alias(term):
    """Resolve reviewed StringVar forms only on an exact vocabulary miss."""
    parts = json.loads(term)
    if parts[0] != "str":
        return term
    _, field, text = parts
    if (not text and field in _EMPTY_EVENT_FIELDS) or (field, text) in (
            ("vars.potion", "Potion"), ("vars.relic", "Relic")):
        # Unset event slot or Ranwid's generic placeholder. No item identity.
        return _term_key("present", field)
    if field in _TITLE_TABLE:
        from schema14_vocab import displayed_titles
        if not text.endswith(".title"):
            text = displayed_titles(_TITLE_TABLE[field]).get(text, text)
        if field == "vars.wingstitle" and text == "MIGHTY_WINGS.title":
            field = "vars.relic"
        return _term_key("str", field, text)
    for model in ("BATH_ROBES", "BATH_TOWEL"):
        if field == "vars." + model.lower().replace("_", "") + "description" and text == model + ".eventDescription":
            return _term_key("str", field, model + ".description")
    return term


def _encode(rows, vocab):
    for record in rows:
        # Event text may render the upgrade on the card's localized name.
        # Compose existing IDs, preserving the checkpoint's embedding layout.
        card = record.get("vars.randomcard")
        if isinstance(card, str) and card.split("+", 1)[0] in _DAGGER_TITLES:
            # The only card with .title.<variant> in the pinned English catalog.
            # Encode its model title and displayed tier, without changing the table.
            base, plus, suffix = card.partition("+")
            if "vars.card" in record or "upgrades" in record or (
                    suffix and not (suffix.isascii() and suffix.isdecimal())):
                raise ValueError("Invalid rendered dagger")
            record = dict(record)
            del record["vars.randomcard"]
            record["vars.card"] = "DINGY_DAGGER.title"
            record["upgrades"] = _DAGGER_TITLES[base] + (int(suffix or "1") if plus else 0)
            card = None
        if isinstance(card, str) and "+" in card:
            base, _, suffix = card.rpartition("+")
            if (not suffix or (suffix.isascii() and suffix.isdecimal())) and (
                    _term_key("str", "vars.randomcard", card) not in vocab
                    and _term_key("str", "vars.randomcard", base) in vocab):
                record = {**record, "vars.randomcard": base}
                level = int(suffix or "1")
                if not 1 <= level <= 3000 or "upgrades" in record:
                    raise ValueError("Invalid rendered card upgrade")
                record["upgrades"] = level
        terms = []
        for term, weight in _terms(record):
            if term not in vocab:
                alias = _event_alias(term)
                if alias not in vocab:
                    raise ValueError(f"Unknown frozen public feature {term}")
                term = alias
            terms.append((vocab[term], weight))
        yield terms


def _pad(rows):
    import torch
    size = max(map(len, rows))
    padded = [row + [(0, 0.0)] * (size - len(row)) for row in rows]
    ids = torch.tensor([[i for i, _ in row] for row in padded], dtype=torch.long)
    weights = torch.tensor([[w for _, w in row] for row in padded], dtype=torch.float32)
    return ids, weights


def _index(index, count, *, absent=False):
    if (isinstance(index, bool) or not isinstance(index, Integral)
            or not (-1 if absent else 0) <= index < count):
        raise ValueError(f"Invalid reference {index!r} for {count} public rows")
    return int(index)


def history_layout(public, menu):
    """Move non-addressable rows to a suffix. Sign distinguishes command and enemy ages."""
    records = public["records"]
    base, actions, enemies = [], [], []
    positions = {}
    for i, row in enumerate(records):
        role = row.get("role")
        if role in ("history", "past_enemy"):
            if type(row.get("age")) is not int or not 1 <= row["age"] <= 65535:
                raise ValueError("Invalid history age")
            (actions if role == "history" else enemies).append(row)
        else:
            positions[i] = len(base)
            base.append(row)
    if not base:
        raise ValueError("Missing current public records")

    def remap(index, absent=False):
        i = _index(index, len(records), absent=absent)
        if i == -1:
            return -1
        if i not in positions:
            raise ValueError("History cannot be an action reference")
        return positions[i]

    for index in public["refs"].values():
        remap(index)
    refs = [tuple(remap(i, True) for i in pair) for pair in menu["refs"]]
    ages = [0] * len(base) + [r["age"] for r in actions] + [-r["age"] for r in enemies]
    return base + actions + enemies, ages, refs


def history_plan(valid, ages):
    """CPU indices for a single learned projection, then two disjoint weighted pools."""
    import torch
    if not ages.any():
        return {}
    live = valid & (ages == 0)
    base = live.sum(1)
    sizes = np.stack(((ages > 0).sum(1), (ages < 0).sum(1)), axis=1)
    active = sizes > 0
    lengths = base + active.sum(1)
    width = int(lengths.max())
    mask = np.arange(width) < lengths[:, None]
    counts = sizes[active]
    offsets = counts.cumsum() - counts
    col = np.arange(counts.max())[None, :]
    indices = np.where(col < counts[:, None], offsets[:, None] + col, counts.sum())
    hist = np.flatnonzero(ages)
    scale = 1.0 / np.sqrt(np.repeat(counts, counts) * np.abs(ages.ravel()[hist]))
    slots = np.arange(width)[None, :] < base[:, None]
    plan = dict(history_src=hist, history_scale=scale.astype(np.float32), history_pool=indices,
                live_src=np.flatnonzero(live), live_dst=np.flatnonzero(slots),
                history_dst=np.flatnonzero(mask & ~slots), short_valid=mask,
                short_slots=np.flatnonzero(np.pad(mask, ((0,0),(1,0)), constant_values=True)))
    return {k: torch.from_numpy(v) for k, v in plan.items()}


def collate_public(examples, vocab):
    """Pack legal actions, preserving their alignment with external commands."""
    validate_vocab(vocab)
    return _collate_validated(examples, vocab)


def validate_vocab(vocab):
    if (vocab.get(_PAD) != 0 or any(type(i) is not int for i in vocab.values())
            or set(vocab.values()) != set(range(len(vocab)))):
        raise ValueError("Expected a dense vocabulary with padding ID zero")


def _collate_validated(examples, vocab, *, validate_only=False):
    """Internal path for a previously checked immutable actor vocabulary."""
    from schema14_rows import decision_mode
    modes = []
    boards, actions, macro, owner, refs, ages = [], [], [], [], [], []
    for b, (public, menu) in enumerate(examples):
        if not isinstance(public["macro"], bool):
            raise ValueError("Expected a boolean macro flag")
        count = len(public["records"])
        size = len(menu["records"])
        if not count or not size:
            raise ValueError("Expected public records and at least one legal action")
        if len(menu["refs"]) != size or len(menu["bindings"]) != size:
            raise ValueError("Expected aligned action records, references and bindings")
        ordered, age, mapped = history_layout(public, menu)
        if any(len(pair) != 2 for pair in mapped):
            raise ValueError("Expected two references per action")
        refs.extend(mapped)
        ages.append(age)
        boards.append(list(_encode(ordered, vocab)))
        actions.extend(_encode(menu["records"], vocab))
        macro.append(public["macro"])
        modes.append(decision_mode(public))
        owner.extend([b] * size)

    if not boards:
        raise ValueError("Cannot collate an empty batch")
    if validate_only:
        return
    import torch
    lengths = torch.tensor(list(map(len, boards)))
    t = max(map(len, boards))
    rows = [row for board in boards for row in board + [[]] * (t - len(board))]
    public_ids, public_weights = _pad(rows)
    action_ids, action_weights = _pad(actions)
    return dict(public_ids=public_ids.view(len(boards), t, -1),
                public_weights=public_weights.view(len(boards), t, -1),
                action_ids=action_ids, action_weights=action_weights,
                valid=torch.arange(t) < lengths[:, None],
                history_age=torch.tensor([row + [0]*(t-len(row)) for row in ages]),
                macro=torch.tensor(macro, dtype=torch.bool), mode=torch.tensor(modes, dtype=torch.long),
                owner=torch.tensor(owner, dtype=torch.long),
                refs=torch.tensor(refs, dtype=torch.long))
