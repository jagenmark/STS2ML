"""Accelerate only the inherited public calculator's Python BFS fallback.

The S15 native gate goes first. A declined specialization runs the original
Python search from the original immutable inputs. Commands, policy features
and game state never cross this arithmetic boundary.
"""

from operator import attrgetter

if "." in __package__:
    from ..schema15 import calc_combat as ref, fast_search
else:
    from schema15 import calc_combat as ref, fast_search


def _reader(cls, names):
    # A new dataclass field may affect equality, expansion, or damage. Never
    # silently discard one when packing the isolated arithmetic kernel.
    labels = tuple(names.split())
    if cls.__match_args__ != labels:
        return None
    return attrgetter(*labels)


_body = _reader(ref.Body, """
    hp block maximum buffer intangible slippery hard shell shell_max hooks remnant wuppy
    osty poison accelerant regen doom plating orichalcum thorns flame strangle artifact
    weak vulnerable strength dexterity frail accuracy paper_krane paper_phrog revives is_secondary
""")
_fight = _reader(ref.Fight, """
    player enemies intents energy free stars burst vigor nib nunchaku flower plays_left
    next_energy order_known status_ticks hand_size fan_of_knives
""")
_play = _reader(ref.Play, """
    cost axis block targets amounts hits repeats energy next_energy stars grant replay statuses
    x bonus heal hp_cost draw discard shivs remove_block strip_artifact block_base block_basis
    dexterity thorns preview basis potion key
""")
_hit = _reader(ref.Hit, "amount stage base")
_supported = all((_body, _fight, _play, _hit))


def attempt(module, fight, cards, cap, unknown):
    if (
        not _supported or type(fight) is not ref.Fight or type(cap) is not int
        or not 1 <= cap <= 256 or not 1 <= len(fight.enemies) <= 5
        or not 1 <= len(cards) <= 10 or type(fight.player) is not ref.Body
        or type(fight.enemies) is not tuple or type(fight.intents) is not tuple
        or any(type(e) is not ref.Body for e in fight.enemies)
        or any(type(h) is not tuple or any(type(x) is not ref.Hit for x in h)
               for h in fight.intents)
        or any(not 1 <= len(g) <= 5 or any(type(v) is not ref.Play for v in g) for g in cards)
    ):
        return None
    # repr ordering and physical-card equivalence affect the first witness,
    # including when the node cap prevents complete traversal.
    groups = sorted((tuple(sorted(group, key=repr)) for group in cards), key=repr)
    classes, moves = [], []
    for i, group in enumerate(groups):
        if i and group == groups[i - 1]:
            classes.append(classes[-1])
        else:
            if group in groups[:i]:
                return None
            classes.append(i)
        moves.append(tuple(map(_play, group)))
    result = module.expand(
        cap,
        (_body(fight.player), tuple(map(_body, fight.enemies)),
         tuple(tuple(map(_hit, h)) for h in fight.intents), *_fight(fight)[3:]),
        tuple(classes),
        tuple(moves),
    )
    if result is NotImplemented:
        return None
    nodes, flags, outcomes = result
    variants = [v for group in groups for v in group]
    reasons = set(unknown)
    reasons.update(
        name for mask, name in ((1, "search_cap"), (2, "hidden_draw"), (4, "discard_choice"))
        if flags & mask
    )
    fields, witnesses = {}, {}
    for i, (key, (value, path)) in enumerate(zip(fast_search.KEYS, outcomes, strict=True)):
        if reasons and (i < 4 or not value):
            continue
        fields[key] = value if i < 4 else bool(value)
        if i < 4 or value:
            witnesses[key] = tuple(variants[j] for j in path)
    return ref.Search(fields, witnesses, nodes, tuple(sorted(reasons)))


class Search(fast_search.Native):
    def __init__(self, encoder, module):
        super().__init__(solve=encoder.solve)
        self.module = module
        self.expanded = 0

    def attempt(self, f, cards, cap, unknown):
        primary = super().attempt(f, cards, cap, unknown)
        if primary is not None or self.module is None:
            return primary
        result = attempt(self.module, f, cards, cap, unknown)
        if result is not None:
            self.expanded += 1
        return result
