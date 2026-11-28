"""Integer role counts shared by the compiled and Python feature extractors."""

_S4_BLOCK = frozenset(
    "DEFEND_SILENT DEFLECT BACKFLIP BLUR DASH DODGE_AND_ROLL HAND_TRICK CLOAK_AND_DAGGER SURVIVOR LEG_SWEEP PIERCING_WAIL ESCAPE_PLAN".split()
)
_S4_DRAW = frozenset(
    "ACROBATICS ADRENALINE BACKFLIP CALCULATED_GAMBLE DAGGER_THROW ESCAPE_PLAN PREPARED EXPERTISE".split()
)
_S4_POISON = frozenset(
    "DEADLY_POISON POISONED_STAB SNAKEBITE BOUNCING_FLASK NOXIOUS_FUMES ENVENOM BUBBLE_BUBBLE CORROSIVE_WAVE".split()
)
_S4_SHIV = frozenset(
    "BLADE_DANCE CLOAK_AND_DAGGER HIDDEN_DAGGERS LEADING_STRIKE INFINITE_BLADES BLADE_OF_INK UP_MY_SLEEVE SHIV".split()
)

_S5_WEAK_WAIL = frozenset(
    "NEUTRALIZE LEG_SWEEP SUCKER_PUNCH PIERCING_WAIL MALAISE HAZE".split()
)
_S5_DRAW_ENERGY = frozenset(
    (*_S4_DRAW, "TACTICIAN", "CONCENTRATE", "OUTMANEUVER", "DOPPELGANGER", "FLYING_KNEE", "REFLEX")
)


def draw_role_counts(cards):
    block = draw = poison = shiv = 0
    for card in cards:
        name = card.name
        block += name in _S4_BLOCK
        draw += name in _S4_DRAW
        poison += name in _S4_POISON
        shiv += name in _S4_SHIV
    return block, draw, poison, shiv


def pile_role_counts(cards):
    block = attack = draw = poison = shiv = power = weak = junk = escapes = 0
    for card in cards:
        name, kind = card.name, card.kind
        block += name in _S4_BLOCK
        attack += kind == "Attack"
        draw += name in _S4_DRAW
        poison += name in _S4_POISON
        shiv += name in _S4_SHIV
        power += kind == "Power"
        weak += name in _S5_WEAK_WAIL
        junk += kind in ("Status", "Curse")
        escapes += name == "FRANTIC_ESCAPE"
    return (block, attack, draw, poison, shiv, power, weak, junk), escapes


def retained_role_counts(hand):
    block = attack = weak = power = draw_energy = zero = escapes = junk = 0
    total_cost = playable = 0
    for card in hand:
        variant = card.variant
        name, kind = variant.name, variant.kind
        block += name in _S4_BLOCK
        attack += kind == "Attack"
        weak += name in _S5_WEAK_WAIL
        power += kind == "Power"
        draw_energy += name in _S5_DRAW_ENERGY
        escapes += name == "FRANTIC_ESCAPE"
        if kind in ("Status", "Curse"):
            junk += 1
        elif variant.cost >= 0:
            zero += variant.cost == 0
            total_cost += variant.cost
            playable += 1
    average_cost = total_cost / playable if playable else 0.0
    return block, attack, weak, power, draw_energy, zero, escapes, junk, average_cost
