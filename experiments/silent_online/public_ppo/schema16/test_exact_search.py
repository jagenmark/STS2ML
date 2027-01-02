"""Differential checks against the unmodified public search, including paths."""

from dataclasses import replace
from random import Random

import pytest

from . import exact_search as es, public_codec

Body, Hit, Fight, Play = es.ref.Body, es.ref.Hit, es.ref.Fight, es.ref.Play


@pytest.fixture
def kernel():
    module = public_codec.load()
    if module is None:
        pytest.skip("Set both S16_PUBLIC_CODEC pins for the accelerated-path tests")
    return module


def _check(kernel, fight, cards, cap, unknown=(), *, optional=False):
    expected = es.ref.coupled_search(fight, cards, cap=cap, unknown=unknown)
    observed = es.attempt(kernel, fight, cards, cap, unknown)
    if optional and observed is None:
        return False
    assert observed == expected, (fight, cards, cap)
    assert all(type(v) is type(expected.fields[k]) for k, v in observed.fields.items())
    return True


def test_cap_duplicates_and_reasons(kernel):
    fight = Fight(Body(40), (Body(14), Body(11)),
                  ((Hit(9, "capped", 9),), (Hit(2), Hit(2))), energy=3, hand_size=7)
    shiv = tuple(Play(0, 1, targets=(i,), amounts=(4,), key="CARD.SHIV") for i in range(2))
    poison = tuple(Play(1, 0, targets=(i,), statuses=(("poison", 6),)) for i in range(2))
    weak = tuple(Play(0, 1, targets=(i,), amounts=(3,), statuses=(("weak", 1),))
                 for i in range(2))
    cards = (shiv, poison, weak, shiv, (Play(1, 0, block=5),), shiv, (Play(1, 0, block=5),))
    for cap in (1, 2, 6, 32, 192, 256):
        _check(kernel, fight, cards, cap)
    _check(kernel, fight, cards + ((Play(1, 0, draw=1),), (Play(0, 0, discard=1),)),
           8, ("unresolved_operation", "modified_card"))


def test_defer_unknown_or_unrepresented_transitions(kernel):
    f = Fight(Body(4), (Body(1),), ((Hit(2, "capped"),),), energy=1)
    attack = Play(0, 1, targets=(0,), amounts=(3,))
    variants = [
        (f, Play(0, 1, targets=(0,), statuses=(("weak", 1),))),
        (f, Play(0, 1, targets=(0,), amounts=(3,), basis=((1, 0, 0, False, 0),), preview=True)),
        (f, replace(attack, shivs=1)),
        (f, replace(attack, block_basis=1)),
        (f, replace(attack, potion=True)),
        (f, replace(attack, x="skewer")),
        (replace(f, enemies=(Body(1, revives=True),)), attack),
        (replace(f, player=Body(1, wuppy=1)), attack),
        (replace(f, player=Body(1, intangible=1)), attack),
        (replace(f, player=Body(1, hooks=("rod",))), attack),
        (replace(f, player=Body(1, osty=Body(2))), attack),
        (replace(f, burst=1), attack),
        (replace(f, free=(1, 0, 0)), attack),
        (replace(f, order_known=False), attack),
        (replace(f, intents=((Hit(0, "missing_intent"),),)), attack),
    ]
    for fight, play in variants:
        assert es.attempt(kernel, fight, ((play,),), 192, ()) is None
    assert kernel.expand(0, (), (), ()) is NotImplemented
    assert kernel.expand(1, (None,)*17, (), ()) is NotImplemented


def scenarios(seed, count):
    r = Random(seed)
    pick = r.choice

    def body(secondary=False):
        shell = pick((None, None, 2, 6))
        return Body(
            r.randrange(1, 25), r.randrange(9), 28, hard=pick((None, 5)), shell=shell,
            shell_max=10 if shell is not None else None, poison=r.randrange(5),
            accelerant=r.randrange(2), regen=r.randrange(3), doom=pick((0, 3)),
            plating=r.randrange(3), orichalcum=bool(r.randrange(2)), thorns=r.randrange(4),
            strangle=r.randrange(2), artifact=r.randrange(2), weak=r.randrange(2),
            vulnerable=r.randrange(2), strength=r.randrange(-2, 4), dexterity=r.randrange(-2, 3),
            frail=r.randrange(2), accuracy=r.randrange(4), is_secondary=secondary,
        )

    for _ in range(count):
        n = r.randrange(1, 5)
        enemies = tuple(body(i > 0 and bool(r.randrange(2))) for i in range(n))
        hits = tuple(tuple(Hit(r.randrange(11), pick(("raw", "capped")), r.randrange(9))
                           for _ in range(r.randrange(4))) for _ in enemies)
        fight = Fight(
            body(), enemies, hits, r.randrange(5), vigor=r.randrange(3),
            nib=pick((None, 1, 2)), nunchaku=pick((None, 1, 2)), plays_left=pick((None, 1, 2)),
            status_ticks=pick(((), ((-1, True), (1, False)))), hand_size=r.randrange(8),
        )
        cards = []
        for j in range(r.randrange(1, 7)):
            if j and not r.randrange(5):
                cards.append(pick(cards))
                continue
            targets = pick((((),), (tuple(range(n)),), tuple((i,) for i in range(n))))
            effect = pick(("weak", "poison", "vulnerable", "strangle"))
            attack = bool(r.randrange(2))
            base = Play(
                r.randrange(3), int(attack), r.randrange(5), hits=r.randrange(3),
                repeats=pick((1, 1, 1, 2)), energy=r.randrange(2), next_energy=r.randrange(2),
                statuses=((effect, r.randrange(1, 4)),), draw=int(not r.randrange(12)),
                discard=int(not r.randrange(12)), remove_block=bool(r.randrange(2)),
                strip_artifact=bool(r.randrange(2)), block_base=bool(r.randrange(2)),
                key=pick(("CARD.SHIV", "TEST")),
            )
            cards.append(tuple(replace(
                base, targets=t, amounts=tuple(r.randrange(10) for _ in t) if attack else ()
            ) for t in targets))
        yield fight, tuple(cards), pick((1, 8, 24, 64))


def test_differential(kernel):
    hits = sum(_check(kernel, *case, optional=True) for case in scenarios(7745, 120))
    assert hits >= 90
