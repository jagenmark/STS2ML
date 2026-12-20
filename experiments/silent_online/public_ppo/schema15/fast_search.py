"""Opt-in compiled subset. Fall back for any unrepresented effect or resource."""

import ctypes
from pathlib import Path
import subprocess
import _ctypes
from . import calc_combat as ref

SOURCE = Path(__file__).with_name("search.cpp")
KEYS = (
    "hand_max_block",
    "hand_max_damage",
    "hand_max_kills",
    "hand_min_hp_loss",
    "hand_can_full_block",
    "hand_can_kill_all",
    "hand_can_survive",
    "hand_can_kill_and_survive",
    "hand_can_block_and_kill",
)


def build(folder):
    dll = folder / "search.dll"
    subprocess.run(
        ["g++", "-std=c++20", "-O3", "-shared", "-static", str(SOURCE), "-o", str(dll)], check=True
    )
    return Native(dll)


class Native:
    def __init__(self, dll):
        self.lib = ctypes.CDLL(str(dll))
        self.fn = self.lib.search
        self.fn.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        self.hits = 0
        self.fallback = 0

    def close(self):
        if self.lib is not None:
            self.fn = None
            _ctypes.FreeLibrary(self.lib._handle)
            self.lib = None

    def __call__(self, fight, cards, *, cap=ref.CAP, unknown=()):
        cards = tuple(tuple(group) for group in cards)
        result = self.attempt(fight, cards, cap, unknown)
        if result is None:
            self.fallback += 1
            return ref.coupled_search(fight, cards, cap=cap, unknown=unknown)
        self.hits += 1
        return result

    def attempt(self, f, cards, cap, unknown):
        if not (1 <= cap <= 256 and 1 <= len(f.enemies) <= 5 and len(cards) <= 10 and not f.over):
            return
        if f != ref.Fight(f.player, f.enemies, f.intents, energy=f.energy, hand_size=f.hand_size):
            return
        p = f.player
        if p != ref.Body(p.hp, p.block, p.maximum, weak=p.weak, strength=p.strength):
            return
        data = [cap, f.energy, p.hp, p.block, len(f.enemies), 0]
        for e, hits in zip(f.enemies, f.intents, strict=True):
            if not e.hp or e != ref.Body(
                e.hp, e.block, e.maximum, strength=e.strength, weak=e.weak
            ):
                return
            if any(h.stage != "capped" or h.base is None for h in hits):
                return
            incoming = sum(h.amount for h in hits)
            weak = incoming if e.weak else sum(max(0, h.base + e.strength) * 3 // 4 for h in hits)
            data.extend([e.hp, e.block, e.weak, incoming, weak, len(hits)])
        groups = sorted((tuple(sorted(group, key=repr)) for group in cards), key=repr)
        variants = []
        cls = 0
        for i, group in enumerate(groups):
            cls += int(i == 0 or group != groups[i - 1])
            for v in group:
                if (
                    v.axis not in (0, 1, 2)
                    or v.cost < 0
                    or v.draw < 0
                    or v.discard < 0
                    or v.block < 0
                    or len(v.targets) > 1
                    or len(v.targets) != len(v.amounts)
                    or (
                        v.targets
                        and (
                            not v.preview
                            or not 0 <= v.targets[0] < len(f.enemies)
                            or v.amounts[0] < 0
                        )
                    )
                    or (v.basis and v.basis != tuple(ref.basis(f, j) for j in v.targets))
                    or v.block_basis not in (0, None)
                    or (
                        v.statuses
                        and (
                            len(v.statuses) != 1
                            or v.statuses[0][0] != "weak"
                            or v.statuses[0][1] <= 0
                            or not v.targets
                        )
                    )
                    or v
                    != ref.Play(
                        v.cost,
                        v.axis,
                        block=v.block,
                        targets=v.targets,
                        amounts=v.amounts,
                        statuses=v.statuses,
                        draw=v.draw,
                        discard=v.discard,
                        block_base=v.block_base,
                        block_basis=v.block_basis,
                        preview=v.preview,
                        basis=v.basis,
                        key=v.key,
                    )
                ):
                    return
                variants.append(v)
                data.extend(
                    [
                        i,
                        cls,
                        v.cost,
                        v.block,
                        v.targets[0] if v.targets else -1,
                        v.amounts[0] if v.amounts else 0,
                        v.statuses[0][1] if v.statuses else 0,
                        1 if v.draw else 2 if v.discard else 0,
                    ]
                )
        data[5] = len(variants)
        if any(type(x) is not int or not -1 <= x <= 1000000 for x in data):
            return
        out = (ctypes.c_int * 112)()
        if not self.fn((ctypes.c_int * len(data))(*data), len(data), out):
            return
        reasons = set(unknown)
        for flag, reason in zip(out[1:4], ("search_cap", "hidden_draw", "discard_choice")):
            if flag:
                reasons.add(reason)
        values, witnesses = {}, {}
        for i, key in enumerate(KEYS):
            offset = 4 + 12 * i
            value, n = out[offset : offset + 2]
            if reasons and (i < 4 or not value):
                continue
            values[key] = bool(value) if i >= 4 else value
            if i < 4 or value:
                witnesses[key] = tuple(variants[j] for j in out[offset + 2 : offset + 2 + n])
        return ref.Search(values, witnesses, out[0], tuple(sorted(reasons)))
