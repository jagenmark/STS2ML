"""Generate the private CPython 3.14 codec from the actor's public Python functions.

Keep the reference implementation importable without Cython. Only this build
step combines the three versions of the effect classes. Their ordinary Python
numeric operations and inheritance order must match the reference.
"""

import ast
import hashlib
from pathlib import Path
import sys


SOURCES = ("_schema12_wire.pyx", "_schema12_build.py", "numeric.py", "schema10_effects.py",
           "schema10_features.py", "schema11_features.py", "schema12_effects.py", "schema12_features.py")


def source_digest(root):
    digest = hashlib.sha256()
    for name in SOURCES:
        data = (root / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Review the actor codec before changing {old!r}")
    return text.replace(old, new)


def section(text, name):
    lines = text.splitlines(keepends=True)
    node, = [node for node in ast.parse(text).body if getattr(node, "name", "") == name]
    return "".join(lines[node.lineno - 1:node.end_lineno]) + "\n\n"


def generate(root):
    def read(name):
        return (root / name).read_text(encoding="utf-8-sig")

    original = read("schema10_effects.py")
    middle = section(read("schema11_features.py"), "Effects")
    current = read("schema12_effects.py")
    corrected = section(read("schema12_features.py"), "PreviewCorrections")
    # The inherited view is read-only and local to the current decision.
    # Replace the __dict__ copy with the same references in typed slots.
    attrs = ("state", "board", "player", "active", "targets", "relics", "inventory",
             "sly_available", "unknown_action_powers")
    actual = {node.attr for node in ast.walk(ast.parse(section(original, "Effects")))
              if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
              and isinstance(node.value, ast.Name) and node.value.id == "self"}
    if actual != set(attrs):
        raise ValueError("Review inherited effect fields before compiling")

    original = replace_once(original, "class Effects:", """cdef class Effects10:
    cdef object state, board, player, inventory, sly_available, unknown_action_powers
    cdef dict active, targets, relics""")
    for name in ("relic_var", "retains_hand", "next_turn_energy", "poison_hits", "before_attack"):
        original = replace_once(original, f"def {name}(", f"cdef inline object {name}(")
    for name in ("entry", "sly", "upgrades"):
        original = replace_once(original, f"def {name}(", f"cpdef inline object {name}(")
    original = replace_once(original, "def damage_after(hp, block, amount, hits, active, *, poison=False):",
                            "cdef object damage_after(hp, block, amount, hits, active, poison=False):")
    middle = replace_once(middle, "class Effects(Effects10):", "cdef class Effects11(Effects10):")
    current = current[current.index("def segments("):].replace("base.", "effects_base.")
    current = replace_once(current, "class Effects(Effects11):", """cdef class Effects(Effects11):
    cdef dict reviving
    cdef object queen_present""")
    current = replace_once(current, "self, state, inherited=None", "self, state, Effects11 inherited=None")
    current = replace_once(current, "self.__dict__.update(vars(inherited))",
                           "\n            ".join(f"self.{name} = inherited.{name}" for name in attrs))
    corrected = replace_once(corrected, "class PreviewCorrections:", """cdef class PreviewCorrections:
    cdef Effects11 inherited
    cdef Effects current
    cdef bint share_play""")
    corrected = replace_once(corrected, "previous.Effects(live)", "Effects11(live)")
    corrected = replace_once(corrected, "live_enemy_view(state, history=False)",
                             "wire.live_enemy_view(state, history=False)")

    numeric = read("numeric.py")
    binding = replace_once(section(numeric, "indexed"), "def indexed(", "cdef inline object indexed(")
    binding += replace_once(section(numeric, "candidate_fields"), "def candidate_fields(",
                            "cdef object candidate_fields(")
    return "\n\n".join((
        read("_schema12_wire.pyx"), original, "from schema11_features import selection_context", middle,
        "import schema10_effects as effects_base", current, "from public_odds import patch_monster_rule",
        corrected, "SCHEMA = 13", binding,
        f"SOURCE_SHA256 = {source_digest(root)!r}\n",
    ))


if __name__ == "__main__":
    Path(sys.argv[1]).write_bytes(generate(Path(__file__).resolve().parent).encode())
