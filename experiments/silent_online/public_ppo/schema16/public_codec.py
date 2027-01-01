"""Optional, explicitly pinned acceleration of the existing v1 public proof.

Build into a new directory outside the checkout. The collector never compiles
or selects a library implicitly. Both environment values must be supplied by
the owner of the isolated process. The ordinary Python proof is the oracle.
"""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

from .base import manifest, projection

SOURCE = Path(__file__).with_suffix(".cpp")
_IDENTITY = projection.Record.identity
_GETTER = _IDENTITY.fget.__code__
_TYPES = (projection.Record, projection.Sparse, projection.StaticPrior, _IDENTITY)


def _types():
    # Record.identity is a read of prior.identity or None. A patched getter,
    # another descriptor or a foreign row always uses ordinary Python lookup.
    return _TYPES if _IDENTITY.fget.__code__ is _GETTER else None


def _records(module, board, menu, cache):
    return module.records(board, menu, cache, _types())


def _matches(module, board, menu, tokens):
    return module.matches(board, menu, tokens, _types())


def filename():
    h = hashlib.sha256(SOURCE.read_bytes())
    h.update(SOURCE.with_name("exact_search.h").read_bytes())
    h.update(SOURCE.with_name("wire_keys.h").read_bytes())
    h.update(SOURCE.with_name("side_columns.h").read_bytes())
    source = h.hexdigest()[:20]
    return f"_s16_public-{sys.implementation.cache_tag}-{source}.pyd"


def build(directory):
    folder = Path(directory).resolve(strict=True)
    if (
        not folder.is_dir() or folder.is_relative_to(manifest.HERE.resolve().parents[3])
        or any(p.lower().startswith("public-ppo-schema") for p in folder.parts)
    ):
        raise ValueError("Build outside the checkout and live trees")
    dest = folder / filename()
    if dest.exists():
        raise FileExistsError(dest)
    runtime = Path(sys.base_prefix) / f"python{sys.version_info.major}{sys.version_info.minor}.dll"
    with tempfile.TemporaryDirectory(dir=folder, prefix="s16-proof-") as work:
        target = Path(work) / dest.name
        subprocess.run(
            [
                "g++", "-std=c++20", "-O3", "-shared", "-static", "-s", "-Wall", "-Wextra",
                "-Werror", "-Wl,--no-insert-timestamp", "-I", sysconfig.get_path("include"),
                str(SOURCE.resolve()), str(runtime), "-o", str(target),
            ],
            cwd=work, check=True,
        )
        with dest.open("xb") as output:
            output.write(target.read_bytes())
    return dest


@dataclass(frozen=True)
class Codec:
    path: Path
    sha256: str

    def verify(self):
        path = self.path.resolve(strict=True)
        if path.name != filename() or hashlib.sha256(path.read_bytes()).hexdigest() != self.sha256:
            raise ValueError("Unpinned or stale S16 public codec")
        return path


@lru_cache(maxsize=1)
def _configuration(path, pin):
    if path is None and pin is None:
        return None
    if not path or not pin:
        raise ValueError("Incomplete S16 public codec configuration")
    return Codec(Path(path), pin)


def configured():
    return _configuration(
        os.environ.get("S16_PUBLIC_CODEC"), os.environ.get("S16_PUBLIC_CODEC_SHA256")
    )


@lru_cache(maxsize=1)
def _load(codec):
    path = codec.verify()
    spec = importlib.util.spec_from_file_location("_s16_public", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    codec.verify()
    return module


def load():
    codec = configured()
    return _load(codec) if codec is not None else None


def _fields(module, decision, history, contract, version):
    d = decision.base
    return module.fields(
        decision.actions, d.event_bias, d.bindings, decision.context, contract, history,
        d.macro, d.mode, d.refs, version,
    )


def _macro_state(module, decision, history, contract, version):
    # Exact scalar maps are covered by the immediately preceding validation.
    # All other mutable inputs, including nested commands, are read by value.
    # A miss always compares the ordinary sorted encoding in matches().
    d = decision.base
    stamp = module.map_stamp(decision.context, decision.actions)
    if stamp is NotImplemented:
        return NotImplemented
    commands = tuple((b.kind, b.args) for b in d.bindings)
    others = module.history_state((
        d.event_bias, commands, contract, history,
        d.macro, d.mode, d.refs, version,
    ), {}, ())
    return NotImplemented if others is NotImplemented else (stamp, others)


@dataclass(frozen=True, slots=True)
class Boundary:
    """One current owner only. A digest never authorizes a different frame."""

    decision: object
    base: object
    bindings: tuple
    tokens: object  # Portable field tuple or a single-owner native proof.
    fields: tuple
    digest: str
    state: tuple | None

    @classmethod
    def seal(cls, module, decision, history, contract, version, *, cache=None):
        d = decision.validate().base
        rows = _records(module, d.board, d.menu, cache)
        if rows is NotImplemented:
            return None
        parts = _fields(module, decision, history, contract, version)
        if parts is NotImplemented:
            return None
        board, menu, tokens = rows
        raw = b"".join((parts[0], board, parts[1], menu, parts[2]))
        state = _macro_state(module, decision, history, contract, version) if d.macro else None
        return cls(
            decision, d, d.bindings, tokens, parts, hashlib.sha256(raw).hexdigest(),
            None if state is NotImplemented else state,
        )

    def matches(self, module, decision, history, contract, version):
        if (
            decision is not self.decision or decision.base is not self.base
            or decision.base.bindings is not self.bindings
        ):
            return False
        d = decision.validate().base
        if _matches(module, d.board, d.menu, self.tokens) is not True:
            # A different immutable object may still have the same encoded value.
            # Only the full canonical Python digest can establish this.
            return NotImplemented
        if self.state is not None and (
            _macro_state(module, decision, history, contract, version) == self.state
        ):
            return True
        return _fields(module, decision, history, contract, version) == self.fields


if __name__ == "__main__":
    result = build(sys.argv[1])
    print(result, hashlib.sha256(result.read_bytes()).hexdigest())
