"""Optional private RPC codec for the pinned native session."""

import hashlib
import json
import sys
from functools import lru_cache
from threading import local

from public_cache import reuse_public, with_session_globals

try:
    from _response_canonical_v2 import Encoder as CanonicalEncoder, RowDecoder
except ImportError:
    RowDecoder = None
    try:
        from _response_canonical_v1 import Encoder as CanonicalEncoder
    except ImportError:
        CanonicalEncoder = None


_ASCII = bytes(range(128))
_dump_action = reuse_public(json.dumps)


@lru_cache(maxsize=128)
def _escape(char):
    return char.encode("utf-8"), json.encoder.encode_basestring_ascii(char)[1:-1].encode("ascii")


def _ascii_wire(data):
    # The sorted encoder emits UTF-8. Removing ASCII leaves complete UTF-8
    # sequences, so only the few non-ASCII characters need escaping. Bound
    # the number of passes and use the pinned serializer for longer text.
    if not data.isascii():
        symbols = data.translate(None, _ASCII)
        if len(symbols) > 96:
            return None
        unique = set(symbols.decode("utf-8"))
        if len(unique) > 8:
            return None
        for char in unique:
            data = data.replace(*_escape(char))
    if 127 in data:
        data = data.replace(b"\x7f", b"\\u007f")
    return data


def load_msgspec(directory):
    """Prefer the actor's local wheel without adding it to the permanent import path."""
    location = str(directory) if (directory / "msgspec" / "__init__.py").is_file() else None
    if location:
        sys.path.insert(0, location)
    try:
        import msgspec
    except ImportError:
        return None
    finally:
        if location:
            sys.path.remove(location)
    return msgspec


class ResponseWire(local):
    """Keep the decoder and its one-use digest hint local to each actor lane."""

    def __init__(self, msgspec, reference_digest):
        self._decode_error = msgspec.DecodeError
        self._decoder = msgspec.json.Decoder(float_hook=self._float)
        self._canonical = CanonicalEncoder() if CanonicalEncoder is not None else None
        self._encoder = msgspec.json.Encoder(order="sorted")
        self._choice_decoder = msgspec.json.Decoder(float_hook=float)
        self._reference = reference_digest
        self._pending = None

    @staticmethod
    def dumps(value):
        # The pinned request also serializes diagnostics and restore data.
        # Only cache the immutable JSON text for ordinary action commands.
        if isinstance(value, dict) and value.get("cmd") == "action":
            return _dump_action(value)
        return json.dumps(value)

    def choice(self, data):
        # Keep a fresh, detached choice and do not touch the one-shot RPC hint.
        try:
            return self._choice_decoder.decode(data)
        except (self._decode_error, UnicodeError, RecursionError):
            return json.loads(data)

    def _float(self, text):
        # Preserve Python's rounding, negative zero and exponent formatting.
        self._floats += 1
        return float(text)

    def loads(self, line):
        self._pending = None
        self._floats = 0
        try:
            response = self._decoder.decode(line)
        except (self._decode_error, UnicodeError, RecursionError):
            # Keep the bridge's original exceptions and legacy JSON extensions.
            return json.loads(line)
        if isinstance(response, dict):
            if self._canonical is not None or not self._floats:
                self._pending = response
            else:
                # Search lanes drop their flat timing object before hashing.
                # Only allow the fast digest when it accounts for *all* floats.
                profile = response.get("_pimc_profile")
                if isinstance(profile, dict) and sum(type(v) is float for v in profile.values()) == self._floats:
                    self._pending = response
        return response

    def digest(self, response):
        # NativeSession._request hashes the untouched object immediately after _read.
        pending, self._pending = self._pending, None
        if pending is not None and pending is response:
            if self._canonical is not None:
                # The optional writer handles Python float repr directly. It
                # always visits the current tree, after PIMC strips telemetry.
                wire = self._canonical.encode(response)
            elif not self._floats or "_pimc_profile" not in response:
                wire = _ascii_wire(self._encoder.encode(response))
            else:
                wire = None
            if wire is not None:
                return hashlib.sha256(wire).hexdigest()
        return self._reference(response)


class _RowWire:
    """Transport for one simulator. A lane can move between Python threads."""

    def __init__(self, wire, error):
        self.wire = wire
        self.error = error
        self.rows = RowDecoder()

    def dumps(self, value):
        # The pinned request also uses dumps for its trace and error records.
        # Keep the action and all public records free of private wire metadata.
        if isinstance(value, dict) and value.get("cmd") == "action":
            value = dict(value, _public_rows_v1=True)
        return self.wire.dumps(value)

    def digest(self, response):
        if not isinstance(response, dict) or "_public_rows_v1" not in response:
            return self.wire.digest(response)
        self.wire._pending = None
        try:
            packed = self.rows.consume(response)
        except (ValueError, TypeError, RecursionError, OverflowError) as exc:
            # The pinned _request closes the entire session on any exception.
            raise self.error(f"Invalid public row response ({exc})") from exc
        return hashlib.sha256(packed).hexdigest() if packed is not None else self.wire._reference(response)


def row_request(native, wire):
    """Reuse the pinned request's identity checks, timeout and failure handling."""
    transport = _RowWire(wire, native.NativeError)
    return with_session_globals(native.NativeSession._request, json=transport, digest=transport.digest)
