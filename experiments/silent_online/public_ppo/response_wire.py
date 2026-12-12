"""Optional private RPC codec for the pinned native session."""

import hashlib
import json
import sys
from threading import local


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
        self._encoder = msgspec.json.Encoder(order="sorted")
        self._reference = reference_digest
        self._pending = None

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
            if not self._floats:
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
        if pending is not None and pending is response and (not self._floats or "_pimc_profile" not in response):
            wire = self._encoder.encode(response)
            # The pinned bridge uses ensure_ascii=True, including U+007F.
            if wire.isascii() and b"\x7f" not in wire:
                return hashlib.sha256(wire).hexdigest()
        return self._reference(response)
