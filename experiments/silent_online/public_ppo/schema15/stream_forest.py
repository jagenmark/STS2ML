"""Incremental, once-validated owner plans shared by actor staging and ForestBlock."""

from .accelerated import SPECS, kernels
from .manifest import MAIN, REFERENCES, VOCAB
from .native_actor import Staged
from .overlap_collect import ForestBlock


class StreamBlock:
    """One bounded DAG per lane block. Finish exports the ordinary ForestBlock."""

    def __init__(self, count):
        if any(MAIN[role].fields[0] != "age" for role in ("history", "past_enemy")):
            raise ValueError("Missing history age")
        self.native = kernels()
        self.block = self.native.new_stream(count, len(VOCAB), SPECS, REFERENCES)

    def push(self, decision, cache):
        data = self.native.stream_push(self.block, decision, cache.payloads)
        if (data is None) != (len(decision.menu) == 1):
            raise ValueError("Wrong scoring branch")
        return None if data is None else Staged.from_native(decision, data)

    def finish(self):
        base, owner = self.native.stream_finish(self.block)
        self.block = None
        return ForestBlock._from_native(base, owner)
