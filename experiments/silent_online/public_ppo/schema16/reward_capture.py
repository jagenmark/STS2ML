"""Source-only hook for an isolated v114 S16 simulator build.

Apply to the already patched simulator source in the isolated build process,
before compilation. This module never modifies any host or starts a process.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile

from .potions import Offer

ENV = "STS2_S16_PUBLIC_REWARDS"
_START = "private void GenerateCombatRewards(Player player, CombatRoom room)"
_HOOK = "Hook.BeforeCombatRewardOffered(set, player.RunState, room).GetAwaiter().GetResult();"
_ANCHOR = "foreach (var reward in set.Rewards)"
_COLLECT = "reward.SelectUnsynchronized()"
_CODE = r"""if (System.Environment.GetEnvironmentVariable("STS2_S16_PUBLIC_REWARDS") is string trace)
        {
            // Generated public offers include extras and declines, even with a full belt.
            var receipt = new {
                version = 2, act = _runState!.CurrentActIndex + 1, floor = _runState.ActFloor,
                statue = player.Relics.OfType<WhiteBeastStatue>().Any(r => r.Status.ToString() != "Disabled"),
                room = room.RoomType.ToString(), potions = set.Rewards.OfType<PotionReward>().Count()
            };
            System.IO.File.AppendAllText(trace, System.Text.Json.JsonSerializer.Serialize(receipt) + "\n");
        }
        """


def patched_source(source):
    if source.count(_START) != 1 or ENV in source:
        raise ValueError("Unexpected or already patched simulator")
    start = source.index(_START)
    end = source.index("\n    }", start)
    method = source[start:end]
    anchors = (
        "new RewardsSet(player).WithRewardsFromRoom(room)",
        "set.GenerateWithoutOffering().GetAwaiter().GetResult();",
        _HOOK,
        _ANCHOR,
        _COLLECT,
    )
    if any(method.count(x) != 1 for x in anchors):
        raise ValueError("Combat reward pipeline changed")
    order = [method.index(x) for x in anchors]
    if order != sorted(order):
        raise ValueError("Expected generated public rewards before collection")
    return source[:start] + method.replace(_ANCHOR, _CODE + _ANCHOR) + source[end:]


class Reader:
    def __init__(self, path, *, stream=None):
        self.path = Path(path)
        self.offset = 0
        self._stream = stream
        self._source = Path(stream.name) if stream is not None else self.path

    def drain(self):
        # The host appends synchronously before returning a frame.
        if self._stream is not None:
            if self._source != self.path:
                raise ValueError("Changed public reward capture path")
            return self._read(self._stream)
        with self.path.open("rb") as stream:
            return self._read(stream)

    def _read(self, stream):
        size = stream.seek(0, 2)
        if size < self.offset:
            raise ValueError("Truncated public reward capture")
        if size == self.offset:
            return ()
        stream.seek(self.offset)
        data = stream.read(size - self.offset)
        if len(data) != size - self.offset or not data.endswith(b"\n"):
            raise ValueError("Incomplete public reward capture")
        # A malformed batch must be replayed in full on the next attempt.
        result = tuple(Offer.read(json.loads(line)) for line in data[:-1].split(b"\n"))
        self.offset = size
        return result


@contextmanager
def isolated_trace():
    """One file per offline host process. Pass the environment delta to that child only."""
    with tempfile.TemporaryDirectory(prefix="s16-public-") as directory:
        path = Path(directory) / "offers.jsonl"
        path.touch(exist_ok=False)
        if os.name == "nt":
            # The Windows read handle permits the simulator writer and denies
            # file replacement. Retain it only for this isolated host lifetime.
            with path.open("rb", buffering=0) as stream:
                yield {ENV: str(path)}, Reader(path, stream=stream)
        else:
            yield {ENV: str(path)}, Reader(path)
