"""Validate and load one incoming rollout during a Schema 13 update."""

import json
import os


def headroom():
    if os.name != "nt":
        return False

    from ppo_long import system_memory

    memory = system_memory()
    return memory["available"] >= 5 * (1 << 30) and memory["commit_free"] >= 6.25 * (1 << 30)


class Incoming:
    """One reader owns the command stream until it receives a shard from every actor."""

    def __init__(self, expected, actors, folder, load, pool, check_memory=headroom):
        self.expected = expected
        self.actors = actors
        self.folder = folder
        self.load = load
        self.pool = pool
        self.check_memory = check_memory
        self.submitted = {}
        self.deferred = {}

    def _submit(self, index, shared):
        path = self.folder / f"g{self.expected.rollout_id:03d}-actor{index:02d}.npz"
        self.submitted[index] = self.pool.submit(self.load, path, False, shared)

    def receive(self, source):
        for _ in range(self.actors):
            line = source.readline()
            if not line:
                raise EOFError("Rollout upload ended early")
            item = json.loads(line)
            if not isinstance(item, dict) or item.get("mode") != "overlap_prefetch" or item.get("compact"):
                raise ValueError("Unexpected overlap message")
            index = item.get("actor_id")
            if (type(index) is not int or not 0 <= index < self.actors
                    or index in self.submitted or index in self.deferred):
                raise ValueError("Duplicate or unknown overlap actor")
            if type(item.get("rollout_id")) is not int or type(item.get("behavior_version")) is not int:
                raise ValueError("Invalid rollout or behavior version")
            self.expected.validate(item, index)
            shared = item.get("shared")
            if self.check_memory():
                self._submit(index, shared)
            else:
                self.deferred[index] = shared

    def progress(self):
        # The reader can add futures during publication. Take a bounded snapshot.
        sent = tuple(self.submitted.values())
        return dict(
            next_prefetch_ready=sum(f.done() for f in sent),
            next_prefetch_submitted=len(sent),
            next_prefetch_deferred=len(self.deferred),
        )

    def finish(self, expected):
        if self.expected != expected:
            raise ValueError("Unexpected prefetched rollout version")
        if len(self.deferred) + len(self.submitted) != self.actors:
            raise ValueError("Incomplete overlapped rollout")
        for index, shared in self.deferred.items():
            self._submit(index, shared)
        return self.submitted
