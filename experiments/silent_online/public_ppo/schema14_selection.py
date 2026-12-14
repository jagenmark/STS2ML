"""Practice selection based exclusively on completed fresh fights in this worker."""
from collections import Counter, deque
import hashlib
import random

SELECTOR = "uncertainty-hp-v1"


class Selection:
    def __init__(self):
        self.history = deque()
        self.totals = Counter()
        self.metrics = Counter()

    def _count(self, seed, key, won, loss, sign):
        for bucket in (tuple(key), tuple(key[:-1])):
            for owner in (None, seed):
                for metric, value in (("games", 1), ("wins", won), ("hp", loss)):
                    k = bucket, owner, metric
                    self.totals[k] += sign * value
                    if not self.totals[k]:
                        del self.totals[k]

    def observe(self, seed, key, won, loss):
        # Integer basis points prevent drift when expiring old observations.
        item = [seed, key, won, loss]
        self.history.append(item)
        self._count(*item, 1)
        if len(self.history) > 4096:
            self._count(*self.history.popleft(), -1)

    def estimate(self, entry):
        key = entry.get("group")
        if not key or not key[3]:
            return None
        for bucket in (tuple(key), tuple(key[:-1])):
            n, wins, loss = (self.totals[bucket, None, m] -
                             self.totals[bucket, entry["seed"], m]
                             for m in ("games", "wins", "hp"))
            if n >= 8:
                return (wins + 1) / (n + 2), loss / (10000 * max(1, wins))
        return None

    def choose(self, queue, seed, lane, trajectory):
        # Do not consume the policy's RNG. There is one draw per trajectory.
        digest = hashlib.sha256(f"{SELECTOR}/{seed}/{lane}/{trajectory}".encode()).digest()
        rng = random.Random(digest)
        estimates = [self.estimate(t) for t in queue]
        weights = [0. if e is None else (e[0] * (1 - e[0])) ** 3 * (1 + e[1])
                   for e in estimates]
        if rng.random() < .25:
            mode = "uniform"
        else:
            mode = "weighted" if sum(weights) else "fallback"
        i = (rng.choices(range(len(queue)), weights)[0] if mode == "weighted"
             else rng.randrange(len(queue)))
        self.metrics[mode] += 1
        self.metrics["draws"] += 1
        self.metrics["boss"] += int(queue[i]["boss"])
        if estimates[i]:
            self.metrics["known"] += 1
            self.metrics["predicted_wins"] += estimates[i][0]
            supported = [e[0] for e in estimates if e]
            self.metrics["pool_expected"] += sum(supported) / len(supported)
        return i
