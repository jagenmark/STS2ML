"""Conservative policy-only supervision from asynchronous public PIMC pairs."""

from collections import Counter
import json
from pathlib import Path
import zlib

import numpy as np

from expert_stream import MAX_LABEL_AGE, MAX_LABELS, MAX_QUEUE_AGE, decode_target, read_slot


USES = 4
MAX_PER_UPDATE = 16
DRIFT_LIMIT = .25
MARGIN_SCALE = .05
LOG_ODDS_STEP = 1.
REFRESH = 4


def eligible_version(data, versions, generation):
    source, teacher = data["generation"], data["teacher"]
    if any(type(n) is not int or n < 0 for n in (source, teacher)):
        return "invalid"
    if max(source, teacher) > generation:
        return "future"
    if (generation - min(source, teacher) > MAX_LABEL_AGE
            or not -MAX_QUEUE_AGE <= source - teacher <= REFRESH):
        return "stale"
    if str(teacher) not in versions or versions[str(teacher)] != data["teacher_sha"]:
        return "foreign"
    return "ready"


class Inbox:
    """One bounded reader per learner. Resume always starts with an empty inbox."""

    def __init__(self, path):
        self.path = Path(path)
        self.files = {}
        self.last = {}
        self.pending = {}
        self.counts = Counter()

    def poll(self, generation):
        self.counts.clear()
        cutoff = generation - MAX_LABEL_AGE
        self.last = {k: v for k, v in self.last.items() if v >= cutoff}
        self.pending = {k: v for k, v in self.pending.items() if k in self.last}
        try:
            versions = json.loads((self.path / "weights.json").read_bytes())["versions"]
            slots = sorted(self.path.glob("target-*.z"))
            if not isinstance(versions, dict):
                raise ValueError("Missing version registry")
        except (OSError, KeyError, TypeError, ValueError):
            self.counts["unavailable"] += 1
            return
        for path in slots[:MAX_LABELS]:
            token = None
            try:
                stat = path.stat()
                token = stat.st_ino, stat.st_mtime_ns, stat.st_size
                if self.files.get(path) == token:
                    continue
                data = read_slot(path)
                reason = eligible_version(data, versions, generation)
                if reason == "future":
                    continue
                self.files[path] = token
                if reason != "ready":
                    self.counts[reason] += 1
                    continue
                key = data["row_digest"]
                if key in self.last:
                    self.counts["duplicate"] += 1
                    continue
                item = decode_target(data)
                self.last[key] = min(data["generation"], data["teacher"])
                self.pending[key] = (item, 0)
                self.counts["accepted"] += 1
            except OSError:
                self.counts["busy"] += 1
            except (KeyError, TypeError, IndexError, ValueError, OverflowError, zlib.error):
                if token is not None:
                    self.files[path] = token
                self.counts["invalid"] += 1
        if len(self.pending) > MAX_LABELS:
            oldest = sorted(self.pending, key=self.last.get)[:-MAX_LABELS]
            self.counts["evicted"] += len(oldest)
            for key in oldest:
                del self.pending[key]

    def take(self, generation, *, shadow=False):
        self.poll(generation)
        self.counts["available"] = len(self.pending)
        keys = sorted(self.pending, key=lambda k: (self.pending[k][1], -self.last[k], k))
        chosen = []
        for key in keys[:MAX_PER_UPDATE]:
            item, uses = self.pending.pop(key)
            if uses + 1 < USES:
                self.pending[key] = item, uses + 1
            chosen.append(item)
        self.counts["max_age"] = max((generation - self.last[k] for k in keys[:len(chosen)]), default=0)
        return [] if shadow else chosen


class PairBatch:
    """Each root adds at most one unit of action-gradient per live decision.

    Never match an old policy distribution. Move only the log-odds of the
    confirmed pair, stopping after a one-nat shift relative to the teacher.
    Drop the gradient if the student has already moved or diverged too far.
    """

    def __init__(self, items, device):
        import torch
        if not 1 <= len(items) <= MAX_PER_UPDATE:
            raise ValueError("Invalid number of search corrections")
        self.rows, probabilities, pairs, margins = zip(*items, strict=True)
        padded = np.zeros((len(items), max(map(len, probabilities))), np.float32)
        for i, p in enumerate(probabilities):
            padded[i, :len(p)] = p
        self.probabilities = torch.as_tensor(padded, device=device)
        self.pairs = torch.as_tensor(pairs, device=device)
        teacher = self.probabilities.gather(1, self.pairs).log()
        self.goal = teacher[:, 0] - teacher[:, 1] + LOG_ODDS_STEP
        self.confidence = torch.as_tensor(margins, dtype=torch.float32, device=device).div(MARGIN_SCALE).clamp(max=1.)
        self.stats = []

    def loss(self, logits, live):
        from torch.nn import functional as F
        import torch
        teacher = self.probabilities
        width = logits.shape[1]
        teacher = F.pad(teacher[:, :width], (0, max(0, width - teacher.shape[1])))
        drift = .5 * (logits.detach().float().softmax(-1) - teacher).abs().sum(1)
        pair = logits.gather(1, self.pairs)
        residual = (self.goal - (pair[:, 0] - pair[:, 1])).relu()
        gate = (1 - drift / DRIFT_LIMIT).clamp(min=0.)
        weight = self.confidence * gate
        error = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none")
        penalty = weight * error
        # A confident EMA-vs-challenger result need not compare the move
        # preferred by the current learner. Observe this before each update.
        favorite = logits.detach().argmax(1)
        original = favorite == self.pairs[:, 1]
        proposed = favorite == self.pairs[:, 0]
        third = ~(original | proposed)
        self.stats.append(torch.stack((penalty.detach(), drift, (gate == 0).float(),
                                       (residual.detach() == 0).float(), weight, original.float(),
                                       proposed.float(), third.float(),
                                       (third & (penalty.detach() > 0)).float()), 1))
        return penalty.sum() / live

    def metrics(self):
        import torch
        observed = torch.cat(self.stats)
        if len(observed) != 2 * len(self.rows):
            raise RuntimeError("Not every search pair was used exactly once per epoch")
        loss, drift, rejected, satisfied, weight, original, proposed, third, active_third = observed.mean(0).tolist()
        return dict(expert_rows=len(self.rows), expert_pair_error=loss, expert_tv=drift,
                    expert_drift_rejected=rejected, expert_satisfied=satisfied, expert_weight=weight,
                    expert_top_original=original, expert_top_proposed=proposed, expert_top_other=third,
                    expert_active_other=active_third)
