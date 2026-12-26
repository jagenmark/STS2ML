"""Public 4-milestone P(win) auxiliary head, bounded delayed backfill, and 4-task controller.

Learner-only supervision on the public actor context:
    [clear_a1, clear_a2, clear_b1, win]

Leaves the public actor, native DLL ABI, EMA inference archives, and all
``manifest.EXECUTION_FILES`` / ``SCRATCH-01`` locked sources completely untouched.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import hashlib
import math
import random

import torch
from torch import nn
from torch.nn import functional as F


MILESTONES = ("clear_a1", "clear_a2", "clear_b1", "win")
_BLOCK = 32
TOTAL_BUDGET = 0.10
_INITIAL = 0.01
_CAP = 0.10
_DECAY = 0.9
_EPS = 1e-12
_FRESH_TERMINAL_STATUSES = frozenset({"terminal", "step_limit"})
_REPLAY_TERMINAL_STATUSES = frozenset({"terminal", "step_limit", "replayed"})
_PRIMITIVE_TYPES = (bool, int, float, str, type(None))
_ALLOWED_TENSOR_DTYPES = frozenset(
    {
        torch.float16,
        torch.float32,
        torch.float64,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bool,
    }
)
DEFAULT_MAX_PAYLOAD_BYTES = 65536


def _validate_public_payload(payload, *, max_bytes=DEFAULT_MAX_PAYLOAD_BYTES):
    """Require compact, public-only, CPU-owned, JSON/state_fingerprint & weights_only-safe payloads."""
    used = 0

    def visit(obj):
        nonlocal used
        if isinstance(obj, torch.Tensor):
            if obj.device.type != "cpu" or obj.requires_grad or obj.grad_fn is not None:
                raise ValueError("Delayed payload tensors must be detached CPU tensors")
            if obj.dtype not in _ALLOWED_TENSOR_DTYPES:
                raise ValueError(f"Unsupported delayed payload tensor dtype: {obj.dtype}")
            if obj.is_floating_point() and not bool(torch.isfinite(obj).all()):
                raise ValueError("Nonfinite values in delayed payload tensor")
            expected_bytes = obj.element_size() * obj.nelement()
            storage_bytes = obj.untyped_storage().nbytes()
            if not obj.is_contiguous() or storage_bytes != expected_bytes:
                raise ValueError("Delayed payload tensor must have compact, self-owned storage")
            used += storage_bytes
            if used > max_bytes:
                raise ValueError(f"Delayed payload exceeds {max_bytes} byte limit")
            return
        if isinstance(obj, _PRIMITIVE_TYPES):
            if isinstance(obj, float) and not math.isfinite(obj):
                raise ValueError("Nonfinite float in delayed payload")
            used += len(obj.encode("utf8")) if isinstance(obj, str) else 8
            if used > max_bytes:
                raise ValueError(f"Delayed payload exceeds {max_bytes} byte limit")
            return
        if isinstance(obj, (tuple, list)):
            used += 8
            if used > max_bytes:
                raise ValueError(f"Delayed payload exceeds {max_bytes} byte limit")
            for item in obj:
                visit(item)
            return
        if isinstance(obj, dict):
            used += 8
            if used > max_bytes:
                raise ValueError(f"Delayed payload exceeds {max_bytes} byte limit")
            for k, v in obj.items():
                if type(k) is not str:
                    raise ValueError("Delayed payload dict keys must be strings")
                if k == "private" or k.startswith("private_"):
                    raise ValueError("Private fields are forbidden in public delayed payload")
                used += len(k.encode("utf8"))
                if used > max_bytes:
                    raise ValueError(f"Delayed payload exceeds {max_bytes} byte limit")
                visit(v)
            return
        raise ValueError(f"Unsupported delayed payload type: {type(obj).__name__}")

    visit(payload)


def extract_milestones(record, *, expected_lane=None, expected_trajectory=None):
    """Extract verified cumulative binary milestones from a fresh terminal episode receipt.

    Returns ``None`` for practice fights, seed replays, and host errors. Fails
    closed on missing/non-terminal status, missing/non-bool win or step_limit,
    identity mismatches, or corrupt progress fields.
    """
    if type(record) is not dict:
        raise ValueError("Episode receipt must be a dict")

    if expected_lane is not None:
        if "lane" not in record or type(record["lane"]) is not int or record["lane"] != int(expected_lane):
            raise ValueError("Receipt lane mismatch")
    if expected_trajectory is not None:
        if (
            "trajectory" not in record
            or type(record["trajectory"]) is not int
            or record["trajectory"] != int(expected_trajectory)
        ):
            raise ValueError("Receipt trajectory mismatch")

    practice = record.get("practice", False)
    seed_replay = record.get("seed_replay", False)
    if type(practice) is not bool or type(seed_replay) is not bool:
        raise ValueError("practice and seed_replay flags must be booleans")
    if practice and seed_replay:
        raise ValueError("Mixed practice and seed replay receipt")

    host_error = record.get("host_error", False)
    if type(host_error) is not bool:
        raise ValueError("host_error flag must be a boolean")
    status = record.get("status")
    if status == "host_error" or host_error:
        return None

    if practice or seed_replay:
        # Raw collector practice/seed_replay receipts omit status; logged ones use "replayed".
        if status is not None and status not in _REPLAY_TERMINAL_STATUSES:
            raise ValueError(f"Non-terminal replay receipt status: {status!r}")
        return None

    # Fresh full-game terminal receipt: require explicit status, bool win, and matching bool step_limit.
    if type(status) is not str or status not in _FRESH_TERMINAL_STATUSES:
        raise ValueError(f"Missing or non-terminal fresh receipt status: {status!r}")
    if "win" not in record or type(record["win"]) is not bool:
        raise ValueError("Fresh terminal receipt requires boolean 'win'")
    if "step_limit" not in record or type(record["step_limit"]) is not bool:
        raise ValueError("Fresh terminal receipt requires boolean 'step_limit'")

    step_limit = record["step_limit"]
    if step_limit != (status == "step_limit"):
        raise ValueError("Inconsistent step_limit status and flag")

    act = record.get("act")
    floor = record.get("floor")
    if type(act) is not int or act < 1 or type(floor) is not int or floor < 0:
        raise ValueError("Missing or invalid fresh terminal progress")

    for flag_key in ("a1", "act1_clear", "a2", "act2_clear", "act3_boss1_clear"):
        if flag_key in record and record[flag_key] is not None and type(record[flag_key]) is not bool:
            raise ValueError(f"Fresh receipt flag {flag_key!r} must be boolean")

    won = record["win"] and not step_limit
    a1 = bool(record.get("a1") or record.get("act1_clear") or act >= 2)
    a2 = bool(record.get("a2") or record.get("act2_clear") or act >= 3)
    b1 = bool(record.get("act3_boss1_clear") or won)

    if won and not (a1 and a2 and b1):
        raise ValueError("Inconsistent winning receipt")
    if b1 and not (a1 and a2):
        raise ValueError("Inconsistent boss-1 clear receipt")
    if a2 and not a1:
        raise ValueError("Inconsistent act-2 clear receipt")

    return (float(a1), float(a2), float(b1), float(won))


def milestone_targets_row(milestones):
    """Pack a 4-tuple of binary milestones into alternating ``(mask, value)`` pairs."""
    if milestones is None:
        return (0.0,) * 8
    if len(milestones) != 4:
        raise ValueError("Expected four milestone values")
    vals = []
    for v in milestones:
        fv = float(v)
        if fv not in (0.0, 1.0):
            raise ValueError("Milestone targets must be binary")
        vals.append(fv)
    if vals[3] > vals[2] or vals[2] > vals[1] or vals[1] > vals[0]:
        raise ValueError("Milestone targets must be monotonic (a1 >= a2 >= b1 >= win)")
    out = []
    for fv in vals:
        out.extend((1.0, fv))
    return tuple(out)


def _validate_target_tuple(target):
    if type(target) is not tuple or len(target) != 8:
        raise ValueError("Invalid milestone target tuple")
    for i in range(0, 8, 2):
        m, v = target[i], target[i + 1]
        if type(m) is not float or type(v) is not float or m not in (0.0, 1.0) or v not in (0.0, 1.0):
            raise ValueError("Invalid milestone mask/value entry")
        if m == 0.0 and v != 0.0:
            raise ValueError("Masked milestone must carry zero value")
    if all(target[i] == 1.0 for i in range(0, 8, 2)):
        vals = (target[1], target[3], target[5], target[7])
        if vals[3] > vals[2] or vals[2] > vals[1] or vals[1] > vals[0]:
            raise ValueError("Non-monotonic milestone target tuple")


def milestone_scale(targets):
    """Per-milestone effective-batch denominator matching ``packed_learner.aux_scale``."""
    if targets.ndim != 2 or targets.size(1) != 8:
        raise ValueError("Expected [N, 8] milestone target tensor")
    counts = targets[:, ::2].sum(0)
    return torch.where(counts > 0, len(targets) / counts.clamp_min(1), 0.0)


class MilestoneHead(nn.Module):
    """Learner-only 64-unit MLP predicting [clear_a1, clear_a2, clear_b1, win] from public context."""

    def __init__(self, width=256):
        super().__init__()
        self.width = int(width)
        self.net = nn.Sequential(
            nn.Linear(self.width, 64),
            nn.GELU(),
            nn.Linear(64, 4),
        )

    def logits(self, context):
        if context.ndim != 2 or context.size(1) != self.width:
            raise ValueError(f"Expected [N, {self.width}] public context")
        return self.net(context)

    def forward(self, context, targets, scale):
        """Return per-decision weighted BCE loss with no microbatch reduction.

        When the effective batch has zero milestone labels (``scale.sum() == 0``)
        or this microbatch has zero masked rows, returns a detached zero tensor
        so ``milestone_head`` parameters receive ``grad=None`` and Adam does not
        advance their step or drift via stale momentum.
        """
        if (
            context.ndim != 2
            or context.size(1) != self.width
            or targets.shape != (len(context), 8)
            or scale.shape != (4,)
            or targets.requires_grad
            or scale.requires_grad
        ):
            raise ValueError("Invalid milestone features, labels, or denominators")
        if len(context) == 0:
            return context.new_zeros((0,))
        masks = targets[:, ::2]
        if not bool((scale > 0).any()) or not bool((masks > 0).any()):
            return context.new_zeros((len(context),))
        logits = self.net(context)
        values = targets[:, 1::2]
        bce = F.binary_cross_entropy_with_logits(logits, values, reduction="none")
        weights = masks * scale
        active = (scale > 0).sum().clamp_min(1)
        return (weights * bce).sum(1) / active


def clear_unlabeled_milestone_grads(model, has_labels):
    """Clear milestone_head gradients to None on unlabeled effective batches."""
    head = getattr(model, "milestone_head", None)
    if head is None:
        return False
    if not has_labels:
        for p in head.parameters():
            p.grad = None
        return False
    return True


def build_milestone_head(width=256, *, init_seed=515):
    """Deterministically build a CPU MilestoneHead without mutating global RNG state."""
    gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
    with torch.random.fork_rng(devices=[]):
        head = MilestoneHead(width)
    for m in head.modules():
        if isinstance(m, nn.Linear):
            bound = 1.0 / math.sqrt(m.in_features)
            with torch.no_grad():
                m.weight.uniform_(-bound, bound, generator=gen)
                m.bias.uniform_(-bound, bound, generator=gen)
    return head


def attach_milestone_head(model, *, width=256, init_seed=515):
    """Attach a fresh learner-only MilestoneHead without touching actor weights or global RNG."""
    if hasattr(model, "milestone_head"):
        raise ValueError("Model already has milestone_head attached")
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    model.milestone_head = build_milestone_head(width, init_seed=init_seed).to(
        device=device, dtype=dtype
    )
    return model.milestone_head


def milestone_aux_only_loss(head, contexts, targets, *, weight, ramp=1.0):
    """Compute scalar auxiliary-only BCE loss on delayed/backfilled public contexts.

    Returns ``(None, None)`` on empty or all-masked batches so callers cleanly
    skip backward/Adam without producing NaNs or momentum drift.
    """
    if not math.isfinite(weight) or weight < 0 or not math.isfinite(ramp) or not 0.0 <= ramp <= 1.0:
        raise ValueError("Invalid auxiliary weight or ramp")
    if len(contexts) == 0 or len(targets) == 0:
        return None, None
    scale = milestone_scale(targets)
    if not bool((scale > 0).any()):
        return None, None
    per_row = head(contexts, targets, scale)
    if not per_row.requires_grad:
        return None, None
    return (per_row.mean() * float(weight) * float(ramp)), per_row


@dataclass(slots=True)
class _PendingRow:
    payload: object
    created_update: int
    act: int


@dataclass(slots=True)
class _PendingEpisode:
    started_update: int
    seen: int
    rows: list[_PendingRow]


@dataclass(slots=True)
class ReadyMilestoneEntry:
    payload: object
    target: tuple[float, ...]
    created_update: int
    resolved_update: int
    act: int
    won: bool

    @property
    def delayed(self):
        return self.created_update != self.resolved_update


def _act_bucket(act):
    return min(max(int(act), 1), 3)


class DelayedMilestoneBuffer:
    """Bounded, public-only backfill buffer tracking full label retention through consumption.

    - Enforces global pending-episode, pending-row, per-episode, ready-row,
      per-payload byte, and age bounds automatically during normal operations.
    - Never self-evicts the episode currently being extended.
    - Uses deterministic reservoir sampling when a single episode exceeds its
      capacity so late-game decisions are not systematically dropped.
    - Tracks eligible, accepted, resolved, discarded, expired, evicted, and
      actually consumed rows by outcome and act.
    """

    def __init__(
        self,
        *,
        macro_only=True,
        max_pending_episodes=128,
        max_pending_rows=16384,
        max_pending_per_episode=256,
        max_age_updates=8,
        max_ready_rows=16384,
        max_payload_bytes=DEFAULT_MAX_PAYLOAD_BYTES,
        seed=15,
    ):
        if (
            max_pending_episodes < 1
            or max_pending_rows < 1
            or max_pending_per_episode < 1
            or max_age_updates < 1
            or max_ready_rows < 1
            or max_payload_bytes < 64
            or type(seed) is not int
        ):
            raise ValueError("Invalid DelayedMilestoneBuffer configuration")
        self.macro_only = bool(macro_only)
        self.max_pending_episodes = int(max_pending_episodes)
        self.max_pending_rows = int(max_pending_rows)
        self.max_pending_per_episode = int(max_pending_per_episode)
        self.max_age_updates = int(max_age_updates)
        self.max_ready_rows = int(max_ready_rows)
        self.max_payload_bytes = int(max_payload_bytes)
        self.seed = seed
        self._rng = random.Random(seed)

        self._pending: dict[tuple[int, int], _PendingEpisode] = {}
        self._pending_row_count = 0
        self._ready: deque[ReadyMilestoneEntry] = deque()
        self.stats = dict(
            eligible_rows=0,
            accepted_rows=0,
            reservoir_replaced_rows=0,
            pending_evicted_episodes=0,
            pending_evicted_rows=0,
            pending_evicted_by_act={1: 0, 2: 0, 3: 0},
            resolved_same_update_rows=0,
            resolved_same_update_wins=0,
            resolved_delayed_rows=0,
            resolved_delayed_wins=0,
            resolved_by_act={1: 0, 2: 0, 3: 0},
            discarded_episodes=0,
            discarded_rows=0,
            expired_pending_rows=0,
            expired_pending_by_act={1: 0, 2: 0, 3: 0},
            expired_ready_rows=0,
            expired_ready_wins=0,
            expired_ready_by_act={1: 0, 2: 0, 3: 0},
            evicted_ready_rows=0,
            evicted_ready_wins=0,
            evicted_ready_by_act={1: 0, 2: 0, 3: 0},
            consumed_same_update_rows=0,
            consumed_same_update_wins=0,
            consumed_delayed_rows=0,
            consumed_delayed_wins=0,
            consumed_by_act={1: 0, 2: 0, 3: 0},
            consumed_wins_by_act={1: 0, 2: 0, 3: 0},
        )

    @property
    def pending_episodes(self):
        return len(self._pending)

    @property
    def pending_rows(self):
        return self._pending_row_count

    @property
    def ready_rows(self):
        return len(self._ready)

    def _evict_oldest_pending(self, *, exclude_key=None):
        candidates = [k for k in self._pending if k != exclude_key]
        if not candidates:
            return False
        oldest_key = min(candidates, key=lambda k: (self._pending[k].started_update, k))
        ep = self._pending.pop(oldest_key)
        self._pending_row_count -= len(ep.rows)
        self.stats["pending_evicted_episodes"] += 1
        self.stats["pending_evicted_rows"] += len(ep.rows)
        for r in ep.rows:
            self.stats["pending_evicted_by_act"][_act_bucket(r.act)] += 1
        return True

    def expire(self, current_update):
        """Expire pending trajectories and stale ready rows older than ``max_age_updates``."""
        cutoff = int(current_update) - self.max_age_updates
        removed_pending = 0
        for key in list(self._pending):
            if self._pending[key].started_update <= cutoff:
                ep = self._pending.pop(key)
                self._pending_row_count -= len(ep.rows)
                removed_pending += len(ep.rows)
                for r in ep.rows:
                    self.stats["expired_pending_by_act"][_act_bucket(r.act)] += 1
        self.stats["expired_pending_rows"] += removed_pending

        removed_ready = 0
        kept = deque()
        while self._ready:
            entry = self._ready.popleft()
            if entry.created_update <= cutoff:
                removed_ready += 1
                self.stats["expired_ready_rows"] += 1
                self.stats["expired_ready_wins"] += int(entry.won)
                self.stats["expired_ready_by_act"][_act_bucket(entry.act)] += 1
            else:
                kept.append(entry)
        self._ready = kept
        return removed_pending + removed_ready

    def record_step(
        self,
        lane,
        trajectory,
        payload,
        *,
        macro=True,
        practice=False,
        seed_replay=False,
        update=0,
        act=1,
    ):
        """Record a compact, public-only open-episode decision for future milestone backfill."""
        if practice or seed_replay:
            return False
        if self.macro_only and not macro:
            return False
        if type(act) is not int or act < 1:
            raise ValueError("Invalid decision act")
        _validate_public_payload(payload, max_bytes=self.max_payload_bytes)

        current = int(update)
        self.expire(current)
        self.stats["eligible_rows"] += 1

        key = (int(lane), int(trajectory))
        ep = self._pending.get(key)
        if ep is None:
            while len(self._pending) >= self.max_pending_episodes:
                if not self._evict_oldest_pending(exclude_key=key):
                    break
            ep = _PendingEpisode(started_update=current, seen=0, rows=[])
            self._pending[key] = ep

        ep.seen += 1
        row = _PendingRow(payload=payload, created_update=current, act=act)
        if len(ep.rows) < self.max_pending_per_episode:
            while self._pending_row_count >= self.max_pending_rows:
                # Never self-evict `key`; evict another episode or fall back to reservoir replacement.
                if not self._evict_oldest_pending(exclude_key=key):
                    break
            if self._pending_row_count < self.max_pending_rows:
                ep.rows.append(row)
                self._pending_row_count += 1
                self.stats["accepted_rows"] += 1
                return True
            if ep.rows:
                # Only `key` remains and fills `max_pending_rows`: reservoir-replace inside `key`.
                j = self._rng.randrange(ep.seen)
                self.stats["reservoir_replaced_rows"] += 1
                if j < len(ep.rows):
                    ep.rows[j] = row
                    self.stats["accepted_rows"] += 1
                    return True
                return False
            self._pending.pop(key, None)
            self.stats["pending_evicted_rows"] += 1
            self.stats["pending_evicted_by_act"][_act_bucket(act)] += 1
            return False

        # Deterministic reservoir replacement preserves uniform coverage across all acts.
        j = self._rng.randrange(ep.seen)
        self.stats["reservoir_replaced_rows"] += 1
        if j < len(ep.rows):
            ep.rows[j] = row
            self.stats["accepted_rows"] += 1
            return True
        return False

    def resolve_episode(self, lane, trajectory, receipt, *, update=0):
        """Validate receipt BEFORE popping pending rows, then move resolved rows to ready."""
        current = int(update)
        self.expire(current)
        key = (int(lane), int(trajectory))
        milestones = extract_milestones(
            receipt,
            expected_lane=key[0],
            expected_trajectory=key[1],
        )
        ep = self._pending.pop(key, None)
        if ep is None:
            return 0
        self._pending_row_count -= len(ep.rows)
        if milestones is None:
            self.stats["discarded_episodes"] += 1
            self.stats["discarded_rows"] += len(ep.rows)
            return 0

        target = milestone_targets_row(milestones)
        won = milestones[3] == 1.0
        for item in ep.rows:
            if len(self._ready) >= self.max_ready_rows:
                dropped = self._ready.popleft()
                self.stats["evicted_ready_rows"] += 1
                self.stats["evicted_ready_wins"] += int(dropped.won)
                self.stats["evicted_ready_by_act"][_act_bucket(dropped.act)] += 1
            entry = ReadyMilestoneEntry(
                payload=item.payload,
                target=target,
                created_update=item.created_update,
                resolved_update=current,
                act=item.act,
                won=won,
            )
            self._ready.append(entry)
            self.stats["resolved_by_act"][_act_bucket(item.act)] += 1
            if entry.delayed:
                self.stats["resolved_delayed_rows"] += 1
                self.stats["resolved_delayed_wins"] += int(won)
            else:
                self.stats["resolved_same_update_rows"] += 1
                self.stats["resolved_same_update_wins"] += int(won)
        return len(ep.rows)

    def drain(self, limit=None, *, current_update=None):
        """Pop up to ``limit`` (or all) ready entries and record actual consumption metrics."""
        if current_update is not None:
            self.expire(current_update)
        n = len(self._ready) if limit is None else min(int(limit), len(self._ready))
        out = []
        for _ in range(n):
            entry = self._ready.popleft()
            if entry.delayed:
                self.stats["consumed_delayed_rows"] += 1
                self.stats["consumed_delayed_wins"] += int(entry.won)
            else:
                self.stats["consumed_same_update_rows"] += 1
                self.stats["consumed_same_update_wins"] += int(entry.won)
            b = _act_bucket(entry.act)
            self.stats["consumed_by_act"][b] += 1
            self.stats["consumed_wins_by_act"][b] += int(entry.won)
            out.append((entry.payload, entry.target))
        return out

    def retention_audit(self):
        """Audit resolved, retained-in-queue, evicted, expired, and consumed labels with per-act splits."""
        res_same = self.stats["resolved_same_update_rows"]
        res_del = self.stats["resolved_delayed_rows"]
        res_tot = res_same + res_del
        con_same = self.stats["consumed_same_update_rows"]
        con_del = self.stats["consumed_delayed_rows"]
        con_tot = con_same + con_del
        q_n = len(self._ready)
        q_wins = sum(int(e.won) for e in self._ready)
        q_delayed = sum(int(e.delayed) for e in self._ready)
        q_by_act = Counter(_act_bucket(e.act) for e in self._ready)
        return dict(
            eligible_rows=self.stats["eligible_rows"],
            accepted_rows=self.stats["accepted_rows"],
            reservoir_replaced_rows=self.stats["reservoir_replaced_rows"],
            resolved_same_update_rows=res_same,
            resolved_delayed_rows=res_del,
            resolved_by_act=dict(self.stats["resolved_by_act"]),
            resolved_win_rate=(
                (self.stats["resolved_same_update_wins"] + self.stats["resolved_delayed_wins"]) / res_tot
                if res_tot
                else None
            ),
            retained_queue_rows=q_n,
            retained_queue_delayed_rows=q_delayed,
            retained_queue_win_rate=(q_wins / q_n) if q_n else None,
            retained_queue_by_act={1: q_by_act[1], 2: q_by_act[2], 3: q_by_act[3]},
            consumed_same_update_rows=con_same,
            consumed_delayed_rows=con_del,
            consumed_total_rows=con_tot,
            consumed_same_update_win_rate=(
                self.stats["consumed_same_update_wins"] / con_same if con_same else None
            ),
            consumed_delayed_win_rate=(
                self.stats["consumed_delayed_wins"] / con_del if con_del else None
            ),
            consumed_win_rate=(
                (self.stats["consumed_same_update_wins"] + self.stats["consumed_delayed_wins"]) / con_tot
                if con_tot
                else None
            ),
            consumed_by_act=dict(self.stats["consumed_by_act"]),
            consumed_wins_by_act=dict(self.stats["consumed_wins_by_act"]),
            evicted_ready_rows=self.stats["evicted_ready_rows"],
            evicted_ready_wins=self.stats["evicted_ready_wins"],
            evicted_ready_by_act=dict(self.stats["evicted_ready_by_act"]),
            pending_evicted_episodes=self.stats["pending_evicted_episodes"],
            pending_evicted_rows=self.stats["pending_evicted_rows"],
            pending_evicted_by_act=dict(self.stats["pending_evicted_by_act"]),
            expired_pending_rows=self.stats["expired_pending_rows"],
            expired_pending_by_act=dict(self.stats["expired_pending_by_act"]),
            expired_ready_rows=self.stats["expired_ready_rows"],
            expired_ready_wins=self.stats["expired_ready_wins"],
            expired_ready_by_act=dict(self.stats["expired_ready_by_act"]),
            discarded_episodes=self.stats["discarded_episodes"],
            discarded_rows=self.stats["discarded_rows"],
            pending_episodes=self.pending_episodes,
            pending_rows=self.pending_rows,
        )

    def state_dict(self):
        return dict(
            format=3,
            config=dict(
                macro_only=self.macro_only,
                max_pending_episodes=self.max_pending_episodes,
                max_pending_rows=self.max_pending_rows,
                max_pending_per_episode=self.max_pending_per_episode,
                max_age_updates=self.max_age_updates,
                max_ready_rows=self.max_ready_rows,
                max_payload_bytes=self.max_payload_bytes,
                seed=self.seed,
            ),
            rng_state=self._rng.getstate(),
            pending={
                f"{k[0]}:{k[1]}": dict(
                    started_update=ep.started_update,
                    seen=ep.seen,
                    rows=[(r.payload, r.created_update, r.act) for r in ep.rows],
                )
                for k, ep in sorted(self._pending.items())
            },
            ready=[
                (e.payload, e.target, e.created_update, e.resolved_update, e.act, e.won)
                for e in self._ready
            ],
            stats={
                k: dict(v) if isinstance(v, dict) else v
                for k, v in self.stats.items()
            },
        )

    def load_state_dict(self, state):
        if type(state) is not dict or state.get("format") != 3:
            raise ValueError("Invalid DelayedMilestoneBuffer state")
        cfg = state.get("config")
        if type(cfg) is not dict or (
            cfg.get("macro_only") != self.macro_only
            or cfg.get("max_pending_episodes") != self.max_pending_episodes
            or cfg.get("max_pending_rows") != self.max_pending_rows
            or cfg.get("max_pending_per_episode") != self.max_pending_per_episode
            or cfg.get("max_age_updates") != self.max_age_updates
            or cfg.get("max_ready_rows") != self.max_ready_rows
            or cfg.get("max_payload_bytes") != self.max_payload_bytes
            or cfg.get("seed") != self.seed
        ):
            raise ValueError("Mismatched DelayedMilestoneBuffer config")

        raw_pending = state["pending"]
        raw_ready = state["ready"]
        if len(raw_pending) > self.max_pending_episodes or len(raw_ready) > self.max_ready_rows:
            raise ValueError("Serialized buffer exceeds configured bounds")

        pending = {}
        total_pending = 0
        for key_str, ep_dict in raw_pending.items():
            lane_s, traj_s = key_str.split(":", 1)
            key = (int(lane_s), int(traj_s))
            ep_rows = ep_dict["rows"]
            if len(ep_rows) > self.max_pending_per_episode:
                raise ValueError("Serialized episode exceeds per-episode cap")
            parsed = []
            for payload, created, act in ep_rows:
                _validate_public_payload(payload, max_bytes=self.max_payload_bytes)
                if type(created) is not int or type(act) is not int or act < 1:
                    raise ValueError("Invalid serialized pending row")
                parsed.append(_PendingRow(payload=payload, created_update=created, act=act))
            total_pending += len(parsed)
            if total_pending > self.max_pending_rows:
                raise ValueError("Serialized pending rows exceed global cap")
            pending[key] = _PendingEpisode(
                started_update=int(ep_dict["started_update"]),
                seen=int(ep_dict["seen"]),
                rows=parsed,
            )

        ready = deque()
        for payload, target, created, resolved, act, won in raw_ready:
            _validate_public_payload(payload, max_bytes=self.max_payload_bytes)
            t = tuple(target)
            _validate_target_tuple(t)
            if type(created) is not int or type(resolved) is not int or type(act) is not int or type(won) is not bool:
                raise ValueError("Invalid serialized ready entry")
            ready.append(
                ReadyMilestoneEntry(
                    payload=payload,
                    target=t,
                    created_update=created,
                    resolved_update=resolved,
                    act=act,
                    won=won,
                )
            )

        self._rng.setstate(state["rng_state"])
        self._pending = pending
        self._pending_row_count = total_pending
        self._ready = ready
        self.stats = {
            k: dict(v) if isinstance(v, dict) else v
            for k, v in state["stats"].items()
        }


def _offset(seed, block):
    key = f"s14-aux234-v1/{seed}/{block}".encode("ascii")
    return hashlib.blake2s(key, digest_size=1).digest()[0] % _BLOCK


@torch.no_grad()
def _summaries(probes, sampled_rows, n_tasks, delayed_probes=()):
    """Compute per-row gradient norm means matching the actual backward scale.

    Inline probes use ``loss.sum()`` divided by ``sampled_rows``, which equals
    the mean per-row gradient norm. Delayed probes use ``loss.mean()`` directly
    (exact same scale as ``milestone_aux_only_loss``), scaled by ``step_fraction``
    (number of delayed steps / total PPO steps in the update), making the
    measured norm strictly invariant to delayed batch size.
    """
    if not probes and not delayed_probes:
        return [[0, 0.0, 0.0, 0.0]] * n_tasks
    if probes:
        g = torch.stack(probes).float()
        norms = torch.linalg.vector_norm(g, dim=2)
        unit = g / norms.clamp_min(_EPS).unsqueeze(-1)
        cosine = (unit[:, :1] * unit[:, 1:]).sum(-1).clamp(-1, 1)
        ppo, aux = norms[:, :1], norms[:, 1:]
        valid = (ppo > _EPS) & (aux > _EPS)
        counts = valid.sum(0)
        means = norms.sum(0) / sampled_rows
        alignment = (cosine * valid).sum(0) / counts.clamp_min(1)
        result = torch.stack((counts, means[0].expand(n_tasks), means[1:], alignment), dim=1).tolist()
    else:
        result = [[0, 0.0, 0.0, 0.0]] * n_tasks

    if delayed_probes:
        # Each delayed probe is (mean_grad_norm_per_step, step_fraction).
        # Summing (norm * fraction) gives the exact amortized per-PPO-step mean
        # gradient norm added by delayed backfill, invariant to delayed row count.
        idx = n_tasks - 1
        result[idx][2] += sum(float(norm) * float(frac) for norm, frac in delayed_probes)

    if not all(math.isfinite(x) for row in result for x in row):
        raise ValueError("Nonfinite auxiliary gradient probe")
    return result


def _adapt(previous, history, sample, *, per_task_budget, cap=_CAP):
    if min(sample[1:3]) <= _EPS:
        return previous, history
    cosine = sample[3] if sample[0] else (history[2] if history else 0.0)
    observed = (sample[1], sample[2], cosine)
    if history is None:
        history = observed
    else:
        history = tuple(_DECAY * old + (1 - _DECAY) * new for old, new in zip(history, observed))
    ppo, aux, cosine = history
    budget = per_task_budget * max(0.1, 1.0 + min(0.0, cosine))
    target = budget * ppo / aux
    return min(target, previous * 1.25, cap), history


class ExtendedAuxController:
    """4-task adaptive AUX controller preserving the strict 10% combined gradient budget."""

    def __init__(self, seed, *, n_tasks=4, total_budget=TOTAL_BUDGET, cap=_CAP):
        if type(seed) is not int or n_tasks < 1 or not math.isfinite(total_budget) or total_budget <= 0:
            raise ValueError("Expected integer seed, positive task count, and positive budget")
        self.seed = seed
        self.n_tasks = int(n_tasks)
        self.total_budget = float(total_budget)
        self.per_task_budget = self.total_budget / self.n_tasks
        self.cap = float(cap)
        self.completed = 0
        self.microbatches = 0
        self.weights = (_INITIAL,) * self.n_tasks
        self._ema = (None,) * self.n_tasks
        self._probes = None
        self._delayed_probes = None

    @classmethod
    def from_aux_controller(cls, state, *, total_budget=TOTAL_BUDGET):
        """Upgrade a serialized 3-task ``schema15.model.AuxController`` state to 4 tasks."""
        if type(state) is not dict or "completed" not in state or "controller" not in state:
            raise ValueError("Invalid AuxController state")
        inner = state["controller"]
        if (
            type(inner) is not dict
            or inner.get("format") != 1
            or len(inner.get("weights", ())) != 3
            or len(inner.get("ema", ())) != 3
        ):
            raise ValueError("Expected format-1 3-task controller state")

        ctrl = cls(int(inner["seed"]), n_tasks=4, total_budget=total_budget)
        per_task = ctrl.per_task_budget
        migrated_weights = []
        migrated_ema = list(inner["ema"])
        for w, entry in zip(inner["weights"], migrated_ema, strict=True):
            if entry is None:
                migrated_weights.append(float(w))
            else:
                ppo, aux, cos = entry
                budget = per_task * max(0.1, 1.0 + min(0.0, cos))
                bound = budget * ppo / aux
                migrated_weights.append(min(float(w), bound, ctrl.cap))
        migrated_weights.append(_INITIAL)
        migrated_ema.append(None)

        upgraded = dict(
            completed=int(state["completed"]),
            controller=dict(
                format=2,
                n_tasks=4,
                total_budget=ctrl.total_budget,
                seed=int(inner["seed"]),
                microbatches=int(inner["microbatches"]),
                weights=tuple(migrated_weights),
                ema=tuple(migrated_ema),
            ),
        )
        ctrl.load_state_dict(upgraded)
        return ctrl

    def begin_update(self):
        if self._probes is not None:
            raise RuntimeError("Auxiliary update already started")
        self._probes = []
        self._delayed_probes = []
        self._sampled_rows = 0
        self._start = self.microbatches
        self._offset = _offset(self.seed, self.microbatches // _BLOCK)

    def record_delayed_probe(self, per_row_loss, params, *, step_fraction=1.0):
        """Measure unscaled delayed ``per_row_loss.mean()`` gradient norm on ``params``.

        Matches the exact backward normalization of ``milestone_aux_only_loss``
        (batch-size invariant). Pass ``step_fraction = 1 / steps_per_update`` when
        a delayed pass runs on 1 of ``steps_per_update`` optimizer steps, or ``1.0``
        when every optimizer step includes a delayed pass.
        """
        if self._probes is None:
            raise RuntimeError("No active auxiliary update")
        if not math.isfinite(step_fraction) or step_fraction <= 0:
            raise ValueError("Invalid delayed step_fraction")
        if per_row_loss is None or not len(per_row_loss) or not per_row_loss.requires_grad:
            return
        grads = torch.autograd.grad(
            per_row_loss.mean(), params, retain_graph=True, allow_unused=True
        )
        flat = torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).reshape(-1)
                for g, p in zip(grads, params, strict=True)
            ]
        )
        norm = torch.linalg.vector_norm(flat.detach().float()).item()
        if not math.isfinite(norm):
            raise ValueError("Nonfinite delayed auxiliary gradient probe")
        self._delayed_probes.append((norm, float(step_fraction)))

    def combine(self, ppo, tasks, params):
        if self._probes is None:
            raise RuntimeError("No active auxiliary update")
        if (
            ppo.ndim != 1
            or not len(ppo)
            or len(tasks) != self.n_tasks
            or any(t.shape != ppo.shape for t in tasks)
        ):
            raise ValueError(f"Expected {self.n_tasks} per-row auxiliary losses")
        block, pos = divmod(self.microbatches, _BLOCK)
        if pos == 0 and self.microbatches != self._start:
            self._offset = _offset(self.seed, block)
        if pos == self._offset:
            rows = []
            for loss in (ppo, *tasks):
                if not loss.requires_grad:
                    rows.append(torch.cat([torch.zeros_like(p).reshape(-1) for p in params]))
                    continue
                grads = torch.autograd.grad(
                    loss.sum(), params, retain_graph=True, allow_unused=True
                )
                rows.append(
                    torch.cat(
                        [
                            (torch.zeros_like(p) if g is None else g).reshape(-1)
                            for g, p in zip(grads, params, strict=True)
                        ]
                    )
                )
            self._probes.append(torch.stack(rows))
            self._sampled_rows += len(ppo)
        self.microbatches += 1
        total = ppo
        for weight, task in zip(self.weights, tasks, strict=True):
            if task.requires_grad:
                total = torch.add(total, task, alpha=weight)
        return torch.lerp(ppo, total, min(1.0, (self.completed + 1) / 64))

    def end_update(self):
        if self._probes is None or self.microbatches == self._start:
            raise RuntimeError("No completed auxiliary microbatches")
        result = dict(
            aux_grad_samples=len(self._probes),
            aux_grad_rows=self._sampled_rows,
            aux_delayed_probes=len(self._delayed_probes),
            aux_microbatches=self.microbatches - self._start,
        )
        weights, histories = [], []
        for i, sample in enumerate(
            _summaries(self._probes, self._sampled_rows, self.n_tasks, self._delayed_probes)
        ):
            weight = self.weights[i]
            new, history = _adapt(
                weight,
                self._ema[i],
                sample,
                per_task_budget=self.per_task_budget,
                cap=self.cap,
            )
            weights.append(new)
            histories.append(history)
            key = f"aux_{i + 2}_"
            result[key + "weight"] = weight
            result[key + "next_weight"] = new
            result[key + "grad_samples"] = int(sample[0])
            result[key + "ppo_norm"] = sample[1] if self._sampled_rows else None
            result[key + "grad_norm"] = sample[2] if self._sampled_rows else None
            result[key + "cosine"] = sample[3] if sample[0] else None
        self.weights, self._ema = tuple(weights), tuple(histories)
        self._probes = None
        self._delayed_probes = None
        self.completed += 1
        return result

    def state_dict(self):
        if self._probes is not None:
            raise RuntimeError("Cannot checkpoint a partial auxiliary update")
        return dict(
            completed=self.completed,
            controller=dict(
                format=2,
                n_tasks=self.n_tasks,
                total_budget=self.total_budget,
                seed=self.seed,
                microbatches=self.microbatches,
                weights=self.weights,
                ema=self._ema,
            ),
        )

    def load_state_dict(self, state):
        if self._probes is not None:
            raise RuntimeError("Cannot overwrite a partial auxiliary update")
        if type(state) is not dict or set(state) != {"completed", "controller"}:
            raise ValueError("Invalid ExtendedAuxController outer state")
        inner = state["controller"]
        expected_inner = {
            "format",
            "n_tasks",
            "total_budget",
            "seed",
            "microbatches",
            "weights",
            "ema",
        }
        if (
            type(inner) is not dict
            or set(inner) != expected_inner
            or inner["format"] != 2
            or inner["n_tasks"] != self.n_tasks
            or not math.isclose(float(inner["total_budget"]), self.total_budget, rel_tol=0.0, abs_tol=1e-12)
            or type(state["completed"]) is not int
            or state["completed"] < 0
            or type(inner["seed"]) is not int
            or inner["seed"] != self.seed
            or type(inner["microbatches"]) is not int
            or inner["microbatches"] < 0
            or state["completed"] > inner["microbatches"]
            or any(
                type(inner[k]) is not tuple or len(inner[k]) != self.n_tasks
                for k in ("weights", "ema")
            )
        ):
            raise ValueError("Invalid ExtendedAuxController state")
        for weight, entry in zip(inner["weights"], inner["ema"], strict=True):
            if type(weight) is not float or not 0 < weight <= self.cap:
                raise ValueError("Invalid auxiliary weight")
            if entry is None and weight == _INITIAL:
                continue
            if (
                not inner["microbatches"]
                or type(entry) is not tuple
                or len(entry) != 3
                or any(type(x) is not float or not math.isfinite(x) for x in entry)
                or min(entry[:2]) <= _EPS
                or not -1 <= entry[2] <= 1
                or weight * entry[1] > self.per_task_budget * entry[0] * (1 + 1e-12)
            ):
                raise ValueError("Invalid auxiliary gradient history")
        self.completed = state["completed"]
        self.microbatches = inner["microbatches"]
        self.weights, self._ema = inner["weights"], inner["ema"]
