"""Offline adapters. No training, subprocess launch, default-policy changes or private save reads."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math

from . import greedy
from .history import combat
from .observation import Frame, Lane, contract

TRACE_VERSION = "schema16.public-replay.v1"
PREFIX_VERSION = "schema16.public-position.v1"


@dataclass(frozen=True)
class Step:
    """A verified replay command, including both its index and original payload."""

    frame: Frame
    index: int
    kind: str
    args: dict
    proof: str | None = None


def _key(kind, args):
    # Match the checked host transcript. Python dict equality alone merges
    # bools with ints and also merges -0.0 with 0.0.
    return kind, json.dumps(args, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(decision, *, history=None):
    """Hash only ordered student records and optional *public* lane history.

    The seed-dependent private S15 replay digest is validated separately by
    the original lane. It never enters this digest or either actor.
    """

    def record(row):
        return (
            row.role,
            row.tags,
            row.live.layout_id,
            row.live.mask,
            row.live.pairs,
            row.identity,
            row.prior.level if row.prior else None,
            row.relation,
            row.target,
            tuple(record(child) for child in row.children),
        )

    data = dict(version=TRACE_VERSION, contract=contract(), history=history)
    if decision is not None:
        d = decision.validate().base
        data.update(
            board=tuple(map(record, d.board)),
            menu=tuple(map(record, d.menu)),
            bindings=[_key(b.kind, b.args) for b in d.bindings],
            refs=d.refs,
            bias=d.event_bias,
            macro=d.macro,
            mode=d.mode,
            context=decision.context,
            actions=decision.actions,
        )
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def recorded(frame, decision, index):
    """Bind the chosen command and the public inputs even when menus coincide."""
    if type(index) is not int or not 0 <= index < len(decision.base.bindings):
        raise ValueError("Invalid public replay index")
    binding = decision.base.bindings[index]
    kind, args = _key(binding.kind, binding.args)
    return Step(frame, index, kind, json.loads(args), fingerprint(decision))


def _anchor(lane):
    if lane.last is None:
        raise ValueError("Expected a current public boundary")
    _, decision = lane.last
    # S15 starts a new command log for a practice copy. Only its mode and
    # unreferenced history rows may differ. The exact replay proof above
    # retains both, and the original model input is never edited.
    d = decision.base
    rows = tuple(row for row in d.board if row.role != "history")
    if any(
        i >= 0 and (i >= len(rows) or d.board[i] is not rows[i]) for refs in d.refs for i in refs
    ):
        raise ValueError("A command refers past the public practice position")
    decision = replace(decision, base=replace(d, mode=1, board=rows))
    return fingerprint(decision, history=lane.snapshot()["sha256"])


def start_prefix(lane):
    """Bind a public history to its current decision for save-backed practice."""
    return dict(version=PREFIX_VERSION, anchor=_anchor(lane), history=lane.snapshot())


def _resume(prefix, **kwargs):
    if (
        not isinstance(prefix, dict)
        or set(prefix) != {"version", "anchor", "history"}
        or prefix["version"] != PREFIX_VERSION
        or not isinstance(prefix["anchor"], str)
        or not prefix["history"]
    ):
        raise ValueError("Expected a decision-bound public prefix")
    return Lane.restore(prefix["history"], **kwargs), prefix["anchor"]


def _verify_start(lane, expected):
    if expected is not None and _anchor(lane) != expected:
        raise ValueError("Public starting position diverged from its prefix")


def _match(decision, step):
    if (
        not decision
        or type(step.index) is not int
        or not 0 <= step.index < len(decision.base.bindings)
    ):
        raise ValueError("Invalid public replay index")
    binding = decision.base.bindings[step.index]
    if _key(binding.kind, binding.args) != _key(step.kind, step.args):
        raise ValueError("Public command diverged in replay")
    if step.proof is not None and step.proof != fingerprint(decision):
        raise ValueError("Public projection diverged in replay")


def replay(steps, tail, *, lane=None, prefix=None, fresh=False):
    """Reconstruct through the actual public command prefix, including combat.

    Returns the positioned lane and every student decision through the tail.
    No unobserved earlier part of a practice game is reconstructed.
    """
    if sum((lane is not None, prefix is not None, bool(fresh))) > 1:
        raise ValueError("Choose an existing lane, a bound prefix or a new game")
    expected = None
    if prefix is not None:
        lane, expected = _resume(prefix)
    lane = lane or (Lane.new_game() if fresh else Lane())
    records = tuple(steps)
    result = []
    for i, step in enumerate(records):
        decision = lane.observe(step.frame)
        if i == 0:
            _verify_start(lane, expected)
        _match(decision, step)
        result.append(decision)
        after = records[i + 1].frame if i + 1 < len(records) else tail
        lane.advance(decision, step.index, after.state)
    result.append(lane.observe(tail))
    if not records:
        _verify_start(lane, expected)
    return lane, tuple(result)


def practice(tail, *, prefix=None, steps=(), fresh=False):
    """Restore a public prefix if present. A standalone combat is partial."""
    steps = tuple(steps)
    first = steps[0].frame if steps else tail
    # S15 clears RouteHistory only when a combat opens at step zero.
    # A full preliminary run can still be replayed to build this prefix.
    if combat(first.state):
        # A recorded proof covers the original mode and owner facts. Verify
        # those inputs before deriving a distinct practice trajectory.
        if any(step.proof is not None for step in steps):
            replay(steps, tail, prefix=prefix, fresh=fresh)
        steps = tuple(
            replace(step, frame=replace(step.frame, mode=0, owner_facts=True), proof=None)
            for step in steps
        )
        tail = replace(tail, owner_facts=True)
    return replay(steps, replace(tail, mode=0), prefix=prefix, fresh=fresh)


def distill(decision, bindings, post_bias_logits):
    """Attach legal teacher targets after public projection without exposing teacher features."""
    logits = tuple(float(x) for x in post_bias_logits)
    bindings = tuple(bindings)
    if (
        not len(bindings) == len(logits) == len(decision.base.menu)
        or not all(math.isfinite(x) for x in logits)
        or any(
            _key(a.kind, a.args) != _key(b.kind, b.args)
            for a, b in zip(decision.base.bindings, bindings, strict=True)
        )
    ):
        raise ValueError("Distillation menu or legal logits disagree")
    return decision, logits


def distill_replay(steps, tail, targets, *, prefix=None, fresh=False):
    """Rebuild the student chronology once and join every legal teacher menu.

    Each target is a pair of (ordered original commands, legal post-bias
    scores). A terminal has no target. No teacher board enters the lane.
    """
    lane, records = replay(steps, tail, prefix=prefix, fresh=fresh)
    decisions = (d for d in records if d is not None)
    return lane, tuple(distill(d, *target) for d, target in zip(decisions, targets, strict=True))


def evaluate(frame, decision, post_bias_logits, *, grouped=False):
    """Only this explicitly opted-in offline rule changes the greedy comparison."""
    if type(grouped) is not bool:
        raise ValueError("Grouped evaluation requires an explicit boolean")
    if len(post_bias_logits) != len(decision.base.menu):
        raise ValueError("Evaluate legal logits only")
    groups = greedy.removal_groups(frame.state, decision.base, frame.source) if grouped else None
    index, receipt = greedy.choose(post_bias_logits, groups=groups)
    if receipt is not None:
        receipt = replace(receipt, public_sha256=fingerprint(decision))
    return index, receipt


def verify_receipt(frame, decision, post_bias_logits, receipt):
    """Recompute a grouped pick from the public menu and independently supplied scores."""
    index, expected = evaluate(frame, decision, post_bias_logits, grouped=True)
    if isinstance(receipt, greedy.Receipt):
        receipt = asdict(receipt)
    if not isinstance(receipt, dict) or _key("", asdict(expected)) != _key("", receipt):
        raise ValueError("Grouped receipt differs from this public decision or legal scores")
    return index


class Student:
    """Bridge the existing public event and sequencing previews into one lane.

    Supply the existing S15 project_student and student_event functions.
    A public get_map provider is needed before the first map selection and
    on a regeneration. Frames remain usable when no map can be observed.
    """

    def __init__(self, *, project_student, student_event, read_map=None, reader=None):
        self.lane = Lane(projector=project_student)
        self.student_event = student_event
        self.read_map = read_map
        self.reader = reader
        self.previous = None
        self.index = None
        self.expected = None
        self.pending = None

    def reset(self, *, fresh=False, prefix=None):
        if prefix is not None and fresh:
            raise ValueError("Cannot restore and reset a game simultaneously")
        self.expected = None
        if prefix is not None:
            self.lane, self.expected = _resume(prefix, projector=self.lane.projector)
        else:
            self.lane.reset(fresh=fresh)
        # Reset follows the synchronous host reset/restore reply. Any offers
        # already emitted belong to a prior episode or its internal replay.
        # The verified prefix, when present, already accounts for them.
        if self.reader is not None:
            historical = self.reader.drain()
            if fresh and historical:
                raise ValueError("Unexpected reward history at fresh start")
        self.previous = self.index = self.pending = None

    def snapshot(self):
        if self.index is not None:
            raise ValueError("Dispatched command has no resulting frame yet")
        return self.lane.snapshot()

    def history_digest(self):
        if self.index is not None:
            raise ValueError("Dispatched command has no resulting frame yet")
        return self.lane.history.digest()

    def receive(self, env, frame):
        """Consume exactly one reply immediately, even before paired teacher alignment."""
        if self.pending is not None:
            raise ValueError("Unprojected public frame")
        state = frame.state
        if self.previous is not None:
            if self.index is None:
                raise ValueError("Expected the preceding command before a new frame")
            self.lane.advance(self.previous, self.index, state)
            self.previous = self.index = None
        if state["decision"] == "game_over" or getattr(frame, "done", False):
            if self.expected is not None:
                raise ValueError("Public prefix unexpectedly began at a terminal")
            offers = self.reader.drain() if self.reader else ()
            self.lane.history.observe(state, offers=offers)
            self.lane.last = None
            return
        view = (
            self.student_event(env.event_state(state))
            if state["decision"] == "event_choice"
            else env.sequence_state(state)
        )
        layout = None
        if self.read_map and state.get("context") and not combat(state) and "map_rows" not in state:
            travel = self.lane.history.map
            number, _ = self.lane.history.position(state)
            compass = any(
                r["id"] == "RELIC.GOLDEN_COMPASS" for r in state["player"].get("relics") or ()
            )
            if (
                travel is None
                or travel.act != number
                or not travel.topology
                or (compass and travel.compass_held is False)
            ):
                layout = self.read_map()
        offers = self.reader.drain() if self.reader else ()
        self.lane.last = None
        self.lane.history.observe(view, layout=layout, offers=offers)
        # Capture the exact public owners now. The mode and lane facts arrive
        # at projection time, including on the paired teacher path.
        self.pending = env, frame, (view, frame.actions, env.source, layout, offers)

    def observe(self, env, frame, *, facts, mode=1, cache=None, bias=None, prepared=None):
        if self.pending is None:
            self.receive(env, frame)
        if self.pending is None:
            return None
        owner, received, view = self.pending
        if owner is not env or received is not frame:
            raise ValueError("Stale public reply")
        self.pending = None
        # A separately proven practice prefix must not add route facts to the old inputs.
        observation = Frame(*view, facts=facts, mode=mode, bias=bias, owner_facts=True)
        decision = self.lane._project(observation, prepared=prepared, cache=cache)
        _verify_start(self.lane, self.expected)
        self.expected = None
        self.previous = decision
        return decision

    def dispatched(self, index, command):
        if (
            self.previous is None
            or self.index is not None
            or type(index) is not int
            or not 0 <= index < len(self.previous.base.bindings)
            or self.previous.base.bindings[index] is not command
        ):
            raise ValueError("Expected the exact dispatched legal command")
        self.index = index
