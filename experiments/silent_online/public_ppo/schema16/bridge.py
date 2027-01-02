"""An explicitly offline S15 lane with an extra public chronology.

No host is launched here. The original owner remains responsible for reset,
replay verification, source decoding and dispatch. The extension sees the
published frames, their public previews and accepted command objects only.
"""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

from . import greedy, offline, public_codec
from .base import calc
from .history import combat


@dataclass(frozen=True)
class Episode:
    steps: int
    grouped: bool
    receipts: tuple
    prefix: dict


@contextmanager
def _intercept(instance, name, replacement):
    """Keep the original concrete host and lane types, including existing overrides."""
    namespace = vars(instance)
    missing = object()
    previous = namespace.get(name, missing)
    setattr(instance, name, replacement)
    try:
        yield
    finally:
        if previous is missing:
            delattr(instance, name)
        else:
            setattr(instance, name, previous)


@contextmanager
def _observe_bridge(env, prepare):
    """Observe direct host calls inside the original synchronous boss bridge.

    The inherited dispatcher clears env.frame before ordinary commands. Only
    the curriculum bypasses it with an active frame. Keep the exact host type
    (needed by fast18b), never change a class, and restore the instance method
    even when validation or the host fails. The original bridge remains the
    sole authority for choosing actions and verifying both bosses.
    """
    host = env._host
    original, decode = host.step, env._decision
    pending = None
    if getattr(original, "_s16_observer", False):
        raise ValueError("Nested automatic observers")

    def step(wire):
        nonlocal pending
        if pending is not None:
            raise ValueError("Unconsumed automatic host reply")
        frame = env.frame
        if frame is None:
            return original(wire)
        phase = frame.state["decision"]
        kinds = {"card_reward": "skip_card_reward", "map_select": "select_map_node"}
        kind = kinds.get(phase)
        if (
            frame.done
            or kind is None
            or not env._progress.paid_first
            or env._digest != env._fingerprint(frame)
        ):
            raise ValueError("Expired or modified automatic frame")
        (action,) = (a for a in frame.actions if a.kind == kind)
        if offline._key("", wire) != offline._key("", action.command()):
            raise ValueError("Unbound automatic command")
        accepted = prepare(frame, action)
        reply = original(wire)
        pending = frame, reply, accepted
        return reply

    def decision(reply):
        nonlocal pending
        if pending is None:
            return decode(reply)
        frame, expected, accepted = pending
        if reply is not expected or env.frame is not frame:
            raise ValueError("Automatic frame or reply changed during dispatch")
        # A returned error envelope or malformed map is not an accepted
        # dispatch. Let the original decoder verify it exactly once.
        state = decode(reply)
        if env.frame is not frame:
            raise ValueError("Automatic frame changed during decode")
        accepted()
        env.frame = pending = None
        return state

    step._s16_observer = True
    try:
        with _intercept(host, "step", step), _intercept(env, "_decision", decision):
            yield
            if pending is not None:
                raise ValueError("Automatic host reply was not decoded")
    except BaseException:
        env.frame = None
        if isinstance(env, PublicMixin):
            env.public_decision = None
        raise


def bank_practice():
    """Use the original practice class, including gap allocation and verified replay."""
    from schema14_curriculum import bank_practice as original

    class ObservedPractice(original()):
        def bridge(self, frame):
            env = self.c.env
            if frame is not env.frame:
                raise ValueError("Stale boss bridge frame")
            if frame.done or combat(frame.state) or not self.active.get("chain"):
                return super().bridge(frame)
            with _observe_bridge(env, env._prepare_automatic):
                result = super().bridge(frame)
                if result is not env.frame:
                    raise ValueError("Mismatched automatic result")
                return result

    return ObservedPractice


class PublicMixin:
    """Attach before calling the inherited reset, restore or practice loader."""

    def bind_public(
        self, student, *, fresh=False, prefix=None, mode=1, facts=None, cache=None, audit=False
    ):
        if prefix is not None and fresh:
            raise ValueError("A restored prefix cannot start a fresh game")
        if type(mode) is not int or mode not in (0, 1):
            raise ValueError("Unknown student mode")
        self.student = student
        self.public_fresh = fresh
        self.public_start = prefix
        self.public_mode = mode
        self.public_facts = facts or calc.Facts()
        self.public_cache = cache
        self.public_decision = None
        self._audit = audit
        self._codec = public_codec.load() if audit else None
        self._row_cache = None
        self._boundary = None
        self._published_frame = None
        self._trail = []
        self._expected = None
        return self

    def _publish(self, state):
        self.public_decision = None
        self._boundary = None
        self._published_frame = None
        try:
            return self._publish_both(state)
        except BaseException:
            self.frame = self.public_decision = None
            raise

    def _publish_both(self, state):
        frame = super()._publish(state)
        if not frame.steps:
            # An independently restored combat is never a full game prefix.
            self.student.reset(
                fresh=self.public_fresh and not combat(frame.state), prefix=self.public_start
            )
            self._trail = []
            self._row_cache = self._codec.make_cache() if self._codec is not None else None
        facts = self.public_facts
        if state["decision"] in ("map_select", "rest_site"):
            facts = self.route_facts(facts)
        self.public_decision = self.student.observe(
            self, frame, facts=facts, mode=self.public_mode, cache=self.public_cache
        )
        if self._audit:
            i = len(self._trail)
            digest = self._seal_public()
            if self._expected is not None and (
                i >= len(self._expected) or self._expected[i] != digest
            ):
                raise ValueError(f"S16 public replay diverged at step {i}")
            self._trail.append(digest)
            self._published_frame = frame
        return frame

    def _public_digest(self):
        return offline.fingerprint(self.public_decision, history=self.student.history_digest())

    def _seal_public(self):
        if self._codec is None or self.public_decision is None:
            return self._public_digest()
        history = self.student.history_digest()
        self._boundary = public_codec.Boundary.seal(
            self._codec, self.public_decision, history, offline.contract(), offline.TRACE_VERSION,
            cache=self._row_cache,
        )
        if self._boundary is None:
            return offline.fingerprint(self.public_decision, history=history)
        return self._boundary.digest

    def _verify_public(self):
        last = self.student.lane.last
        if (
            not self._trail or self._published_frame is None
            or (self.frame is not None and self.frame is not self._published_frame)
            or self.public_decision is not self.student.previous
            or (last[1] if last is not None else None) is not self.public_decision
        ):
            return False
        boundary = self._boundary
        if boundary is None:
            return self._public_digest() == self._trail[-1]
        if boundary.digest != self._trail[-1]:
            return False
        history = self.student.history_digest()
        same = boundary.matches(
            self._codec, self.public_decision, history, offline.contract(), offline.TRACE_VERSION
        )
        if same is NotImplemented:
            return offline.fingerprint(self.public_decision, history=history) == boundary.digest
        return same

    def public_proof(self):
        """A separate receipt for the entire verified public chronology."""
        self.public_snapshot()
        if not self._audit or not self._verify_public():
            raise ValueError("Expected an audited and unmodified S16 boundary")
        return dict(
            version=offline.TRACE_VERSION, contract=offline.contract(), steps=list(self._trail)
        )

    def restore_verified(self, saved, proof):
        """Run both checks before dispatching each next command in the original replay."""
        with self.verify_replay(proof):
            return self.restore(saved)

    @contextmanager
    def verify_replay(self, proof):
        """Also wraps Practice.restore_active, which intentionally bypasses Lane.restore."""
        if (
            not self._audit
            or self._expected is not None
            or not isinstance(proof, dict)
            or set(proof) != {"version", "contract", "steps"}
            or proof["version"] != offline.TRACE_VERSION
            or proof["contract"] != offline.contract()
            or not isinstance(proof["steps"], list)
            or not proof["steps"]
        ):
            raise ValueError("Expected an S16 public replay receipt")
        self._expected = tuple(proof["steps"])
        try:
            yield
            if tuple(self._trail) != self._expected:
                raise ValueError("S16 public replay length differs")
        except BaseException:
            self.frame = self.public_decision = None
            raise
        finally:
            self._expected = None

    def _bound_index(self, action):
        decision = self.public_decision
        if decision is None:
            raise ValueError("No current offline decision")
        if self._audit and not self._verify_public():
            raise ValueError("Modified S16 public decision")
        indices = [i for i, binding in enumerate(decision.base.bindings) if binding is action]
        if len(indices) != 1:
            raise ValueError("Command is outside the current S15 student menu")
        return indices[0]

    def _prepare_automatic(self, frame, action):
        if self.public_mode != 0 or frame is not self.frame:
            raise ValueError("Expected an active S16 practice frame")
        index = self._bound_index(action)

        def accepted():
            self.student.dispatched(index, action)
            self.public_decision = None

        return accepted

    def pending_step(self, action, *, _verified_unmodified=False):
        # The inherited method consumes self.frame before calling _dispatch.
        if self._audit and self.frame is not self._published_frame:
            raise ValueError("Stale public frame")
        yield from super().pending_step(action, _verified_unmodified=_verified_unmodified)

    def _dispatch(self, state, action):
        if self._audit and (self._published_frame is None or self._published_frame.state is not state):
            raise ValueError("Stale public command source")
        index = self._bound_index(action)
        after = yield from super()._dispatch(state, action)
        self.student.dispatched(index, action)
        self.public_decision = None
        return after

    def public_snapshot(self):
        if self.frame is None or (not self.frame.done and self.public_decision is None):
            raise ValueError("No published public frame")
        return self.student.snapshot()

    def practice_prefix(self):
        """Pair with a separately verified game save at this exact boundary."""
        self.public_snapshot()
        return offline.start_prefix(self.student.lane)

    def teacher_target(self, bindings, post_bias_logits):
        if self.frame is None or self.public_decision is None:
            raise ValueError("Missing or terminal student decision")
        return offline.distill(self.public_decision, bindings, post_bias_logits)

    def evaluate(self, actor, *, max_steps, grouped=False, receipts_directory=None):
        """Bounded greedy run from the current verified position. No resampling."""
        if (
            type(max_steps) is not int
            or type(grouped) is not bool
            or max_steps <= 0
            or self.frame is None
            or self.frame.done
            or (receipts_directory is not None and not grouped)
        ):
            raise ValueError("Expected an active evaluation and a positive step budget")
        if receipts_directory is not None:
            path = greedy.receipt_path(receipts_directory)
            if not path.parent.is_dir():
                raise NotADirectoryError(path.parent)
            if path.exists():
                raise FileExistsError(path)
        receipts = []
        steps = 0
        while not self.frame.done:
            if steps == max_steps:
                raise RuntimeError("Offline step budget reached at a verified decision")
            view, decision = self.student.lane.last
            if decision is not self.public_decision:
                raise ValueError("Stale public projection")
            (pick,) = actor.choose((view,), (decision,), grouped=grouped)
            if (
                type(pick.index) is not int
                or not 0 <= pick.index < len(decision.base.bindings)
                or pick.command is not decision.base.bindings[pick.index]
                or (pick.receipt is not None) != grouped
            ):
                raise ValueError("Policy returned an unbound command or mismatched receipt")
            if (
                grouped
                and offline.verify_receipt(view, decision, pick.logits, pick.receipt) != pick.index
            ):
                raise ValueError("Grouped command does not match the verified pick")
            self.step(pick.command)
            if grouped:
                receipts.append(pick.receipt)
            steps += 1
        if receipts_directory is not None:
            greedy.save_receipts(receipts_directory, receipts)
        return Episode(steps, grouped, tuple(receipts), self.public_snapshot())


def make_lane(host, *, reader=None, read_map=None, **options):
    """Use the pinned S15 projector and lane with an already isolated host.

    As with the original overlap collector, public_ppo must be on PYTHONPATH.
    """
    if "." in __package__:
        from ..schema15 import overlap_collect as s15
    else:
        from schema15 import overlap_collect as s15

    class OfflineLane(PublicMixin, s15.Lane):
        pass

    if read_map is None:

        def read_map():
            return host.request(dict(cmd="get_map"))

    observer = offline.Student(
        project_student=s15.project_student,
        student_event=s15.student_event,
        read_map=read_map,
        reader=reader,
    )
    return OfflineLane(host).bind_public(observer, **options)


class Paired:
    """Follow an already opened S15 distill_collect.Dual for one episode.

    Dual owns the teacher, private labels, save verification, mode and
    dispatch. Its original observe still performs teacher/student alignment.
    Only the student decision and public views enter this chronology.
    """

    def __init__(self, owner, *, fresh=False, prefix=None, read_map=None, reader=None):
        if "." in __package__:
            from ..schema15 import overlap_collect as s15
        else:
            from schema15 import overlap_collect as s15
        self.owner = owner
        self.frame = owner.env.frame
        if self.frame is None or self.frame.done or (fresh and self.frame.steps):
            raise ValueError("Expected the starting frame of a verified paired episode")
        if read_map is None:

            def read_map():
                return owner.env._host.request(dict(cmd="get_map"))

        self.student = offline.Student(
            project_student=s15.project_student,
            student_event=s15.student_event,
            reader=reader,
            read_map=read_map,
        )
        self.student.reset(fresh=fresh and not combat(self.frame.state), prefix=prefix)
        self.decision = None

    def observe(self):
        if (
            self.frame is None
            or self.frame.done
            or self.decision is not None
            or self.frame is not self.owner.env.frame
        ):
            raise ValueError("Missing or repeated paired observation")
        obs, batch, base = self.owner.observe(self.frame)
        self.decision = self.student.observe(
            self.owner.env, self.frame, prepared=base, mode=base.mode, facts=self.owner.facts
        )
        return obs, batch, self.decision

    def step(self, command):
        if self.decision is None or self.frame is not self.owner.env.frame:
            raise ValueError("Missing or stale paired observation")
        indices = [i for i, b in enumerate(self.decision.base.bindings) if b is command]
        if len(indices) != 1:
            raise ValueError("Expected a current paired command")
        env = self.owner.env
        practice = self.owner.control.practice
        pending = True

        def receive(frame):
            nonlocal pending
            if pending:
                self.student.dispatched(indices[0], command)
                pending = False
            self.student.receive(env, frame)

        def prepare(frame, action):
            receive(frame)
            facts = self.owner.facts
            if frame.state["decision"] == "map_select":
                facts = env.route_facts(facts)
            d = self.student.observe(env, frame, facts=facts, mode=0)
            (index,) = (i for i, binding in enumerate(d.base.bindings) if binding is action)
            return lambda: self.student.dispatched(index, action)

        self.decision = self.frame = None
        with _observe_bridge(env, prepare) if practice.active else nullcontext():
            frame = self.owner.step(command)
            if frame is not env.frame:
                raise ValueError("Mismatched paired result")
            receive(frame)
        self.frame = frame
        return frame
