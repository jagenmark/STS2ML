"""One Schema 14 CPU collection lane. No host starts on import or construction.

Use Collector(env, lane=0, seed=14, vocab=vocab, private_vocab=names,
manifest=training.manifest) with a schema14_env.Lane or a fixture implementing
the same API. The caller owns the environment and closes it. Freeze once per
collection with FrozenBehavior.from_training(path, training), then pass that
same snapshot to each lane's collect(count, behavior). Rows stay contiguous
per lane. Concatenate completed lanes before publishing to the learner.

Only enable capture_private for a verified initial-save source. The raw save
never enters the public encoder. Keep checkpoint() in the private training
streams, alongside the matching learner checkpoint. Call restore(data) on a
fresh collector with the same configuration. Discard a failed partial lane
and restore all streams from the last successful collection boundary.
"""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType

import numpy as np

from schema14_actions import encode_actions
from schema14_env import CardExportFailure, CardNotPlayedFailure, MissingShiv, RoomActionTimeout
from schema14_rows import Decision, Observation
from schema14_native import NativeActor
from schema14_env import MissingPounce
import schema14_private as private
from schema14_public import encode_public
from schema14_tensor import _collate_validated, validate_vocab


def _counter(n):
    return type(n) is int and n >= 0


def _digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _menu_digest(obs):
    """Match both model inputs and execution addresses after an environment restore."""
    return _digest([obs.public["macro"], obs.public["records"], sorted(obs.public["refs"].items()),
                    obs.actions["records"], obs.actions["refs"],
                    [(cmd.kind, cmd.args) for cmd in obs.actions["bindings"]]])


@dataclass(frozen=True)
class FrozenBehavior:
    """Version and public FP32 weights published at a completed training boundary."""

    actor: NativeActor
    version: int
    manifest: str
    vocab_hash: str

    def __post_init__(self):
        if not _counter(self.version) or not isinstance(self.manifest, str) or not self.manifest:
            raise ValueError("Invalid public behavior version or manifest")

    @classmethod
    def from_training(cls, dll, training):
        """Call before starting any concurrent update. Copy no value or optimizer state."""
        weights, version = training.behavior, training.behavior_version
        if not isinstance(weights, dict) or not weights:
            raise ValueError("Missing frozen public behavior state")
        vocab = training.learner.vocab
        if not vocab:
            raise ValueError("Missing frozen public vocabulary")
        template = training.learner.actor
        native = NativeActor(dll, template.trunk, template.policy, behavior=weights)
        if (training.behavior is not weights or training.behavior_version != version
                or getattr(training, "_partial", False)):
            raise RuntimeError("Behavior publication overlaps an incomplete update")
        return cls(native, version, training.manifest, _digest(vocab))


def _sample(logits, rng):
    """One PCG64 draw per legal menu, including forced choices."""
    if getattr(logits, "ndim", 1) == 1 and len(logits) == 1:
        v = float(logits[0])
        if not math.isfinite(v):
            raise ValueError("Expected finite packed logits")
        rng.random()
        return 0, 0.0
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 1 or not z.size or not np.isfinite(z).all():
        raise ValueError("Expected finite packed logits")
    shifted = z - z.max()
    cdf = np.exp(shifted).cumsum()
    total = cdf[-1]
    cdf /= total
    index = int(np.searchsorted(cdf, rng.random(), side="right"))
    return index, float(shifted[index] - math.log(total))


@dataclass(frozen=True)
class Prepared:
    batch: dict
    forced: np.ndarray | None


class Collector:
    """One independent training stream with lazy episode resets and exact rollout cuts."""

    def __init__(self, env, *, lane, seed, vocab, private_vocab=(), manifest, capture_private=False,
                 aux234=False):
        if (not _counter(lane) or not _counter(seed) or type(capture_private) is not bool
                or not isinstance(manifest, str) or not manifest):
            raise ValueError("Invalid lane, seed, capture mode or manifest")
        if type(aux234) is not bool:
            raise ValueError("Invalid auxiliary capture mode")
        self.aux234 = aux234
        self._aux_block = None
        self.practice = None
        self.env = env
        from schema14_macro import MARKER
        self.macro_enabled = MARKER in vocab
        from schema14_sequencing import MARKER as SEQUENCE
        from schema14_curses import MARKER as CURSE
        self.sequence_enabled = SEQUENCE in vocab
        self.curse_enabled = CURSE in vocab
        from schema14_events import MARKER as EVENTS
        self.events_enabled = EVENTS in vocab
        from schema14_calc import MARKER as CALC
        self.calc_enabled = CALC in vocab
        if self.events_enabled:
            from schema14_event_probe import aliases
            self._aliases = aliases(vocab)
            self._offer = vocab[EVENTS]
            self._event_start = 0
            self._event_visit = None
            self._gain = 0.0
        if self.macro_enabled:
            env.macro_enabled = True
        self.lane, self.seed = lane, seed
        self.vocab, self.private_vocab = MappingProxyType(dict(vocab)), tuple(private_vocab)
        self.manifest, self.capture_private = manifest, capture_private
        validate_vocab(self.vocab)
        self._identity = dict(schema=14, format=1, manifest=manifest, seed=seed, lane=lane,
                              capture_private=capture_private, vocab_hash=_digest(dict(self.vocab)),
                              private_hash=_digest(self.private_vocab))
        self._rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(lane,))))
        self._trajectory = self._step = 0
        self._frame = self._record = None
        self._last_version = None
        self._partial = False

    def _reset(self, *, fresh=False):
        if not fresh and self.practice and self.practice.draw():
            return
        replay = getattr(self.practice, "replay_seed", None)
        frame = self.env.reset(replay or f"S14_TRAIN_{self.seed}_{self.lane}_{self._trajectory}")
        if frame.done or frame.steps != 0:
            raise ValueError("Expected a fresh decision after reset")
        save = self.env.initial_save() if self.capture_private else None
        if self.capture_private and not isinstance(save, dict):
            raise ValueError("Missing requested initial private save")
        self._record = private.from_initial_save(
            save, lane=self.lane, trajectory=self._trajectory, vocab=self.private_vocab)
        self._frame = frame

    def _observe(self, encoder=None, actor=None, *, validate_only=False, deferred=False, source_menu=None):
        frame = self._frame
        if frame.done or frame.steps != self._step:
            raise ValueError("Unexpected environment decision position")
        module = encoder.compiled if encoder is not None else None
        project = module.encode_public if module else encode_public
        if encoder is not None and (rc := getattr(self.env, "row_cache", None)):
            public = project(frame.state, pile_record=rc.pile_record, row_cache=rc)
        elif encoder is not None and (lookup := getattr(self.env, "pile_record", None)):
            public = project(frame.state, pile_record=lookup)
        else:
            public = project(frame.state)
        actions = getattr(encoder, "encode_actions", encode_actions)
        menu = actions(frame.state, frame.actions, public)
        if any(a is not b for a, b in zip(menu["bindings"], frame.actions, strict=True)):
            raise ValueError("Action encoder changed a legal binding")
        if self.macro_enabled and public["macro"] and source_menu != "combat-v2":
            menu = self.env.macro_memory.project(frame.state, public, menu)
        if self.sequence_enabled and source_menu != "arch14":
            from schema14_sequence_lane import project as project_sequence
            public, menu = project_sequence(
                self.env, frame.state, public, menu,
                curses=self.curse_enabled and source_menu != "arch15",
                events=self.events_enabled and source_menu != "curse",
                calc=self.calc_enabled and source_menu != "event")
        # A reserved lane may be playing a fresh game after a rejected draw.
        # Read the active episode again for every decision, including bootstrap cuts.
        public["mode"] = int(self.practice is None or self.practice.active is None)
        # Validate even the last cut before returning the rollout. Private inputs
        # are attached only to learner observations and never to the tensor batch.
        if self.events_enabled and frame.state["decision"] == "event_choice" and not validate_only:
            from schema14_event_probe import share
            if encoder is None:
                raise ValueError("Event training requires the packed encoder")
            batch = share(encoder(public, menu), self._aliases, self._offer, self._gain)
            # Do not let compact() reuse the pre-transfer matrix_with_flat cache.
            encoder._last_flat = None
            logits = None if deferred or actor is None else actor.forward(batch)["logits"]
        elif encoder is not None and actor is not None:
            single = getattr(encoder, "training_single", None)
            if single and len(menu["bindings"]) == 1:
                batch, logits = single(actor, encoder, public, menu)
            elif deferred:
                from schema14_packed import Encoder
                if type(encoder) is not Encoder or type(actor) is not NativeActor:
                    raise TypeError("Only validated worker batches may be deferred")
                batch, logits = Encoder.__call__(encoder, public, menu), None
            else:
                batch, logits = actor.encode_and_score(encoder, public, menu)
        else:
            batch = (encoder(public, menu) if encoder is not None
                     else _collate_validated([(public, menu)], self.vocab, validate_only=validate_only))
            logits = actor.forward(batch)["logits"] if actor is not None else None
        obs = Observation(self.lane, self._trajectory, self._step, public, menu,
                          **self._record.inputs(lane=self.lane, trajectory=self._trajectory))
        return obs, batch, logits

    def collect(self, count: int, behavior: FrozenBehavior, *, encoder=None, cancel=None) -> list[Decision]:
        """Run exactly count actions. No extra sample or env.step at a cut."""
        for rows in self.pending_collection(count, behavior, encoder=encoder, cancel=cancel):
            if rows is not None:
                return rows
        raise RuntimeError("Incomplete lane")

    def pending_collection(self, count, behavior, *, encoder=None, cancel=None, deferred=False):
        """Yield once after each dispatch, optionally requesting scores just before sampling."""
        if self._partial:
            raise RuntimeError("Discard the partial lane and restore a clean checkpoint")
        if not _counter(count) or count == 0:
            raise ValueError("Expected a positive decision count")
        if (behavior.manifest != self.manifest or behavior.actor.vocab != len(self.vocab)
                or behavior.vocab_hash != self._identity["vocab_hash"]
                or (self._last_version is not None and behavior.version < self._last_version)):
            raise ValueError("Incompatible or stale public behavior")
        self._partial = True
        if self.events_enabled:
            from schema14_event_probe import transfer_gain
            self._gain = transfer_gain(behavior.version, self._event_start)
        trace = None
        if self.aux234:
            from schema14_aux_labels import Trace
            from schema14_aux_wire import pack_targets
            self._aux_block = None
            trace = Trace()
        self.episodes = []
        rows = []
        if self.practice:
            self.practice.rows = self.practice.rejected = 0
        capture_map = getattr(self.practice, "capture_map", None)
        for i in range(count):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Collection cancelled")
            if self._frame is None:
                if getattr(self, "overlap_restore", False):
                    ticket = self.practice.take()
                    if ticket:
                        host = self.env._host
                        request = self.practice.request(ticket)
                        host._send(request)
                        yield "restore"
                        # Only historical prefix replay can reject the known Shiv error.
                        reply = host._receive(optional_opening=request["cmd"] == "training_restore")
                        del request
                        if reply is None or not self.practice.start(ticket, reply):
                            self.practice.rejected += 1
                    if self._frame is None:
                        self._reset(fresh=True)
                else:
                    self._reset()
            obs, batch, logits = self._observe(encoder, behavior.actor, deferred=deferred)
            flat = getattr(encoder, "_last_flat", None) if encoder is not None else None
            if deferred:
                # The worker may prepare sibling menus. This generator alone owns
                # its draw, private labels, save capture and simulator dispatch.
                logits = yield Prepared(batch, logits)
            if len(logits) != len(obs.actions["bindings"]):
                raise ValueError("Native output changed the menu size")
            # EVENT-06 restart keeps shared inputs and samples the unshifted policy.
            action, logp = _sample(logits, self._rng)
            binding = obs.actions["bindings"][action]
            if capture_map is not None and binding.kind == "select_map_node":
                capture_map(self._frame, binding)
            if trace is not None:
                trace.before(self._frame, self.env, self.practice, self._trajectory, self._step)
            if hasattr(self.env, "pending_step"):
                if getattr(self.env, "_host", None) is not None and hasattr(self.env, "_digest"):
                    transition = self.env.pending_step(binding, _verified_unmodified=True)
                else:
                    transition = self.env.pending_step(binding)
                next(transition)
                yield
                try:
                    frame = next(transition)
                except MissingPounce:
                    if not self.practice or self.practice.active is None:
                        raise
                    frame = self.env.replay_practice_pounce(self._frame, binding, self.practice)
                    print("Verified practice Pounce replay", self.lane, self._trajectory, self._step,
                          flush=True)
                except CardExportFailure:
                    active = self.practice if self.practice and self.practice.active is not None else None
                    frame = self.env.replay_card_export(self._frame, binding, active)
                    print("Verified card export replay", self.lane, self._trajectory, self._step,
                          "practice" if active else "full", flush=True)
                except MissingShiv:
                    active = self.practice if self.practice and self.practice.active is not None else None
                    frame = self.env.replay_shiv(self._frame, binding, active)
                    print("Verified Shiv replay", self.lane, self._trajectory, self._step,
                          "practice" if active else "full", flush=True)
                except CardNotPlayedFailure:
                    active = self.practice if self.practice and self.practice.active is not None else None
                    frame = self.env.replay_card_not_played(self._frame, binding, active)
                    print("Verified card-not-played replay", self.lane, self._trajectory, self._step,
                          "practice" if active else "full", flush=True)
                except RoomActionTimeout:
                    if self.practice and self.practice.active is not None:
                        raise
                    frame = self.env.replay_room_timeout(self._frame, binding)
                    print("Verified room-timeout replay", self.lane, self._trajectory, self._step,
                          "full", flush=True)
                except RuntimeError as exc:
                    mode = "practice" if self.practice and self.practice.active is not None else "full"
                    exc.add_note(f"lane={self.lane} trajectory={self._trajectory} step={self._step} "
                                 f"mode={mode} action={binding.kind} index={action}")
                    raise
                del transition
            else:
                yield
                frame = self.env.step(binding)
            if (frame.steps != self._step + 1 or type(frame.done) is not bool
                    or not math.isfinite(frame.reward)):
                raise ValueError("Invalid environment transition")
            cut = None
            cut_flat = None
            practicing = self.practice and self.practice.active is not None
            if trace is not None:
                trace.raw(frame)
            if self.practice:
                frame = self.practice.transition(self._frame, frame)
            if trace is not None:
                trace.after(frame)
            if frame.done:
                if practicing:
                    self.episodes.append(dict(practice=True, win=frame.won, steps=frame.steps,
                                              step_limit=frame.step_limit, lane=self.lane,
                                              trajectory=self._trajectory, offset=i, reward=frame.reward))
                elif getattr(self.practice, "replay_seed", None):
                    self.episodes.append(dict(seed_replay=True, win=frame.won, steps=frame.steps,
                                              step_limit=frame.step_limit, lane=self.lane,
                                              trajectory=self._trajectory, offset=i, reward=frame.reward))
                elif hasattr(self.env, "terminal_report"):
                    self.episodes.append(dict(self.env.terminal_report(), lane=self.lane,
                                              trajectory=self._trajectory, offset=i))
                self._trajectory += 1
                self._step = 0
                self._frame = self._record = None
            else:
                self._frame = frame
                self._step += 1
                if i + 1 == count:
                    cut, cut_batch, _ = self._observe(encoder)
                    cut_flat = getattr(encoder, "_last_flat", None) if encoder is not None else None
            if encoder is not None:
                from schema14_packed import compact
                obs = compact(obs, batch, flat=flat)
                if cut is not None:
                    cut = compact(cut, cut_batch, flat=cut_flat)
            rows.append(Decision(obs, action, behavior.version, logp, float(frame.reward),
                                 terminal=frame.done, cut_successor=cut))
        if trace is not None:
            self._aux_block = pack_targets(self.lane, behavior.version, rows, trace.finish())
        self._last_version = behavior.version
        self._partial = False
        yield rows

    def take_aux(self):
        """Hand off this collection once, independently of resumable lane state."""
        if self._partial or self._aux_block is None:
            raise RuntimeError("Missing or incomplete auxiliary collection")
        block, self._aux_block = self._aux_block, None
        return block

    def checkpoint(self):
        """Private, JSON-compatible state. Completed games need no terminal save."""
        if self._partial:
            raise RuntimeError("Cannot checkpoint a partial collection")
        active = None
        if self._frame is not None:
            obs, _, _ = self._observe(validate_only=True)
            active = dict(menu=_menu_digest(obs), env=deepcopy(self.env.snapshot()),
                          private=self._record.checkpoint())
        state = dict(**self._identity, trajectory=self._trajectory, step=self._step,
                     last_version=self._last_version, rng=self._rng.bit_generator.state, active=active)
        if self.events_enabled:
            state.update(event_start=self._event_start, event_visit=deepcopy(self._event_visit))
        if self.practice:
            state["practice"] = self.practice.checkpoint()
        return dict(state, sha256=_digest(state))

    def restore(self, data):
        """Verify stream, private record and restored public decision before sampling."""
        if self._partial or self._last_version is not None:
            raise RuntimeError("Restore requires a fresh collector")
        state = deepcopy(data)
        if not isinstance(state, dict):
            raise ValueError("Invalid collector checkpoint")
        expected = state.pop("sha256", None)
        if expected != _digest(state) or any(state.get(k) != v for k, v in self._identity.items()):
            raise ValueError("Incompatible collector checkpoint")
        trajectory, step, version = state["trajectory"], state["step"], state["last_version"]
        active = state["active"]
        if (not _counter(trajectory) or not _counter(step) or (active is None) != (step == 0)
                or (version is None and (trajectory or step))
                or (version is not None and not _counter(version))):
            raise ValueError("Invalid collector counters")
        if self.events_enabled:
            from schema14_event_probe import transfer_gain
            start, visit = state["event_start"], state["event_visit"]
            if (not _counter(start) or start > (version or 0) + 2
                    or (visit is not None and (not isinstance(visit, list) or len(visit) != 4
                        or not all(_counter(v) for v in visit[:3]) or not isinstance(visit[3], str)))):
                raise ValueError("Invalid event schedule")
            self._event_start, self._event_visit = start, visit
            self._gain = transfer_gain(version or 0, start)
        source = state.get("source_menu")
        if "source_menu" in state:
            expected_source = ("event" if self.calc_enabled else "curse" if self.events_enabled
                               else "arch15" if self.curse_enabled else "arch14" if self.sequence_enabled
                               else "combat-v2" if self.macro_enabled else None)
            if active is None or not source or source != expected_source:
                raise ValueError("Unexpected source menu transition")
        self._partial = True
        self._trajectory, self._step, self._last_version = trajectory, step, version
        self._rng.bit_generator.state = state["rng"]
        restored = False
        if "practice" in state:
            if not self.practice:
                raise ValueError("Practice checkpoint requires combat practice")
            restored = self.practice.restore(state["practice"], active and active["env"])
        if active is not None:
            self._record = private.restore(active["private"], lane=self.lane,
                                           trajectory=trajectory, vocab=self.private_vocab)
            if not restored:
                self._frame = self.env.restore(active["env"])
            obs, _, _ = self._observe(validate_only=True, source_menu=source)
            if _menu_digest(obs) != active["menu"]:
                raise ValueError("Restored public menu or bindings differ from checkpoint")
            if source:
                self._observe(validate_only=True)
        self._partial = False
