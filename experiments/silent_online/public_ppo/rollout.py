"""Private rollout adapter. Only owned feature arrays and single-use tickets leave the actor."""

import base64
import hashlib
import json
import os
import sys
import zlib
from copy import deepcopy
from dataclasses import dataclass
from math import comb
from threading import local
from bridge import build
from certified import source
from numeric import candidate
from history import PublicHistory
from public_cache import reuse_public, with_session_globals
from pathlib import Path
import numeric
from settings import OUTPUT as here, PATCH_RUNTIME, act_list_mode, runtime_host

manifest = json.loads((here.parent / "csv44dev-v92-certification/frozen-manifest.json").read_text())
certified_host = Path(manifest["native_host"])

root = next(p.parent for p in certified_host.parents if p.name == "artifacts")
PATCH_ASSEMBLY = "0.1.0+a7b9a9c09622442b9f0cb1a64310a7503b38efa4"
ACT3_BOSS1_CLEARED = "act3_boss1_cleared"
if numeric.SCHEMA >= 12 and not PATCH_RUNTIME:
    raise ValueError("Schema 12 requires PUBLIC_PATCH_RUNTIME to select the v0.114 parity4 host")
if PATCH_RUNTIME:
    if numeric.SCHEMA < 10:
        raise ValueError("The v0.114.0 runtime requires schema 10 or later")
    runtime_manifest = json.loads((PATCH_RUNTIME / "runtime.json").read_text(encoding="utf-8-sig"))
    host = runtime_host(PATCH_RUNTIME, runtime_manifest)
    patch_root = PATCH_RUNTIME / "client"
else:
    host = build()

def require_schema12_observation(host_path):
    fields = ("second_boss_id", "status_count", "is_reviving", "targetable", "schema12_target_index",
              "calculatedhits", "schema12_legacy_repeat", "schema12_enemy_hp_loss",
              "schema12_end_combat_hp", "schema12_final_boss_cleared")
    assembly = host_path.read_bytes()
    missing = [field for field in fields if field.encode("utf-16-le") not in assembly]
    if missing:
        raise ValueError(f"Schema 12 requires the final v0.114 parity4 observation host. "
                         f"{host_path} is missing {', '.join(missing)}")


if numeric.SCHEMA >= 12:
    require_schema12_observation(host)
    os.environ["STS2_OBSERVATION_SCHEMA"] = "12"

sys.path.insert(0, str(source()))

from macro import MacroMemory  # noqa: E402 -- uses the pinned package
import sts2rl.native as native  # noqa: E402 -- the certified source root is selected above

if (
    hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    != "5a8543e3fae4dd4b96f9775504ebf71a2402adbe5bd7994d160b8128619ad3ce"
):
    raise RuntimeError("This adapter requires the digest-pinned November native bridge")


def require_act3_boss1_signal(host_path):
    # Older hosts share the same handshake version. The observation key is a
    # UTF-16LE string literal in the managed host assembly that emits it.
    if ACT3_BOSS1_CLEARED.encode("utf-16-le") not in host_path.read_bytes():
        raise ValueError(f"Headless host {host_path} lacks the Act 3 boss #1 victory signal "
                         f"({ACT3_BOSS1_CLEARED}). Use a runtime with the parity3 boss credit fix.")


def simple_action(kind, fingerprint):
    return native.Action(native.digest([kind, {}])[:20], kind, {}, fingerprint)


def selected_cards(state, indices, fingerprint):
    if state["decision"] == "card_select" and not indices and state.get("can_skip"):
        return simple_action("skip_select", fingerprint)
    return native._selected_cards(state, indices, fingerprint)


def legal_actions(state, fingerprint):
    actions = _native_legal_actions(state, fingerprint)
    if state["decision"] == "rest_site" and state.get("can_leave"):
        if all(action.kind != "leave_room" for action in actions):
            actions.append(simple_action("leave_room", fingerprint))
    if state["decision"] == "card_select" and state["min_select"] > 0 and state.get("can_skip"):
        actions.append(simple_action("skip_select", fingerprint))
    if numeric.SCHEMA >= 12 and state["decision"] == "card_reward":
        kind = "choose_card_reward_alternative"
        for option in state.get("reward_alternatives") or ():
            if option in ("REROLL", "SACRIFICE"):
                args = {"option_id": option}
                actions.append(native.Action(native.digest([kind, args])[:20], kind, args, fingerprint))
    if numeric.SCHEMA == 13 and state["decision"] != "combat_play" and os.getenv("PUBLIC_POTION_CHOICES") == "1":
        from potion_choices import extend_actions
        extend_actions(state, actions, fingerprint, native)
    return actions


def discard_potion(state, index, fingerprint):
    action = native._discard_potion(state, index, fingerprint)
    potion = next(p for p in state["player"]["potions"] if p["index"] == index)
    if not potion.get("can_discard", True):
        raise native.NativeError(f"Potion at index {index} cannot be discarded")
    return action


# The pinned helper hashes only [kind, args]. Rebuild the legal list and
# snapshot bindings every time, including the independent step validation.
_native_legal_actions = with_session_globals(native._legal_actions, digest=reuse_public(native.digest))


class PublicSession(native.NativeSession):
    step = with_session_globals(native.NativeSession.step, _legal_actions=legal_actions,
                                _selected_cards=selected_cards, _discard_potion=discard_potion)

    def _request_observation(self, command):
        state, fingerprint = super()._request_observation(command)
        if numeric.SCHEMA == 13 and state.get("decision") == "game_over" and state.get("victory") is False:
            player = state.get("player") or {}
            # The death reply can precede CombatEnded. The combat marker and
            # terminal 0 HP already establish the exact final fraction. Use
            # the same integer zero that the headless JSON writer emits.
            if (player.get("hp") == 0 and "schema12_enemy_hp_loss" in player
                    and "schema12_end_combat_hp" not in player):
                state = dict(state, player=dict(player, schema12_end_combat_hp=0))
                fingerprint = native.digest(state)
        return state, fingerprint


_canonical_action = reuse_public(native.canonical_json)


class _PileKeys(local):
    """Memoize immutable wire bytes only for JSON values from the private host."""

    def __init__(self, pack):
        cache = {}

        def key(card):
            # MessagePack is only the complete typed cache key. The public
            # ordering is still the exact sorted JSON from numeric.wire.
            try:
                packed = pack(card)
            except (TypeError, OverflowError, ValueError, RecursionError):
                return numeric._repeated_wire(card)
            result = cache.get(packed)
            if result is None:
                result = numeric.wire(card)
                if len(cache) >= 512:
                    cache.clear()
                cache[packed] = result
            return result

        self.key = key


class PrivateSession(PublicSession):
    # The pinned step/reset each call deepcopy only on the returned public observation.
    reset = with_session_globals(native.NativeSession.reset, deepcopy=lambda value: value)
    step = with_session_globals(PublicSession.step, deepcopy=lambda value: value)

    if (sys.version_info[:2] == (3, 14) and numeric.SCHEMA == 13
            and os.getenv("PUBLIC_SCHEMA13_FASTWIRE") == "1"):
        from response_wire import ResponseWire, load_msgspec

        _msgspec = load_msgspec(here.parent / "public-ppo-schema13-wire-deps")
        if _msgspec is not None:
            _pile_keys = _PileKeys(_msgspec.msgpack.encode)
            _wire = ResponseWire(_msgspec, native.digest)
            _read = with_session_globals(native.NativeSession._read, json=_wire)
            _request = with_session_globals(native.NativeSession._request, json=_wire, digest=_wire.digest)

            if os.name == "nt" and os.getenv("PUBLIC_SCHEMA13_DIRECT_PIPE") == "1":
                from response_pipe import BinaryReplies, private_reader

                __init__ = with_session_globals(native.NativeSession.__init__, subprocess=BinaryReplies)
                _read = private_reader(_read, native.NativeError)

            if (PATCH_RUNTIME and runtime_manifest.get("public_row_wire") == 1
                    and os.getenv("PUBLIC_SCHEMA13_ROW_REFS") == "1"):
                from response_wire import RowDecoder, row_request

                if RowDecoder is not None:
                    _plain_request = _request
                    _row_request = None
                    _make_request = staticmethod(row_request)

                    def _request(self, command):
                        if command.get("cmd") != "action":
                            return self._plain_request(command)
                        if self._row_request is None:
                            self._row_request = self._make_request(native, self._wire)
                        return self._row_request(self, command)

    def freeze_fork(self):
        if self.sampled:
            raise native.NativeError("Cannot replay-fork a sampled world without its chance history")
        # NativeSession appends fresh commands and replaces the list on reset/restore.
        return ReplayPrefix(self.specification, self.history, len(self.history), self._observation_digest())


@dataclass(frozen=True)
class ReplayPrefix:
    specification: dict
    commands: list
    length: int
    expected_digest: str

    def materialize(self):
        return dict(specification=deepcopy(self.specification),
                    history=deepcopy(self.commands[:self.length]), expected_digest=self.expected_digest)


def snapshot_memory(game):
    return dict(
        history=game.observed_history.export(),
        macro=game.macro.snapshot(),
        selected=game.selected,
        cursor=game.cursor,
        previous=game.previous_choice,
    )


def snapshot_game(game, *, defer_prefix=False):
    session = game._game
    if (origin := getattr(game, "save_replay_origin", None)) is not None:
        return dict(
            origin, commands=[*origin["commands"], *session.history],
            expected_digest=session._observation_digest(), **snapshot_memory(game),
        )
    if defer_prefix and hasattr(session, "freeze_fork"):
        fork = session.freeze_fork()
    else:
        fork = vars(session.fork())
    memory = snapshot_memory(game)
    return dict(fork=fork, **(deepcopy(memory) if defer_prefix else memory))


MELTED_TURN_RELICS = frozenset({
    "RELIC.LETTER_OPENER", "RELIC.ORNAMENTAL_FAN", "RELIC.KUNAI", "RELIC.SHURIKEN",
    "RELIC.KUSARIGAMA", "RELIC.BRILLIANT_SCARF", "RELIC.POCKETWATCH",
})


def inline_save_text(result):
    text = result.get("save_json")
    if not isinstance(text, str) or not text:
        raise native.NativeError("The host did not return a serialized checkpoint")
    return text


def capture_continue_save(game, path):
    inline = getattr(game._game, "inline_save", False) is True
    try:
        relics = game._state["player"].get("relics")
        request = {"cmd": "write_continue_save"}
        if inline:
            request["inline_save"] = True
        else:
            request["path"] = str(path.resolve())
        if any(r["id"] in MELTED_TURN_RELICS for r in relics or ()):
            request["capture_melted_counters"] = True
            if any(r["id"] == "RELIC.LETTER_OPENER" for r in relics):
                request["capture_letter_opener"] = True  # older clone host
        result = game._game._request(request)
        if result.get("success") is not True:
            raise native.NativeError(result.get("message") or "The host did not write the encounter save")
        # Preserve the existing compressed UTF-8 checkpoint format, including
        # on older hosts that stage the exact same bytes in a temporary file.
        raw = inline_save_text(result).encode("utf-8") if inline else path.read_bytes()
        encoded = base64.b64encode(zlib.compress(raw, level=1)).decode("ascii")
        # A continue save omits relic UI status. Capture the ordered public
        # values at the map, before encounter hooks have a chance to change them.
        if relics is None:
            return encoded
        states = [[r["id"], r["status"]] for r in relics]
        if "melted_counters" in result or "letter_counters" in result:
            counters = result.get("melted_counters", result.get("letter_counters"))
            supported = MELTED_TURN_RELICS if "melted_counters" in result else ("RELIC.LETTER_OPENER",)
            if not isinstance(counters, list) or len(states) != len(counters):
                raise native.NativeError("Encounter map relic count mismatch")
            for entry, counter in zip(states, counters, strict=True):
                if counter is not None:
                    if entry[0] not in supported or type(counter) is not int or not 0 <= counter < 2**31:
                        raise native.NativeError("Invalid melted relic turn counter")
                    entry.append(counter)
        return dict(continue_save=encoded, map_relics=states)
    finally:
        if not inline:
            path.unlink(missing_ok=True)


def snapshot_saved_encounter(game, save, start):
    session = game._game
    # Old boundaries can have a pending map capture containing just the save.
    capture = save if isinstance(save, dict) else dict(continue_save=save)
    return dict(capture, specification=session.specification,
                commands=session.history[start:], expected_digest=session._observation_digest(),
                **deepcopy(snapshot_memory(game)))


def materialize_encounter(candidate):
    if candidate is None or not isinstance(candidate["game"].get("fork"), ReplayPrefix):
        return candidate
    game = candidate["game"]
    return dict(candidate, game=dict(game, fork=game["fork"].materialize()))


def restore_game(game, saved):
    game._pending = None
    session = game._game
    if "continue_save" in saved:
        spec = saved["specification"]
        commands, expected_digest = saved["commands"], saved["expected_digest"]
        macro = saved["macro"]
        memory = PublicHistory(saved["history"])
        selected, cursor, previous = saved["selected"], saved["cursor"], saved["previous"]
        if (not isinstance(spec["seed"], str) or not isinstance(commands, list)
                or not isinstance(macro, dict) or not isinstance(selected, list) or type(cursor) is not int):
            raise TypeError("Malformed encounter save snapshot")
        if (spec.get("act_list", "default") != session.act_list
                or spec.get("ascension", 10) != session.identity["ascension"]):
            raise native.NativeError("Encounter save does not match the session act list or ascension")
        try:
            save_json = zlib.decompress(base64.b64decode(saved["continue_save"], validate=True)).decode("utf-8-sig")
        except (TypeError, ValueError, zlib.error) as error:
            raise native.NativeError("Invalid compressed encounter save") from error
        request = dict(cmd="save_restore", load=dict(cmd="load_save", json=save_json),
                       prefix=commands, act_list=session.act_list)
        if "map_relics" in saved:
            request["map_relics"] = saved["map_relics"]
        state, fingerprint = session._request_observation(request)
        if fingerprint != expected_digest:
            raise native.NativeError(
                f"Encounter save restore diverged from the recorded observation "
                f"expected_digest={expected_digest} actual_digest={fingerprint}"
            )
        restored_macro = MacroMemory(state)
        restored_macro.restore(macro)
        session._install_observation(state, fingerprint)
        session.specification, session.history, session.sampled = spec, [], False
        game._state = state
        game.save_replay_origin = dict(continue_save=saved["continue_save"], specification=spec, commands=commands)
        if "map_relics" in saved:
            game.save_replay_origin["map_relics"] = saved["map_relics"]
        game.observed_history, game.macro = memory, restored_macro
        game.selected, game.cursor, game.previous_choice = selected, cursor, previous
        return
    game._state = session.restore(native.ReplayFork(**saved["fork"]))
    game.save_replay_origin = None
    game.observed_history = PublicHistory(saved["history"])
    game.macro = MacroMemory(game._state)
    game.macro.restore(saved["macro"])
    game.selected = saved["selected"]
    game.cursor = saved["cursor"]
    game.previous_choice = saved["previous"]


def direct_smith_enabled():
    mode = os.getenv("PUBLIC_DIRECT_SMITH", "0")
    if mode not in ("0", "1") or (mode == "1" and numeric.SCHEMA != 13):
        raise ValueError("PUBLIC_DIRECT_SMITH requires 0 or 1 and Schema 13 when enabled")
    return mode == "1"


def immediately_reopened(history):
    """Only an uninterrupted option, back, same option sequence. No per-camp limit."""
    if len(history) < 3:
        return False
    first, cancel, current = history[-3:]
    return (first.get("action") == current.get("action") == "choose_option"
            and cancel.get("action") == "skip_select"
            and first.get("args") == current.get("args"))


def committed_upgrade(state, previous, actions):
    """Keep the original rest menu. Commit only after selecting the host's SMITH option."""
    if (state["decision"] != "card_select" or state.get("in_combat")
            or (state.get("context") or {}).get("room_type") != "RestSite"
            or (state.get("card_selection") or {}).get("kind") != "smith"
            or state.get("min_select") != 1 or state.get("max_select") != 1
            or not previous or previous[0] != "choose_option"
            or previous[2].get("option", {}).get("option_id") != "SMITH"
            or not any(a.kind == "select_cards" for a in actions)):
        return actions
    return [a for a in actions if a.kind != "skip_select"]


def committed_removal(state, previous, actions):
    """Keep the original shop menu. Commit only to the explicitly selected service."""
    if (state["decision"] != "card_select" or state.get("in_combat")
            or (state.get("context") or {}).get("room_type") != "Shop"
            or (state.get("card_selection") or {}).get("kind") != "remove"
            or state.get("min_select") != 1 or state.get("max_select") != 1
            or not previous or previous[0] != "remove_card"
            or not any(a.kind == "select_cards" for a in actions)):
        return actions
    return [a for a in actions if a.kind != "skip_select"]


@dataclass(frozen=True)
class SmithChoice:
    """One policy choice, backed by two independently validated host commands."""
    option: object
    deck_index: int
    kind = "choose_option"

    @property
    def args(self):
        return dict(self.option.args, deck_index=self.deck_index)


def smith_targets(state):
    # The host publishes after_upgrade for upgradable cards, including repeat upgrades.
    return [dict(card, index=i) for i, card in enumerate(state["player"]["deck"])
            if card.get("after_upgrade") is not None]


def direct_rest_menu(view, legal):
    choices = []
    for action in legal:
        if (action.kind == "choose_option"
                and numeric.indexed(view["options"], action.args["option_index"])["option_id"] == "SMITH"):
            cards = smith_targets(view)
            if not cards:
                raise native.NativeError("Enabled SMITH without public upgrade targets")
            view["cards"] = cards
            choices.extend(SmithChoice(action, c["index"]) for c in cards)
        else:
            choices.append(action)
    return choices


class Rollout:
    bound_prior = None
    direct_smith = False
    poison_mask = False
    poison_filtered = 0
    save_replay_origin = None

    def __init__(self, path, reference=False, host_path=host, *, act_list=None, process_host=None):
        self.direct_smith = direct_smith_enabled()
        resolved_host = Path(host_path).resolve()
        if numeric.SCHEMA >= 12 and resolved_host != host:
            require_schema12_observation(resolved_host)
        patched = PATCH_RUNTIME is not None and resolved_host == host
        asset_root = (patch_root if patched else
                      here / "map-assets" if os.getenv("STS2_EXPERIMENT_MAP") == "1" else root)
        self._game = (PublicSession if reference else PrivateSession)(
            asset_root, path, host_path=process_host or host_path, act_list=act_list_mode(act_list)
        )
        if patched:
            self._game.identity["assembly_version"] = PATCH_ASSEMBLY
            self._game.inline_save = runtime_manifest.get("inline_save") == 1
        self._game.trace.close()
        self._game.trace = None
        self._pending = None
        self._state = None
        self._encode = (
            numeric.encode_fields if reference and host_path == certified_host else numeric.encode
        )
        self.selected = []
        self.cursor = 0
        self.previous_choice = None
        self.observed_history = PublicHistory()

    def reset(self, seed):
        self._pending = None
        self.save_replay_origin = None
        self.selected = []
        self.cursor = 0
        self.previous_choice = None
        self.observed_history = PublicHistory()
        self._state = self._game.reset(seed)
        self.macro = MacroMemory(self._state)

    def features(self, *, include_teacher=True, share_history=False, schema10_pair=False, native_menu=False,
                 combat_cache=None):
        g = self._game
        if self._state is None or g.closed:
            raise ValueError("A live reset observation is required")
        legal = legal_view(g, self._state, self.selected, self.cursor)
        if self.phase == "card_select" and numeric.SCHEMA == 13 and not native_menu:
            if "commit_smith" in numeric.ACTIVE or ("retry_smith" in numeric.ACTIVE and immediately_reopened(g.history)):
                legal = committed_upgrade(self._state, self.previous_choice, legal)
            if "commit_removal" in numeric.ACTIVE:
                legal = committed_removal(self._state, self.previous_choice, legal)
        if self.phase == "shop":
            legal = [
                a for a in legal if self.macro.purchases.corrected_view(self._state, a) is None
            ]
        if self.poison_mask and self.phase in ("card_reward", "shop"):
            from poison_mask import filter_acquisitions
            filtered = filter_acquisitions(self._state, legal)
            self._poison_removed = len(legal) - len(filtered)
            legal = filtered
        view = self._state
        if self.phase == "map_select":
            view = dict(view)
            if numeric.SCHEMA >= 10:
                layout = self.public_map_layout()
                view["map_rows"], view["map_boss"] = layout["rows"], layout["boss"]
            else:
                view["map_rows"] = g.public_map()
        keys = getattr(g, "_pile_keys", None)
        self._public_input = numeric.public_board(view, pile_key=keys.key if keys else None)
        view = dict(self._public_input)
        inherited_view = self._public_input
        if numeric.SCHEMA >= 12:
            from schema12_features import live_enemy_view

            inherited_view = live_enemy_view(inherited_view)
        view["macro_context"] = self.macro.inputs()
        if numeric.SCHEMA >= 8:
            view["macro_context"]["public_odds"] = self.macro.odds.inputs(inherited_view)
            if numeric.SCHEMA >= 12 and self.phase == "map_select":
                view["macro_context"]["_schema12_public_odds"] = self.macro.odds.inputs(inherited_view, schema=12)
        view["observed_history"] = (self.observed_history if numeric.SCHEMA >= 8 else self.observed_history.export())
        if (combat_cache is not None and numeric.SCHEMA == 13 and self.phase == "combat_play"
                and self._encode is numeric.encode and self.bound_prior is None
                and not (include_teacher or share_history or native_menu or schema10_pair)):
            row = combat_cache.encode(view, inherited_view, legal, self._encode)
            if row is not None:
                token = object()
                self._pending = (token, legal)
                return token, row
        from root_signals import root_signals

        view["root_signals"] = root_signals(inherited_view)
        if self.phase == "card_select":
            view["previous_choice"] = self.previous_choice
            if isinstance(legal[0], SubsetStep):
                view["subset_progress"] = dict(selected=self.selected, cursor=self.cursor)
        direct = self.direct_smith and self.phase == "rest_site" and not native_menu
        if direct:
            legal = direct_rest_menu(view, legal)
        token = object()
        self._pending = (token, legal)
        row = self._encode(
            view, legal, include_teacher=include_teacher, share_history=share_history, canonical=True
        )
        if self.bound_prior is not None:
            from prior_withdrawal import apply
            apply(row[2], legal, self.bound_prior)
        if direct:
            # Expanding SMITH must not penalize later cards or relic actions by position.
            row[2].fill(0)
        if numeric.SCHEMA == 13 and self.phase != "combat_play" and os.getenv("PUBLIC_MAP_CONTEXT") == "1":
            from map_context import relevant, augment
            if relevant(view):
                row = augment(row, view, legal, layout if self.phase == "map_select" else self.public_map_layout())
        if schema10_pair:
            if numeric.SCHEMA != 11:
                raise ValueError("Paired encoding requires schema 11")
            return token, row, self._encode(schema10_view(view), legal, canonical=True, schema=10)
        return token, row

    def public_map_layout(self):
        layout = self._game._request({"cmd": "get_map"})
        if layout.get("type") != "map" or layout.get("context") != self._state.get("context"):
            raise native.NativeError("Map response does not match the current decision")
        return layout

    def step(self, ticket, index):
        if self._pending is None or ticket is not self._pending[0]:
            raise ValueError("Expired observation")
        if not 0 <= index < len(self._pending[1]):
            raise ValueError("Invalid candidate")
        action = self._pending[1][index]
        if self.poison_mask and self.phase in ("card_reward", "shop"):
            self.poison_filtered += self._poison_removed
        self._pending = None
        if isinstance(action, SmithChoice):
            return self._smith(action)
        if isinstance(action, SubsetStep):
            if action.kind == "include_card":
                self.selected.append(action.args["card_index"])
            self.cursor += 1
            if self.cursor < len(self._state["cards"]):
                return native.canonical_json(
                    [action.kind, action.args]
                ), self._game._observation_digest()
            action = selected_cards(
                self._state, self.selected, self._game._observation_digest()
            )
        return self.dispatch(action)

    def _smith(self, choice):
        targets = smith_targets(self._state)
        first, _ = self.dispatch(choice.option)
        prompt = self._state
        cards = prompt.get("cards") or ()
        # Deck indices and the host's filtered selection indices need not match.
        # Check the whole ordered list before touching any card, including duplicates.
        if (self.phase != "card_select" or (prompt.get("card_selection") or {}).get("kind") != "smith"
                or prompt.get("min_select") != 1 or prompt.get("max_select") != 1
                or len(cards) != len(targets)
                or any((a["id"], a["upgrades"]) != (b["id"], b["upgrades"])
                       for a, b in zip(targets, cards))):
            raise native.NativeError("SMITH prompt differs from public upgrade targets")
        index = next(card["index"] for target, card in zip(targets, cards)
                     if target["index"] == choice.deck_index)
        self._public_input = numeric.public_board(prompt)
        second, digest = self.dispatch(selected_cards(prompt, [index], self._game._observation_digest()))
        return native.canonical_json([json.loads(first), json.loads(second)]), digest

    def dispatch(self, action):
        self._pending = None
        self.cursor = 0
        self.selected = []
        wire = getattr(self._game, "_wire", None)
        document = candidate(self._public_input, action)
        self.previous_choice = wire.choice(document) if wire is not None else json.loads(document)
        if numeric.SCHEMA >= 11 and action.kind == "choose_option" and "event_id" in self._public_input:
            self.previous_choice[2]["event_id"] = self._public_input["event_id"]
        self._state = self._game.step(action)
        command = action.command()
        canonical = _canonical_action(command) if wire is not None else native.canonical_json(command)
        self.observed_history.observe(self._public_input, command)
        self.macro.observe(self._public_input, action, self._state)
        return canonical, self._game._observation_digest()

    def progress(self):
        state = self._state
        ctx = state.get("context") or {}
        return (
            ctx.get("act"),
            ctx.get("floor"),
            ctx.get("room_type"),
            state.get("victory"),
            state.get("abandoned", False),
        )

    @property
    def act_name(self):
        state = self._state
        return (state.get("context") or {}).get("act_name") or state.get("act_name")

    @property
    def act3_boss1_cleared(self):
        return self._state.get(ACT3_BOSS1_CLEARED, False)

    @property
    def phase(self):
        return self._state["decision"]

    def close(self):
        self._pending = None
        self._state = None
        self._game.close()


@dataclass(frozen=True)
class SubsetStep:
    kind: str
    args: dict


def schema10_view(state):
    if state["decision"] != "card_select":
        return state
    added_fields = {"upgrades", "max_upgrades", "costs_x", "star_cost", "stars_x",
                    "exhaust_on_next_play", "retain_this_turn", "sly_this_turn",
                    "enchantment_state", "affliction_state"}
    projected = dict(state, cards=[{k: v for k, v in card.items() if k not in added_fields}
                                   for card in state["cards"]])
    projected.pop("card_selection", None)
    return projected


def legal_view(session, state, selected, cursor):
    fingerprint = session._observation_digest()
    if state["decision"] == "card_select":
        cards = state["cards"]
        lo, hi = state["min_select"], min(len(cards), state["max_select"])
        if sum(comb(len(cards), k) for k in range(lo, hi + 1)) > 1024:
            card = cards[cursor]["index"]
            left = len(cards) - cursor - 1
            choices = []
            if len(selected) + left >= lo:
                choices.append(SubsetStep("omit_card", dict(card_index=card)))
            if len(selected) < hi:
                choices.append(SubsetStep("include_card", dict(card_index=card)))
            if cursor == 0 and lo > 0 and state.get("can_skip"):
                choices.append(simple_action("skip_select", fingerprint))
            return choices
    actions = legal_actions(state, fingerprint)
    if state["decision"] == "shop":
        has_free_slot = -1 in state["player"].get("potion_slots", ())
        for potion in state["player"]["potions"]:
            idx = potion["index"]
            if not has_free_slot and potion.get("can_discard", True):
                actions.append(discard_potion(state, idx, fingerprint))
            if potion["can_use"]:
                actions.append(native._use_shop_potion(state, idx, fingerprint))
    return actions
