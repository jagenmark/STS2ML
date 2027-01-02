"""One isolated Schema 14 lane for fresh Silent A10 episodes on fast18b.

Nothing starts on import. Supply Lane(host) for an offline fixture or explicitly
open Lane.fast18b(folder) in a released simulator window. Always call close().
The injected host implements reset(seed), step(command_dict), request(payload)
and close(). Encode Frame.state and Frame.actions together, then pass the exact
selected object to step. The frame reports the reward of the incoming step.
There is no automatic reset, private capture, learner import or practice replay.

Snapshots are PRIVATE. Restore by replaying the recorded choices on a fresh
seeded reset, checking the entire public trajectory including menu order. This
reference favors verification over fast resume. The private training record
must be restored by its owner, never recaptured at a restored boundary.
"""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import importlib.util
from functools import lru_cache
import sysconfig
import json
from math import comb, isfinite
import os
from pathlib import Path
import queue
import re
import subprocess
import tempfile
import threading

from schema14_actions import visit_actions
from schema14_rowcache import _RowCache


_RUNTIME = Path(__file__).resolve().parents[3] / "artifacts/public-ppo-schema13-v114-fast18b"
_DLL = "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
_HOST_SHA = "ef0c04f65c3b5217bf8f48d54ea1cef7a4e33ff5bcd7dd9ba0f43f66b6e7f774"
_COMBAT_RUNTIME = _RUNTIME.parent / "schema14-combat-v2"
_COMBAT_SHA = "2dd4efaaea1324d2a92e3e672703eab704f11373c5f37fa2b54f1a2d4ae1a0c8"
_IDENTITY = dict(character="SILENT", ascension=10,
                 assembly_version="0.1.0+a7b9a9c09622442b9f0cb1a64310a7503b38efa4")
_MAX_STEPS = 3000
_LEGACY_SNAPSHOT = "s14-fast18b-seeded-a10-v1"
_SNAPSHOT = "s14-fast18b-seeded-a10-v2"


def _snapshot_version(snapshot):
    """Validate both fresh-game and active-practice replay contracts."""
    if (not isinstance(snapshot, dict) or set(snapshot) != {"version", "seed", "choices", "digest"}
            or snapshot["version"] not in (_LEGACY_SNAPSHOT, _SNAPSHOT) or not isinstance(snapshot["choices"], list)
            or len(snapshot["choices"]) > _MAX_STEPS):
        raise ValueError("Invalid lane snapshot")
    return snapshot["version"]


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _launch(folder, *, combat_v2=False, desktop=False):
    """Check the pinned host and construct a child-only environment."""
    runtime, expected = (_COMBAT_RUNTIME, _COMBAT_SHA) if combat_v2 else (_RUNTIME, _HOST_SHA)
    dll = runtime / _DLL
    manifest = json.loads((runtime / "runtime.json").read_text(encoding="utf-8-sig"))
    if (manifest["patch"] != "v0.114.0" or manifest["inline_save"] != 1
            or manifest.get("schema14_combat", 0) != int(combat_v2)
            or manifest["files"][_DLL] != expected
            or hashlib.sha256(dll.read_bytes()).hexdigest() != expected):
        raise ValueError("Expected the pinned fast18b training host")
    client = runtime / "client/artifacts"
    dotnet = client / "tools/dotnet"
    game = client / "upstreams/sts2-cli"
    executable = dotnet / "dotnet.exe"
    if not executable.is_file() or not (game / "lib").is_dir():
        raise FileNotFoundError("Incomplete fast18b client")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("STS2_", "PUBLIC_"))}
    env.update(DOTNET_ROOT=str(dotnet), DOTNET_TieredCompilation="0", DOTNET_CLI_TELEMETRY_OPTOUT="1",
               STS2_LIB=str(game / "lib"), STS2_GAME_DIR=str(game), STS2_TRAINING="1",
               STS2_OBSERVATION_SCHEMA="12", APPDATA=str(folder), LOCALAPPDATA=str(folder))
    if desktop:
        env["DOTNET_GCConserveMemory"] = "9"
    return [str(executable), str(dll)], env


def _codec():
    from response_wire import load_msgspec
    return load_msgspec(_RUNTIME.parent / "schema14-wire-py311")


@lru_cache(maxsize=1)
def _extension():
    source = Path(__file__).with_name("_response_canonical_v2.pyx").read_bytes()
    name = "_schema14_response_v2_" + hashlib.sha256(source).hexdigest()[:16]
    path = _RUNTIME.parent / "schema14-wire-py311" / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _writer():
    module = _extension()
    return module.Encoder if module else None


class MissingShiv(RuntimeError):
    """The host could not bind a played card to a combat database entry."""

    def __init__(self, message, card_id="CARD.SHIV"):
        super().__init__(message)
        self.card_id = card_id


class CardExportFailure(RuntimeError):
    """Pinned combat-v2 failed while exporting the post-action hand or pile."""


class CardNotPlayedFailure(RuntimeError):
    """Pinned combat-v2 left a legal played card untouched in hand."""


class RoomActionTimeout(RuntimeError):
    """Pinned combat-v2 timed out during a choose_option room transition."""


_HAND_ERROR = ("Action 'play_card' failed: InvalidOperationException: "
               "Collection was modified; enumeration operation may not execute.")
_HAND_STACK = (
    'at System.Collections.Generic.List`1.Enumerator.MoveNext()',
    'at System.Linq.Enumerable.SelectIterator[TSource,TResult](IEnumerable`1 source, Func`3 selector)+MoveNext()',
    'at System.Collections.Generic.List`1..ctor(IEnumerable`1 collection)',
    'at System.Linq.Enumerable.ToList[TSource](IEnumerable`1 source)',
    'at Sts2Headless.RunSimulator.CombatPlayState(Player player) in /_/schema14-combat/src/Sts2Headless/RunSimulator.cs:line 2090',
    'at Sts2Headless.RunSimulator.DetectDecisionPoint() in /_/schema14-combat/src/Sts2Headless/RunSimulator.cs:line 1963',
    'at Sts2Headless.RunSimulator.DoPlayCard(Player player, Dictionary`2 args) in /_/schema14-combat/src/Sts2Headless/RunSimulator.cs:line 1101',
    'at Sts2Headless.RunSimulator.ExecuteAction(String action, Dictionary`2 args) in /_/schema14-combat/src/Sts2Headless/RunSimulator.cs:line 993',
)


_PILE_ERROR = "Action 'play_card' failed: NullReferenceException: Object reference not set to an instance of an object."
_PILE_STACK = (
    'at Sts2Headless.RunSimulator.<PublicPile>b__14_0(CardModel card) in /_/schema14-combat/src/Sts2Headless/ObservationExport.cs:line 188',
    'at System.Linq.Enumerable.ListSelectIterator`2.Fill(ReadOnlySpan`1 source, Span`1 destination, Func`2 func)',
    'at System.Linq.Enumerable.ListSelectIterator`2.ToList()',
    'at Sts2Headless.RunSimulator.PublicPile(IEnumerable`1 cards) in /_/schema14-combat/src/Sts2Headless/ObservationExport.cs:line 186',
    'at Sts2Headless.RunSimulator.CombatPlayState(Player player) in /_/schema14-combat/src/Sts2Headless/RunSimulator.cs:line 2324',
) + _HAND_STACK[5:]
_EXPORT_STACKS = {_HAND_ERROR: _HAND_STACK, _PILE_ERROR: _PILE_STACK}


_MISSING_SHIV = re.compile(
    r"Action 'play_card' failed: InvalidOperationException: "
    r"Card CARD\.SHIV \([0-9]+\) could not be found in combat ID database!")
_MISSING_COMBAT_ID = re.compile(
    r"Action 'play_card' failed: InvalidOperationException: "
    r"Card (CARD\.[A-Z0-9_]+) \([0-9]+\) could not be found in combat ID database!")
_MISSING_COMBAT_ID_STACK = (
    "at MegaCrit.Sts2.Core.GameActions.Multiplayer.NetCombatCardDb.GetCardId(CardModel card)",
    "at MegaCrit.Sts2.Core.Entities.Multiplayer.NetCombatCard.FromModel(CardModel card)",
    "at MegaCrit.Sts2.Core.GameActions.PlayCardAction..ctor(CardModel cardModel, Creature target)",
    "at Sts2Headless.RunSimulator.DoPlayCard(Player player, Dictionary`2 args)",
    "at Sts2Headless.RunSimulator.ExecuteAction(String action, Dictionary`2 args)",
)
_CARD_NOT_PLAYED = re.compile(
    r"Card could not be played \(still in hand after action\): "
    r"[A-Za-z0-9_]+ \[CARD\.[A-Z0-9_]+\]")
_ROOM_TIMEOUT_ERROR = (
    "Action 'choose_option' failed: TimeoutException: "
    "Room action did not finish or reach a selection within 3 seconds")
_MAP_TIMEOUT_ERROR = (
    "Action 'select_map_node' failed: TimeoutException: "
    "Room action did not finish or reach a selection within 3 seconds")
_ROOM_TIMEOUT_STACK = (
    "at Sts2Headless.RunSimulator.FinishPromptTask(Task& pending, Boolean stopAtSelection)",
    "at Sts2Headless.RunSimulator.DetectDecisionPoint()",
    "at Sts2Headless.RunSimulator.DoChooseOption(Player player, Dictionary`2 args)",
    "at Sts2Headless.RunSimulator.ExecuteAction(String action, Dictionary`2 args)",
)
_MAP_TIMEOUT_STACK = (
    "at Sts2Headless.RunSimulator.FinishPromptTask(Task& pending, Boolean stopAtSelection)",
    "at Sts2Headless.RunSimulator.DetectDecisionPoint()",
    "at Sts2Headless.RunSimulator.EnterRoomWithPrompts(Player player, Func`1 enter)",
    "at Sts2Headless.RunSimulator.DoMapSelect(Player player, Dictionary`2 args)",
    "at Sts2Headless.RunSimulator.ExecuteAction(String action, Dictionary`2 args)",
)
_MAP_PENDING_TIMEOUT_STACK = (
    "at Sts2Headless.RunSimulator.FinishPromptTask(Task& pending, Boolean stopAtSelection)",
    "at Sts2Headless.RunSimulator.PendingSelectionState(Player player)",
    "at Sts2Headless.RunSimulator.DetectDecisionPoint()",
    "at Sts2Headless.RunSimulator.EnterRoomWithPrompts(Player player, Func`1 enter)",
    "at Sts2Headless.RunSimulator.DoMapSelect(Player player, Dictionary`2 args)",
    "at Sts2Headless.RunSimulator.ExecuteAction(String action, Dictionary`2 args)",
)
_ROOM_TIMEOUT_STACKS = {
    _ROOM_TIMEOUT_ERROR: (_ROOM_TIMEOUT_STACK,),
    _MAP_TIMEOUT_ERROR: (_MAP_TIMEOUT_STACK, _MAP_PENDING_TIMEOUT_STACK),
}


class _Fast18b:
    """One private process, pipe and optional public-row dictionary per simulator."""

    def __init__(self, folder, *, fast=True, combat_v2=False, save_bundle=None, audit=False, desktop=False):
        helper = None
        if save_bundle is not None:
            if not combat_v2 or not fast:
                raise ValueError("The private practice adapter requires combat v2")
            from schema14_save_bundle import verify
            helper = verify(save_bundle)
        elif audit:
            raise ValueError("Private audit requires the isolated practice adapter")
        from response_wire import ResponseWire
        codec = _codec() if fast else None
        writer = _writer() if fast else None
        self.writer = writer() if writer is not None else None
        self._wire = ResponseWire(codec, None) if codec else None
        cache_type = _RowCache
        if codec and os.getenv("STS2_S14_GROUP_CACHE") == "1":
            from schema14_workers import overlap_extension
            cache_type = overlap_extension()._RowCache
        self._rows = cache_type(self.writer) if codec else None
        self._encode = codec.json.encode if codec else _canonical
        self._pending = None
        launcher = subprocess
        if fast and os.name == "nt":
            from response_pipe import BinaryReplies, ResponsePipe
            launcher = BinaryReplies
        parent = Path(folder).resolve()
        self._options = dict(fast=fast, combat_v2=combat_v2, save_bundle=save_bundle, audit=audit, desktop=desktop)
        parent.mkdir(parents=True, exist_ok=True)
        self.folder = Path(tempfile.mkdtemp(prefix="s14-lane-", dir=parent))
        argv, env = _launch(self.folder, combat_v2=combat_v2, desktop=desktop)
        if helper is not None:
            argv = [argv[0], str(helper)] + (["--audit"] if audit else [])
        if fast:
            env["DOTNET_ReadyToRun"] = "0"
        self._lines = queue.Queue()
        with (self.folder / "engine.log").open("wb") as errors:
            self._proc = launcher.Popen(
                argv, cwd=self.folder, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=errors, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._reader = None
        try:
            if launcher is subprocess or not isinstance(self._proc.stdout, ResponsePipe):
                self._reader = threading.Thread(target=self._pump, daemon=True)
                self._reader.start()
            if self._read().get("type") != "ready":
                raise RuntimeError("Missing fast18b handshake")
        except BaseException:
            self.close()
            raise

    def _pump(self):
        try:
            for line in self._proc.stdout:
                if line.startswith(b"{"):
                    self._lines.put(line)
        finally:
            self._lines.put(None)

    def _read(self):
        try:
            line = (self._lines.get(timeout=30) if self._reader is not None
                    else self._proc.stdout.readline(30))
        except queue.Empty:
            raise TimeoutError("fast18b RPC timed out") from None
        if line is None:
            raise RuntimeError("fast18b closed stdout")
        return self._wire.choice(line) if self._wire else json.loads(line)

    def _send(self, payload):
        if self._pending is not None:
            raise RuntimeError("Only one fast18b command may be pending")
        try:
            self._pending = self._rows is not None and payload.get("cmd") == "action"
            self._pending_action = payload.get("action") if self._pending else None
            if self._pending:
                payload = dict(payload, _public_rows_v1=True)
            self._proc.stdin.write(self._encode(payload) + b"\n")
            self._proc.stdin.flush()
        except BaseException:
            self.close()
            raise

    def _receive(self, *, optional_opening=False):
        if self._pending is None:
            raise RuntimeError("No outstanding fast18b request")
        try:
            result = self._read()
            # Only a newly drawn practice prefix may fail like a mismatched menu.
            # A complete error reply leaves the pipe ready for a fresh seeded reset.
            if result.get("type") == "error" and _MISSING_SHIV.fullmatch(result.get("message", "")):
                if optional_opening and self._pending is False:
                    self._pending = None
                    self._pending_action = None
                    return None
                if (self._pending is True and getattr(self, "_pending_action", None) in (None, "play_card")
                        and result.get("runtime_identity") == _IDENTITY):
                    raise MissingShiv(result["message"], card_id="CARD.SHIV")
            if (self._pending is True and result.get("type") == "error"
                    and getattr(self, "_pending_action", None) == "play_card"
                    and isinstance(result.get("message"), str)
                    and result.get("runtime_identity") == _IDENTITY):
                match = _MISSING_COMBAT_ID.fullmatch(result["message"])
                trace = result.get("stack_trace")
                if (match and isinstance(trace, str)
                        and tuple(line.strip() for line in trace.splitlines()) == _MISSING_COMBAT_ID_STACK):
                    raise MissingShiv(f"{result['message']} [host stack: {trace!r}]", card_id=match.group(1))
            if result.get("type") in ("error", "save_error"):
                message = result.get("message", "fast18b command failed")
                trace = result.get("stack_trace")
                if result.get("error_code") == "combat_turn_timeout":
                    # Preserve phase diagnostics before the temporary host is removed.
                    fields = {k: result.get(k) for k in (
                        "round", "player_phase", "combat_in_progress", "action_executor_running")}
                    player = result.get("player")
                    if isinstance(player, dict):
                        fields["hp"] = player.get("hp")
                    message = f"{message} [combat_turn_timeout {fields!r}]"
                if (self._pending is True and result["type"] == "error" and isinstance(message, str)
                        and message in _EXPORT_STACKS
                        and result.get("runtime_identity") == _IDENTITY and isinstance(trace, str)
                        and tuple(line.strip() for line in trace.splitlines()) == _EXPORT_STACKS[message]):
                    raise CardExportFailure(f"{message} [host stack: {trace!r}]")
                if (self._pending is True and result["type"] == "error" and isinstance(message, str)
                        and _CARD_NOT_PLAYED.fullmatch(message)
                        and result.get("runtime_identity") == _IDENTITY):
                    raise CardNotPlayedFailure(message)
                if (self._pending is True and result["type"] == "error"
                        and isinstance(message, str) and message in _ROOM_TIMEOUT_STACKS
                        and result.get("runtime_identity") == _IDENTITY and isinstance(trace, str)
                        and tuple(line.strip() for line in trace.splitlines()) in _ROOM_TIMEOUT_STACKS[message]):
                    raise RoomActionTimeout(f"{message} [host stack: {trace!r}]")
                if isinstance(trace, str) and trace:
                    # Keep the watcher's terminal failure on one line.
                    message = f"{message} [host stack: {trace!r}]"
                raise RuntimeError(message)
            if result.get("runtime_identity") != _IDENTITY:
                raise RuntimeError("Unexpected fast18b identity")
            if self._pending:
                self._rows.consume(result)
            self._pending = None
            self._pending_action = None
            return result
        except BaseException:
            self.close()
            raise

    def request(self, payload):
        self._send(payload)
        return self._receive()

    def reset(self, seed):
        result = self.request(dict(cmd="training_restore", seed=seed, ascension=10,
                                   act_list="seeded", history=[]))
        if result.get("act_list") != "seeded":
            raise RuntimeError("Seeded act list not confirmed")
        return result

    def step(self, command):
        return self.request(command)

    def close(self):
        proc = self._proc
        if proc.stdin.closed:
            return
        try:
            proc.stdin.close()  # EOF exits the headless command loop.
        except BrokenPipeError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        if self._reader is not None and self._reader.ident is not None:
            self._reader.join(timeout=2)
        proc.stdout.close()


@dataclass(frozen=True)
class Action:
    """A policy choice. Lane combines include/omit choices before host dispatch."""

    kind: str
    args: dict

    def command(self):
        return dict(cmd="action", action=self.kind, args=self.args.copy())


@dataclass(frozen=True)
class Frame:
    state: dict
    actions: tuple[Action, ...]
    reward: float
    done: bool
    won: bool
    step_limit: bool
    steps: int


def _argument_key(value):
    """Match sorted JSON equality without conflating bool, integer, float or signed zero."""
    if type(value) is dict:
        if not all(type(k) is str for k in value):
            raise ValueError("Command fields must be strings")
        return dict, tuple(sorted((k, _argument_key(v)) for k, v in value.items()))
    if type(value) in (tuple, list):
        return list, tuple(_argument_key(v) for v in value)
    if type(value) is float and isfinite(value):
        return float, value.hex()
    if type(value) in (bool, str, int) or value is None:
        return type(value), value
    raise ValueError("Invalid command argument")


def legal_actions(state, *, smith=False, paid=()):
    """Match the live menu, including campfire commitment and pending shop purchases."""
    actions = []
    phase = state["decision"]
    if phase == "game_over":
        return ()
    if phase == "combat_play" and state.get("observation_version", 2) != 2:
        raise ValueError("Expected combat observation v2")

    def add(kind, args, *refs, **metadata):
        if kind == "buy_relic" and paid:
            item = _item(state["relics"], args["relic_index"])
            if (args["relic_index"], item["name"], item["cost"]) in paid:
                return
        actions.append(Action(kind, args))

    visit_actions(state, add)
    if (smith and phase == "card_select" and not state.get("in_combat")
            and (state.get("context") or {}).get("room_type") == "RestSite"
            and (state.get("card_selection") or {}).get("kind") == "smith"
            and state["min_select"] == state["max_select"] == 1
            and any(a.kind == "select_cards" for a in actions)):
        actions = [a for a in actions if a.kind != "skip_select"]
    if not actions:
        raise ValueError("Empty or ambiguous action set")
    seen = set()
    for a in actions:
        args = a.args
        if not args:
            key = (a.kind, ())
        elif len(args) == 1:
            k0, v0 = next(iter(args.items()))
            tv0 = type(v0)
            key = (a.kind, k0, tv0, v0) if tv0 in (int, str) else (a.kind, _argument_key(args))
        else:
            key = (a.kind, tuple(sorted((k, (type(v), v)) for k, v in args.items()))
                   if all(type(v) in (int, str) for v in args.values())
                   else _argument_key(args))
        if key in seen:
            raise ValueError("Empty or ambiguous action set")
        seen.add(key)
    return tuple(actions)


def _item(items, index):
    item, = (v for i, v in enumerate(items) if v.get("index", i) == index)
    return item


class _Progress:
    """Fresh-lane reward accounting equivalent to S13 Episode.observe, without replay."""

    def __init__(self):
        self.act = 1
        self.floors = [0, 0, 0]
        self.act1_name = None
        self.bosses = set()
        self.paid_first = False

    def observe(self, state):
        ctx = state.get("context") or {}
        act = ctx.get("act")
        if act is None:
            act = self.act
        if type(act) is not int or act not in (1, 2, 3) or not self.act <= act <= self.act + 1:
            raise ValueError("Unexpected act sequence")
        units = 0
        if act > self.act:
            if not any(a == self.act for a, _ in self.bosses):
                raise ValueError("Act advance without observed boss")
            units = (2, 10)[act - 2]
            self.act = act
        old = self.floors[act - 1]
        if act == 1 and ctx.get("act_name"):
            self.act1_name = ctx["act_name"]
        floor = self.floors[act - 1] = max(old, ctx.get("floor") or 0)
        if state["decision"] == "combat_play" and ctx.get("room_type") == "Boss":
            self.bosses.add((act, floor))
        if act == 3 and not self.paid_first and state.get("act3_boss1_cleared"):
            units += 30
            self.paid_first = True
        terminal = state["decision"] == "game_over"
        if terminal and (state.get("abandoned") or type(state.get("victory")) is not bool):
            raise ValueError("Unverified terminal")
        won = terminal and state["victory"]
        if won and sum(a == 3 for a, _ in self.bosses) < 2:
            raise ValueError("Missing A10 double boss proof")
        return 0.02 * (floor - old) + 0.05 * units + 4.0 * won, won


# Only the public decision reply participates. In particular, never attach
# runtime metadata, a private RPC result, or the reset specification here.
_FIELDS = frozenset("""
type decision context player victory abandoned act3_boss1_cleared act act_name floor
hand enemies round energy max_energy stars max_stars orb_slots orbs osty player_powers
draw_pile discard_pile exhaust_pile play_pile draw_pile_count discard_pile_count exhaust_pile_count
pile_order combat_state public_combat_history observation_version in_combat
choices current_coord options cards relics potions bundles card_removal_cost card_removal_available
event_id event_name can_leave can_skip min_select max_select card_selection selection_source
from_event gold_earned reward_alternatives prompt
""".split())


def _public(reply, *, owned=False, pile_key=_canonical, canon_by_id=None):
    state = {k: v if owned else deepcopy(v) for k, v in reply.items() if k in _FIELDS and k != "combat_state"}
    if reply.get("combat_state"):
        state["combat_state"] = _public(reply["combat_state"], owned=owned, pile_key=pile_key,
                                        canon_by_id=canon_by_id)
    for pile in ("draw_pile", "discard_pile", "exhaust_pile", "play_pile"):
        if pile in state:
            if state.get("pile_order") != "unordered":
                raise ValueError("Unreviewed pile visibility")
            state[pile].sort(key=pile_key)
    if state.get("player_powers"):
        pp = state["player_powers"]
        if any(not p.get("visible", True) for p in pp):
            state["player_powers"] = [p for p in pp if p.get("visible", True)]
    for turn in [state, *(state.get("public_combat_history") or ())]:
        mutated = False
        for enemy in turn.get("enemies", ()):
            ep = enemy.get("powers")
            if ep and any(not p.get("visible", True) for p in ep):
                enemy["powers"] = [p for p in ep if p.get("visible", True)]
                mutated = True
        if mutated and canon_by_id is not None:
            canon_by_id.pop(id(turn), None)
    return state


def _history(state, action):
    """Resolve visible identities now, before the next response reuses addresses."""
    kind, args = action.kind, action.args
    row = dict(phase=state["decision"], round=(state.get("combat_state") or state).get("round"))
    if kind == "select_map_node":
        row.update(args)
    elif kind == "choose_card_reward_alternative":
        row["option_id"] = args["option_id"]
    elif kind == "choose_option":
        row["option_id"] = _item(state["options"], args["option_index"]).get("option_id")
    elif "card_index" in args:
        row["id"] = _item(state["hand" if kind == "play_card" else "cards"], args["card_index"]).get("id")
    elif "potion_index" in args:
        owner = state if kind == "buy_potion" else state["player"]
        row["id"] = _item(owner["potions"], args["potion_index"]).get("id")
    elif kind == "buy_relic":
        row["id"] = _item(state["relics"], args["relic_index"]).get("id")
    if "target_index" in args:
        row["target_id"] = _item(state["enemies"], args["target_index"])["id"]
    return [kind, row]


class Lane:
    """Single-use action bindings. A failed transition invalidates the current frame."""

    _snapshot_version = _SNAPSHOT

    def __init__(self, host):
        self._host = host
        self.frame = None
        self._fresh = False

    @classmethod
    def fast18b(cls, folder, *, combat_v2=False, save_bundle=None, audit=False, desktop=False):
        """Start a new isolated child explicitly. folder is its private workspace parent."""
        return cls(_Fast18b(folder, combat_v2=combat_v2, save_bundle=save_bundle, audit=audit, desktop=desktop))

    def close(self):
        self.frame = None
        self._fresh = False
        if self._host is not None:
            self._host.close()
            self._host = None

    def reset(self, seed):
        if self._host is None or not isinstance(seed, str) or not seed.strip():
            raise ValueError("Expected an open lane and nonempty string seed")
        self._replayed_play = False
        self._snapshot_version = _SNAPSHOT
        self.frame = None
        self._fresh = False
        if getattr(self, "macro_enabled", False):
            from schema14_macro import MapMemory
            self.macro_memory = MapMemory()
        self._seed = seed
        self.commands = []
        self._choices = []
        self._progress = _Progress()
        self._history = []
        self._paid = set()
        self._smith = False
        state = self._decision(self._host.reset(seed))
        if state["decision"] == "game_over":
            raise ValueError("Reset returned a terminal")
        self._publish(state)
        self._fresh = True
        return self.frame

    def initial_save(self):
        """One explicit private inline save immediately after a new reset, never restore."""
        if not self._fresh:
            raise ValueError("Private save requires a fresh reset")
        self._fresh = False
        result = self._host.request(dict(cmd="write_continue_save", inline_save=True))
        if result.get("success") is not True or not isinstance(result.get("save_json"), str):
            raise ValueError("Missing inline initial save")
        wire = getattr(self._host, "_wire", None)
        save = (wire.choice if wire is not None else json.loads)(result["save_json"])
        if not isinstance(save, dict):
            raise ValueError("Invalid inline initial save")
        return save

    @property
    def pile_record(self):
        rows = self._host._rows if type(self._host) is _Fast18b else None
        return rows.pile_record if rows else None

    @property
    def row_cache(self):
        return self._host._rows if type(self._host) is _Fast18b else None

    def _decision(self, reply):
        owned = type(self._host) is _Fast18b
        rows = self._host._rows if owned else None
        state = _public(reply, owned=owned, pile_key=rows.pile_key if rows else _canonical,
                        canon_by_id=rows._canon_by_id if rows else None)
        phase = state["decision"]
        if phase == "map_select":
            layout = self._host.request(dict(cmd="get_map"))
            if layout.get("type") != "map" or layout.get("context") != state.get("context"):
                raise ValueError("Map and decision context disagree")
            state.update(map_rows=layout["rows"], map_boss=layout.get("boss"))
        elif phase == "card_select":
            n = len(state["cards"])
            lo, hi = state["min_select"], min(n, state["max_select"])
            if not 0 <= lo <= hi:
                raise ValueError("Invalid host selection bounds")
            # Preserve all subsets without squeezing three identities into
            # two reference columns. One step per include/omit, in host order.
            if hi > 2 or sum(comb(n, k) for k in range(lo, hi + 1)) > 1024:
                state["subset_progress"] = dict(cursor=0, selected=[])
        elif phase == "game_over" and state.get("victory") is False:
            player = state.get("player") or {}
            if player.get("hp") == 0 and "schema12_enemy_hp_loss" in player:
                player.setdefault("schema12_end_combat_hp", 0)
        return state

    def _fingerprint(self, frame, *, use_cache=False):
        # Chain the seed and every preceding choice, even if two actions
        # happen to lead to visually identical next decisions.
        prefix = self._choices[-1] if self._choices else self._seed
        fields = [prefix, frame.state, [dict(cmd="action", action=a.kind, args=a.args) for a in frame.actions],
                  frame.reward, frame.done, frame.won, frame.step_limit, frame.steps]
        is_fast = type(self._host) is _Fast18b
        writer = self._host.writer if is_fast else None
        if writer is not None:
            cached = self._host._rows._canon_by_id if (use_cache and self._host._rows) else None
            encoded = writer.encode(fields, cached) if cached else writer.encode(fields)
        else:
            encoded = None
        return hashlib.sha256(_canonical(fields) if encoded is None else encoded).hexdigest()

    def _publish(self, state):
        if (getattr(self, "macro_enabled", False) and type(self._host) is _Fast18b
                and getattr(self, "macro_memory", None) is not None
                and state["decision"] not in ("game_over", "map_select", "combat_play")
                and not state.get("in_combat") and not state.get("combat_state")
                and self.macro_memory.act != state["context"]["act"]):
            self.macro_memory.sync(state)
            layout = self._host.request(dict(cmd="get_map"))
            if layout.get("type") == "map" and layout.get("context") == state.get("context"):
                self.macro_memory.first_map(layout)
        # _history contains only scalar command metadata, never nested host rows.
        state["observed_history"] = [[kind, row.copy()] for kind, row in self._history]
        steps = len(self._choices)
        reward, won = self._progress.observe(state)
        over = state["decision"] == "game_over"
        limit = not over and steps >= _MAX_STEPS
        done = over or limit
        # Commit only the shop service, never an event or relic. A zero
        # minimum also generates skip, so expose the same bounds to both
        # the policy encoder and the dispatcher, including compiled actors.
        if (not done and state["decision"] == "card_select" and self._snapshot_version == _SNAPSHOT
                and self._history and self._history[-1][0] == "remove_card"
                and self._history[-1][1]["phase"] == "shop" and not state.get("in_combat")
                and (state.get("card_selection") or {}).get("kind") == "remove"
                and state["max_select"] == 1 and state["cards"]):
            state = dict(state, min_select=1, can_skip=False)
        actions = () if done else legal_actions(state, smith=self._smith, paid=self._paid)
        if limit:
            reward -= 1.0
        frame = Frame(state, actions, reward if steps else 0.0, done, won, limit, steps)
        self._digest = self._fingerprint(frame, use_cache=True)
        if type(self._host) is _Fast18b and self._host._rows is not None:
            self._host._rows._canon_by_id.clear()
        self.frame = frame
        return frame

    def terminal_report(self):
        if not self.frame.done:
            raise ValueError("Unfinished episode")
        p = self._progress
        return dict(status="step_limit" if self.frame.step_limit else "terminal", win=self.frame.won, steps=self.frame.steps,
                    step_limit=self.frame.step_limit, act=p.act, act1_name=p.act1_name,
                    floor=sum(p.floors), floors=list(p.floors), act_floor=p.floors[p.act-1],
                    reached_a1_boss=any(a == 1 for a, _ in p.bosses),
                    a1=p.act >= 2, a2=p.act >= 3, act3_boss1_clear=p.paid_first)

    def _dispatch(self, state, action):
        if action.kind in ("include_card", "omit_card"):
            previous = state["subset_progress"]
            # Only the list is mutable in the sequential menu built by _decision.
            if (type(previous) is dict and len(previous) == 2
                    and type(previous.get("cursor")) is int
                    and type(selected := previous.get("selected")) is list
                    and all(type(index) is int for index in selected)):
                progress = previous.copy()
                progress["selected"] = selected.copy()
            else:
                progress = deepcopy(previous)
            if action.kind == "include_card":
                progress["selected"].append(action.args["card_index"])
            progress["cursor"] += 1
            if progress["cursor"] < len(state["cards"]):
                yield
                return dict(state, subset_progress=progress)
            chosen = progress["selected"]
            action = (Action("select_cards", {"indices": ",".join(map(str, chosen))})
                      if chosen else Action("skip_select", {}))

        entry = _history(state, action)
        if getattr(self, "track_prefix", False):
            self.commands.append(action.command())
        if type(self._host) is _Fast18b:
            self._host._send(action.command())
            yield  # Other lanes may now run inference while this host advances.
            try:
                reply = self._host._receive()
            except RuntimeError as exc:
                if action.kind == "play_card" and (str(exc).startswith(("Invalid card index ", "Cannot play card "))
                                                   or "[combat_turn_timeout " in str(exc)):
                    hand = state["hand"]
                    indices = tuple(card.get("index", i) for i, card in enumerate(hand))
                    exc.add_note(f"card_index={action.args['card_index']} card={entry[1].get('id')!r} "
                                 f"public_hand_size={len(hand)} public_indices={indices} "
                                 f"round={entry[1]['round']} previous={self._history[-1] if self._history else None!r} "
                                 f"enemies={tuple(e.get('id') for e in state.get('enemies', ()))} "
                                 f"target={entry[1].get('target_id')!r}")
                raise
            after = self._decision(reply)
        else:
            yield
            after = self._decision(self._host.step(action.command()))
        if state["decision"] == "map_select":
            self._paid.clear()
        if (getattr(self, "macro_enabled", False) and state["decision"] != "combat_play"
                and not state.get("in_combat") and not state.get("combat_state")):
            self.macro_memory.advance(state, action, after)
        if (action.kind == "buy_relic" and after["decision"] == "card_select"
                and after["player"]["gold"] < state["player"]["gold"]
                and len(after["player"]["relics"]) > len(state["player"]["relics"])):
            index = action.args["relic_index"]
            item = _item(state["relics"], index)
            self._paid.add((index, item["name"], item["cost"]))
        self._smith = action.kind == "choose_option" and entry[1].get("option_id") == "SMITH"
        self._history = self._history[-15:] + [entry]
        return after

    def step(self, action):
        transition = self.pending_step(action)
        next(transition)
        return next(transition)

    def replay_shiv(self, before, action, practice=None, *, card_id="CARD.SHIV"):
        """Recover one missing-combat-ID play_card dispatch on a clean host, with no second policy draw."""
        try:
            return self._replay_play(before, action, shiv=True, practice=practice, card_id=card_id)
        except BaseException:
            self.frame = None
            if practice is not None:
                practice.c._frame = None
            raise

    def replay_card_export(self, before, action, practice=None):
        try:
            return self._replay_play(before, action, shiv=False, practice=practice)
        except BaseException:
            self.frame = None
            if practice is not None:
                practice.c._frame = None
            raise

    def replay_card_not_played(self, before, action, practice=None):
        """Recover one legal play_card dropped by a reused host, with no second policy draw."""
        try:
            return self._replay_play(before, action, shiv=False, practice=practice)
        except BaseException:
            self.frame = None
            if practice is not None:
                practice.c._frame = None
            raise

    def replay_room_timeout(self, before, action, practice=None):
        """Recover one fresh room-transition timeout on a clean host, with no second policy draw."""
        try:
            return self._replay_play(before, action, shiv=False, practice=practice, kind=action.kind)
        except BaseException:
            self.frame = None
            if practice is not None:
                practice.c._frame = None
            raise

    def _can_replay_host(self, host):
        return type(host) is _Fast18b and bool(host._options.get("combat_v2"))

    def _make_replay_host(self, host):
        if not self._can_replay_host(host):
            raise RuntimeError("Not a recoverable play dispatch")
        return _Fast18b(host.folder.parent, **host._options)

    def _replay_play(self, before, action, *, shiv, practice=None, kind="play_card", card_id="CARD.SHIV"):
        host = self._host
        if kind == "play_card":
            valid_action = (
                before.state["decision"] == "combat_play"
                and action.kind == "play_card"
                and (
                    not shiv
                    or (isinstance(card_id, str)
                        and card_id.startswith("CARD.")
                        and _item(before.state["hand"], action.args["card_index"])["id"] == card_id)
                )
            )
        elif kind in ("choose_option", "select_map_node"):
            valid_action = (practice is None and before.state["decision"] != "combat_play"
                            and action.kind == kind)
        else:
            valid_action = False
        if (not self._can_replay_host(host)
                or not host._proc.stdin.closed or self.frame is not None
                or getattr(self, "_replayed_play", False) or len(self._choices) != before.steps + 1
                or not valid_action):
            raise RuntimeError("Not a recoverable play dispatch")
        digest, index = self._choices[-1]
        if digest != self._digest or before.actions[index] is not action:
            raise ValueError("Play choice no longer matches the original menu")
        snapshot = dict(version=self._snapshot_version, seed=self._seed, choices=self._choices[:-1], digest=digest)
        expected = self.commands if getattr(self, "track_prefix", False) else None
        self._host = self._make_replay_host(host)
        # restore verifies every regenerated decision digest before dispatch. Direct step
        # calls here and during checkpoint recovery never enter this fallback.
        if practice is None:
            restored = self.restore(snapshot)
        else:
            record = practice.c._record.checkpoint()
            second = getattr(practice, "second", None)
            practice.restore_active(practice.active, snapshot)
            if practice.c._record.checkpoint() != record or getattr(practice, "second", None) != second:
                raise ValueError("Divergent practice sidecar or boss bridge")
            restored = self.frame
        self._replayed_play = True
        if (before != restored or restored.actions[index] != action
                or expected is not None and self.commands + [action.command()] != expected):
            self.frame = None
            raise ValueError("Divergent play replay or command binding")
        return self.step(restored.actions[index])

    def pending_step(self, action, *, _verified_unmodified=False):
        """Yield once after dispatch, then yield exactly one complete frame."""
        frame = self.frame
        if frame is None or frame.done:
            raise ValueError("No current decision")
        index = next((i for i, a in enumerate(frame.actions) if action is a), None)
        if index is None or (not _verified_unmodified and self._fingerprint(frame) != self._digest):
            raise ValueError("Expired or modified decision")
        self._fresh = False
        self.frame = None
        self._choices.append([self._digest, index])
        state = yield from self._dispatch(frame.state, action)
        yield self._publish(state)

    def snapshot(self):
        """Return JSON data including private seed and verified policy choice prefix."""
        if self.frame is None or self._fingerprint(self.frame) != self._digest:
            raise ValueError("Missing or modified frame")
        # pending_step records fresh [digest str, index int] pairs. Only the lists are mutable.
        return dict(version=self._snapshot_version, seed=self._seed,
                    choices=[pair.copy() for pair in self._choices], digest=self._digest)

    def restore(self, snapshot):
        """Never dispatch an arbitrary saved command. Check each regenerated menu first."""
        version = _snapshot_version(snapshot)
        try:
            self.reset(snapshot["seed"])
            # Menu indices and fingerprints are chained. Finish old games
            # under their original contract, then opt in on the next reset.
            self._snapshot_version = version
            self._fresh = False
            for digest, index in snapshot["choices"]:
                if (self._digest != digest or type(index) is not int
                        or not 0 <= index < len(self.frame.actions)):
                    reason = "digest" if self._digest != digest else "index"
                    raise ValueError(f"Divergent replay prefix at step {len(self._choices)} "
                                     f"of {len(snapshot['choices'])} ({reason})")
                self.step(self.frame.actions[index])
            if self._digest != snapshot["digest"]:
                raise ValueError("Divergent replay boundary")
            return self.frame
        except BaseException:
            self._fresh = False
            self.frame = None
            raise
