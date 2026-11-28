"""Pinned native bridge, snapshot-bound public actions, and verified replay forks.

Scenario/restore/sampling controls belong to the experiment runner, never to a
policy. Native processes have isolated save directories and bounded RPC waits.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import itertools
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from typing import Any

ASSEMBLY_VERSION = "0.1.0+41cef1ea4657c524aa50e870df009e56337e8c32"
SAMPLER = "silent-a10-starter-beetle-v1"
ACT1_SAMPLER = "silent-a10-act1-mc-v2"
CURRICULUM_SAMPLER = "silent-act1-ascension-mc-v3"
ACT1_PROFILES = (ACT1_SAMPLER, CURRICULUM_SAMPLER)
CURRICULUM_ASCENSIONS = (7, 8, 10)


def runtime_identity(ascension):
    if type(ascension) is not int or ascension not in CURRICULUM_ASCENSIONS:
        raise ValueError("Qualified ascensions are 7, 8 and 10")
    return {"character": "SILENT", "ascension": ascension, "assembly_version": ASSEMBLY_VERSION}


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


class NativeError(RuntimeError):
    pass


@dataclass(frozen=True)
class Action:
    id: str
    kind: str
    args: dict
    snapshot: str

    def command(self) -> dict:
        return {"cmd": "action", "action": self.kind, "args": deepcopy(self.args)}


def selected_cards(state, indices) -> Action:
    """Bind one chosen subset without enumerating the power set."""
    return _selected_cards(state, indices, None)


def _selected_cards(state, indices, fingerprint) -> Action:
    if state.get("decision") != "card_select":
        raise NativeError("Expected a public card selection")
    available = [c["index"] for c in state["cards"]]
    chosen = list(indices)
    selected = set(chosen)
    if (any(type(i) is not int for i in chosen) or len(set(available)) != len(available) or len(selected) != len(chosen)
            or not selected.issubset(available) or not 0 <= state["min_select"] <= len(chosen) <= state["max_select"]):
        raise NativeError("Invalid public card subset")
    ordered = [str(i) for i in available if i in selected]
    kind, args = ("select_cards", {"indices": ",".join(ordered)}) if ordered else ("skip_select", {})
    return Action(digest([kind, args])[:20], kind, args, fingerprint or digest(state))


def discard_potion(state, potion_index: int) -> Action:
    """Bind a shop-safe discard_potion action without altering legacy legal_actions."""
    return _discard_potion(state, potion_index, None)


def _discard_potion(state, potion_index: int, fingerprint) -> Action:
    if state.get("decision") != "shop":
        raise NativeError("discard_potion helper is restricted to shop decisions")
    potions = state.get("player", {}).get("potions") or ()
    if type(potion_index) is not int or not any(p.get("index") == potion_index for p in potions):
        raise NativeError(f"Invalid potion_index for discard: {potion_index}")
    args = {"potion_index": potion_index}
    return Action(digest(["discard_potion", args])[:20], "discard_potion", args, fingerprint or digest(state))


def use_shop_potion(state, potion_index: int) -> Action:
    """Bind a shop-usable potion (e.g. Foul Potion on Merchant or Fruit Juice when can_use=True)."""
    return _use_shop_potion(state, potion_index, None)


def _use_shop_potion(state, potion_index: int, fingerprint) -> Action:
    if state.get("decision") != "shop":
        raise NativeError("use_shop_potion helper is restricted to shop decisions")
    potions = state.get("player", {}).get("potions") or ()
    match = next((p for p in potions if p.get("index") == potion_index), None)
    if type(potion_index) is not int or match is None or not match.get("can_use"):
        raise NativeError(f"Potion at index {potion_index} is not usable in shop")
    args = {"potion_index": potion_index}
    return Action(digest(["use_potion", args])[:20], "use_potion", args, fingerprint or digest(state))


def legal_actions(state: dict) -> list[Action]:
    """Finite public choice contract. Unknown phases/types fail explicitly.

    can_play/can_use are native checks. Target/selection enumeration is a public
    adapter contract; unsupported target modes and oversized selections fail.
    """
    return _legal_actions(state, digest(state))


def _legal_actions(state: dict, fingerprint) -> list[Action]:
    actions = []

    def add(kind, **args):
        actions.append(Action(digest([kind, args])[:20], kind, args, fingerprint))

    def targeted(kind, item, index_name):
        args = {index_name: item["index"]}
        target = item.get("target_type")
        if target == "AnyEnemy":
            for enemy in state["enemies"]:
                if enemy["hp"] > 0:
                    add(kind, **args, target_index=enemy["index"])
        elif target in ("Self", "AnyPlayer", "None", "All", "AllEnemies", "RandomEnemy", "TargetedNoCreature"):
            add(kind, **args)
        else:
            raise NativeError(f"Unsupported target type: {target}")

    decision = state.get("decision")
    if decision == "combat_play":
        if state.get("observation_version") != 2:
            raise NativeError("Native observation v2 required")
        for card in state["hand"]:
            if card["can_play"]:
                targeted("play_card", card, "card_index")
        for potion in state["player"]["potions"]:
            if "can_use" not in potion:
                raise NativeError("Rebuild host: potion usability missing")
            if potion["can_use"]:
                targeted("use_potion", potion, "potion_index")
        add("end_turn")
    elif decision == "card_select":
        indices = [c["index"] for c in state["cards"]]
        lo, hi = state["min_select"], min(state["max_select"], len(indices))
        if not 0 <= lo <= hi:
            raise NativeError("Invalid selection bounds")
        for n in range(lo, hi + 1):
            for selected in itertools.combinations(indices, n):
                if not selected:
                    add("skip_select")
                else:
                    add("select_cards", indices=",".join(map(str, selected)))
                if len(actions) > 1024:
                    raise NativeError("Selection requires a sequential decoder; no truncation")
    elif decision == "map_select":
        for choice in state["choices"]:
            add("select_map_node", col=choice["col"], row=choice["row"])
    elif decision in ("event_choice", "rest_site"):
        for option in state["options"]:
            if not option.get("is_locked") and option.get("is_enabled", True):
                add("choose_option", option_index=option["index"])
        if not actions:
            add("leave_room")
    elif decision == "card_reward":
        for card in state["cards"]:
            add("select_card_reward", card_index=card["index"])
        if state.get("can_skip"):
            add("skip_card_reward")
    elif decision == "bundle_select":
        for i, _ in enumerate(state["bundles"]):
            add("select_bundle", bundle_index=i)
    elif decision == "shop":
        gold = state["player"]["gold"]
        for category, kind, index in (("cards", "buy_card", "card_index"),
                                      ("relics", "buy_relic", "relic_index"),
                                      ("potions", "buy_potion", "potion_index")):
            for item in state.get(category, []):
                if category == "potions" and not item.get("can_procure", len(state["player"]["potions"]) < 2):
                    continue
                if item.get("is_stocked") and item.get("cost", gold + 1) <= gold:
                    add(kind, **{index: item["index"]})
        add("leave_room")
        if state.get("card_removal_available") and state.get("card_removal_cost", gold + 1) <= gold:
            add("remove_card")
    elif decision == "game_over":
        return []
    else:
        raise NativeError(f"Unsupported native decision: {decision}")
    if not actions or len({a.id for a in actions}) != len(actions):
        raise NativeError("Empty/duplicate native action set")
    return actions


@dataclass(frozen=True)
class ReplayFork:
    specification: dict
    history: tuple[dict, ...]
    expected_digest: str


class NativeSession:
    def __init__(self, root: Path, folder: Path, *, timeout: float = 30, ascension=10, host_path=None, act_list="default"):
        self.identity = runtime_identity(ascension)
        if act_list not in ("default", "seeded"):
            raise ValueError("Unknown native act list")
        self.act_list = act_list
        self.root, self.folder = root.resolve(), folder.resolve()
        self.folder.mkdir(parents=True, exist_ok=False)
        dotnet = self.root / "artifacts/tools/dotnet" / ("dotnet.exe" if os.name == "nt" else "dotnet")
        upstream = self.root / "artifacts/upstreams/sts2-cli"
        host = Path(host_path).resolve() if host_path else upstream / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
        env = os.environ.copy()
        env.update(DOTNET_ROOT=str(dotnet.parent), STS2_LIB=str(upstream / "lib"),
                   STS2_GAME_DIR=str(upstream / "lib"), STS2_TRAINING="1",
                   DOTNET_CLI_TELEMETRY_OPTOUT="1")
        data_dirs = ["APPDATA", "LOCALAPPDATA"]
        if os.name != "nt":
            data_dirs.extend(("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"))
        for name in data_dirs:
            path = self.folder / name.lower()
            path.mkdir()
            env[name] = str(path)
        self.errors = (self.folder / "engine.log").open("w", encoding="utf-8")
        self.trace = (self.folder / "rpc.jsonl").open("w", encoding="utf-8")
        self.timeout, self.closed = timeout, False
        self.state, self.history, self.specification = {}, [], {}
        self.sampled = False
        try:
            self.process = subprocess.Popen([str(dotnet), str(host)], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=self.errors, text=True, encoding="utf-8",
                bufsize=1, cwd=self.folder, env=env,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            self.responses = queue.Queue()

            def reader():
                try:
                    for line in self.process.stdout:
                        if line.startswith("{"):
                            self.responses.put(line)
                finally:
                    self.responses.put(None)

            self.reader = threading.Thread(target=reader, daemon=True)
            self.reader.start()
            if self._read().get("type") != "ready":
                raise NativeError("Unexpected native handshake")
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            line = self.responses.get(timeout=self.timeout)
        except queue.Empty:
            raise TimeoutError("Native RPC deadline exceeded") from None
        if line is None:
            raise NativeError("Native stdout closed")
        return json.loads(line)

    def _request(self, command):
        if self.closed:
            raise NativeError("Closed native session")
        started = time.perf_counter()
        try:
            self.process.stdin.write(json.dumps(command) + "\n")
            self.process.stdin.flush()
            result = self._read()
            self._response_digest = digest(result)
            if self.trace is not None and getattr(self.trace, "name", None) != os.devnull:
                self.trace.write(json.dumps({"command": command, "response_digest": self._response_digest,
                                             "seconds": time.perf_counter() - started}) + "\n")
                self.trace.flush()
            if result.get("type") in ("error", "save_error"):
                self.errors.write("\n[RPC ERROR] " + json.dumps(result) + "\n")
                self.errors.flush()
                raise NativeError(result.get("message", str(result)))
            if result.get("runtime_identity") != self.identity:
                raise NativeError("Native runtime identity mismatch")
            return result
        except BaseException:
            # Errors/timeouts invalidate a possibly half-applied action stream.
            self.close()
            raise

    @property
    def state(self):
        # Legacy callers may mutate this object or keep a reference to a nested value.
        self._state_exposed = True
        return self._state

    @state.setter
    def state(self, value):
        self._state, self._state_exposed, self._state_digest = value, True, None

    def _observation_digest(self):
        if self._state_exposed:
            return digest(self._state)
        if self._state_digest is None:
            self._state_digest = digest(self._state)
        return self._state_digest

    def _request_observation(self, command):
        self._response_digest = None
        return self._request(command), self._response_digest

    def _install_observation(self, state, fingerprint):
        self._state, self._state_digest, self._state_exposed = state, fingerprint, False

    def reset(self, seed: str, *, encounter: str | None = None, hp: int = 70):
        spec = {"seed": seed, "ascension": self.identity["ascension"]}
        if self.act_list != "default":
            spec["act_list"] = self.act_list
        if encounter is not None:
            spec.update(encounter=encounter, hp=hp)
        state, fingerprint = self._request_observation({"cmd": "training_restore", **spec, "history": []})
        self._install_observation(state, fingerprint)
        if state.get("act_list", "default") != self.act_list:
            self.close()
            raise NativeError("Host did not confirm the requested act list")
        self.specification, self.history, self.sampled = spec, [], False
        return deepcopy(self._state)

    def step(self, action: Action):
        fingerprint = self._observation_digest()
        if action.snapshot != fingerprint:
            raise NativeError("Stale action: observation changed")
        if self._state.get("decision") == "card_select" and action.kind in ("select_cards", "skip_select"):
            try:
                indices = list(map(int, action.args["indices"].split(","))) if action.kind == "select_cards" else []
                expected = _selected_cards(self._state, indices, fingerprint)
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                raise NativeError("Malformed card selection") from exc
        elif self._state.get("decision") == "shop" and action.kind == "discard_potion":
            try:
                expected = _discard_potion(self._state, action.args["potion_index"], fingerprint)
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                raise NativeError("Malformed potion discard") from exc
        elif self._state.get("decision") == "shop" and action.kind == "use_potion":
            try:
                expected = _use_shop_potion(self._state, action.args["potion_index"], fingerprint)
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                raise NativeError("Malformed shop potion use") from exc
        else:
            expected = next((a for a in _legal_actions(self._state, fingerprint) if a.id == action.id), None)
        if expected != action:
            raise NativeError("Action is not in the current public action set")
        command = action.command()
        self._install_observation(*self._request_observation(command))
        self.history.append(command)
        return deepcopy(self._state)

    def fork(self):
        if self.sampled:
            raise NativeError("Cannot replay-fork a sampled world without its chance history")
        return ReplayFork(deepcopy(self.specification), tuple(deepcopy(self.history)), self._observation_digest())

    def public_map(self):
        """Read the visible room icons and connections at a map decision."""
        if self._state.get("decision") != "map_select":
            raise NativeError("The route planner needs a map decision")
        result = self._request({"cmd": "get_map"})
        if result.get("type") != "map" or result.get("context") != self._state.get("context"):
            raise NativeError("Map response does not match the current decision")
        return result["rows"]

    def restore(self, fork: ReplayFork):
        if fork.specification.get("ascension", 10) != self.identity["ascension"]:
            raise NativeError("Replay ascension does not match the native session")
        if fork.specification.get("act_list", "default") != self.act_list:
            raise NativeError("Replay act list does not match the native session")
        state, fingerprint = self._request_observation({
            "cmd": "training_restore", **fork.specification, "history": list(fork.history),
        })
        if state.get("act_list", "default") != self.act_list or (fingerprint or digest(state)) != fork.expected_digest:
            self.close()
            raise NativeError("Replay diverged from expected public state")
        self._install_observation(state, fork.expected_digest)
        self.specification = deepcopy(fork.specification)
        self.history, self.sampled = list(deepcopy(fork.history)), False
        return deepcopy(state)

    def sample(self, seed: int, *, profile: str = SAMPLER):
        if profile not in (SAMPLER, *ACT1_PROFILES):
            raise NativeError("Unknown sampler profile")
        if profile != CURRICULUM_SAMPLER and self.identity["ascension"] != 10:
            raise NativeError("Legacy sampler requires ascension 10")
        before = self._observation_digest()
        state, fingerprint = self._request_observation({
            "cmd": "training_sample", "sample_seed": seed, "profile": profile,
        })
        if (fingerprint or digest(state)) != before:
            self.close()
            raise NativeError("Chance sampling changed the public root")
        self._install_observation(state, before)
        self.sampled = True
        return deepcopy(state)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if hasattr(self, "process"):
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait(timeout=5)
            if hasattr(self, "reader"):
                self.reader.join(timeout=2)
            self.process.stdin.close()
            self.process.stdout.close()
        self.errors.close()
        if self.trace is not None:
            self.trace.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
