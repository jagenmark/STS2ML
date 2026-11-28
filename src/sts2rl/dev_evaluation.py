"""Explicit development-only baseline receipts and exact native prefix replay."""

from contextlib import contextmanager
from copy import deepcopy
import gzip
import hashlib
from importlib.metadata import version, PackageNotFoundError
from io import StringIO
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np

from .combat_search_v2 import _kernels
from .native import NativeError, NativeSession, ReplayFork, canonical_json, digest, runtime_identity
from .run_evaluation import play_episode

_FORMAT = 1
_UNSUPPORTED_OPTIONS = (
    "boss_search", "combat_search", "combat_search_deployed", "start_trace", "reuse_host", "record_combat_v2",
    "record_strategy", "explain_drafts", "label_turns", "time_combat_decisions",
)


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _files(folder, pattern):
    return {path.relative_to(folder).as_posix(): _file_hash(path) for path in sorted(folder.rglob(pattern))
            if path.is_file()}


def _option(value):
    if isinstance(value, (str, Path)) and Path(value).is_file():
        return {"path": str(Path(value).resolve()), "sha256": _file_hash(Path(value))}
    if isinstance(value, Path):
        raise ValueError(f"Missing development input: {value}")
    return value


def _options_identity(options):
    identity = {key: _option(value) for key, value in options.items()}
    if deck_path := options.get("deck_model"):
        deck = json.loads(Path(deck_path).read_bytes())
        draft = options.get("human_ml_draft_model") or deck.get("human_ml_draft_model")
        if draft is None and deck.get("human_ml_draft_v68"):
            from .human_ml_draft import DEFAULT_MODEL_PATH

            draft = DEFAULT_MODEL_PATH
        macro = options.get("human_ml_macro_model") or deck.get("human_ml_macro_model")
        identity["effective_deck_models"] = {"draft": _option(draft), "macro": _option(macro)}
    return identity


def _torch_version():
    try:
        return version("torch")
    except PackageNotFoundError:
        return None


def _commands_digest(commands):
    sha = hashlib.sha256()
    for command in commands:
        sha.update(canonical_json(command) + b"\n")
    return sha.hexdigest()


def _episode_identity(task):
    root, host, _, seed, index, _, _, _, options = task
    if not (options.get("compact_combat_summary") and options.get("audit_compact")):
        raise ValueError("Development prefix reuse requires compact native audit receipts")
    if any(options.get(name) for name in _UNSUPPORTED_OPTIONS) or "act_list" in options:
        raise ValueError("Development prefix reuse requires a reset-start policy without native forks or side artifacts")
    return {"root": str(Path(root).resolve()), "host": str(Path(host).resolve()), "seed": seed, "index": index,
            "act_list": "seeded" if options.get("seeded_acts") else "default",
            "identity": runtime_identity(options.get("ascension", 10))}


class DevBaselineCache:
    """Reuse receipts only for explicitly designated development panels.

    Create one cache per source/host configuration. Pass frozen baseline tasks to
    baseline() and challenger(), using fresh output folders for executions.
    """

    def __init__(self, folder, *, root, host, panel_kind, audit_protocol):
        if panel_kind != "development" or not audit_protocol:
            raise ValueError("Development reuse requires an explicit development panel and audit protocol")
        self.folder = Path(folder)
        self.folder.mkdir(exist_ok=True, parents=True)
        root, host = Path(root).resolve(), Path(host).resolve(strict=True)
        self.root, self.host = str(root), str(host)
        libraries = root / "artifacts/upstreams/sts2-cli/lib"
        dotnet = root / "artifacts/tools/dotnet"
        package = Path(__file__).resolve().parent
        numpy_package = Path(np.__file__).resolve().parent
        self.execution = {
            "format": _FORMAT,
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "source_sha256": _files(package, "*.py"),
            "source_data_sha256": _files(package, "*.json.gz"),
            "active_kernel_sha256": {module.__name__: _file_hash(Path(module.__file__))
                                     for module in (_kernels._state, _kernels._features)},
            "host_sha256": _file_hash(host), "host_files_sha256": _files(host.parent, "*"),
            "game_files_sha256": _files(libraries, "*"), "game_sha256": _file_hash(libraries / "sts2.dll"),
            "runtime": {"python": sys.version, "executable_sha256": _file_hash(Path(sys.executable)),
                        "numpy": np.__version__, "torch": _torch_version(),
                        "numpy_core_sha256": _files(numpy_package, "_multiarray_umath.*"),
                        "numpy_libraries_sha256": _files(numpy_package.parent / "numpy.libs", "*"),
                        "platform": platform.platform(), "machine": platform.node(),
                        "dotnet_sha256": _file_hash(dotnet / ("dotnet.exe" if os.name == "nt" else "dotnet")),
                        "dotnet_runtime_sha256": _files(dotnet / "shared/Microsoft.NETCore.App", "coreclr.*"),
                        "thread_env": {name: os.environ.get(name) for name in (
                            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED")}},
            "audit_protocol": audit_protocol,
        }

    def _key(self, task):
        lobby = _episode_identity(task)
        if lobby["root"] != self.root or lobby["host"] != self.host:
            raise ValueError("Development task points to a different source or native host")
        *_, role, weights, checkpoint, options = task
        return digest({**self.execution, **lobby, "role": role, "weights": weights,
                       "checkpoint": _option(checkpoint), "options": _options_identity(options)})

    def _load(self, key):
        path = self.folder / f"{key}.json.gz"
        try:
            raw = gzip.decompress(path.read_bytes())
        except FileNotFoundError:
            return None
        checksum, payload = raw.split(b"\n", 1)
        if checksum != hashlib.sha256(payload).hexdigest().encode():
            raise ValueError("Development prefix cache checksum mismatch")
        entry = json.loads(payload)
        if entry["key"] != key:
            raise ValueError("Development prefix cache identity mismatch")
        return entry

    def baseline(self, task):
        key = self._key(task)
        entry = self._load(key)
        if entry is not None:
            return entry["receipt"]

        frames, actions, maps = [], [], {}

        @contextmanager
        def session_factory(root, folder, *, reuse_host, **kwargs):
            with NativeSession(root, folder, **kwargs) as live:
                yield _RecordingSession(live, frames, actions, maps)

        row = play_episode(task, session_factory=session_factory)
        commands = [action["command"] for action in actions]
        if row["status"] != "complete" or row.get("abandoned"):
            return row
        if (not frames or row["steps"] != len(actions) or len(frames) != len(actions) + 1
                or frames[-1].get("decision") != "game_over"):
            raise NativeError("Development baseline did not produce an exact terminal prefix")
        row["commands_sha256"] = _commands_digest(commands)
        # Dict insertion order is part of the captured observation available to the challenger.
        payload = json.dumps({"key": key, "receipt": row, "frames": frames, "actions": actions, "maps": maps},
                             separators=(",", ":"), allow_nan=False).encode()
        content = gzip.compress(hashlib.sha256(payload).hexdigest().encode() + b"\n" + payload, compresslevel=2, mtime=0)
        temp = None
        try:
            with NamedTemporaryFile(dir=self.folder, suffix=".tmp", delete=False) as stream:
                temp = Path(stream.name)
                stream.write(content)
            os.link(temp, self.folder / f"{key}.json.gz")
        except FileExistsError:
            return self._load(key)["receipt"]
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        return json.loads(payload)["receipt"]

    def challenger(self, baseline_task, task, *, decision_hook=None):
        key = self._key(baseline_task)
        if _episode_identity(baseline_task) != _episode_identity(task):
            raise ValueError("Development challenger must share the baseline's native opening identity")
        entry = self._load(key)
        if entry is None:
            raise FileNotFoundError("Run the development baseline to capture its public prefix first")
        session = None

        @contextmanager
        def session_factory(root, folder, *, reuse_host, **kwargs):
            nonlocal session
            session = _PrefixSession(entry, root, folder, kwargs)
            with session:
                yield session

        result = play_episode(task, decision_hook=decision_hook, session_factory=session_factory)
        if result["status"] == "complete":
            result.update(commands_sha256=_commands_digest(session.history), shared_native_steps=session.shared)
        return result


class _RecordingSession:
    def __init__(self, live, frames, actions, maps):
        self.live, self.frames, self.actions, self.maps = live, frames, actions, maps

    def __getattr__(self, name):
        return getattr(self.live, name)

    @property
    def trace(self):
        return self.live.trace

    @trace.setter
    def trace(self, value):
        self.live.trace = value

    def reset(self, seed):
        state = self.live.reset(seed)
        self.frames.append(deepcopy(state))
        return state

    def step(self, action):
        state = self.live.step(action)
        self.actions.append({"id": action.id, "snapshot": action.snapshot, "command": action.command()})
        self.frames.append(deepcopy(state))
        return state

    def public_map(self):
        rows = self.live.public_map()
        self.maps[str(len(self.actions))] = deepcopy(rows)
        return rows


class _PrefixSession:
    def __init__(self, entry, root, folder, kwargs):
        self.entry, self.root, self.folder, self.kwargs = entry, root, folder, kwargs
        self.live = None
        self.history = []
        self.shared = 0
        self.trace = StringIO()

    def reset(self, seed):
        receipt = self.entry["receipt"]
        if seed != receipt["seed"]:
            raise NativeError("Development prefix has a different seed")
        self.spec = {"seed": seed, "ascension": self.kwargs["ascension"]}
        if self.kwargs["act_list"] != "default":
            self.spec["act_list"] = self.kwargs["act_list"]
        return deepcopy(self.entry["frames"][0])

    def _start_live(self):
        state = self.entry["frames"][self.shared]
        self.live = NativeSession(self.root, self.folder, **self.kwargs)
        self.live.trace.close()
        self.live.trace = None
        self.live.restore(ReplayFork(self.spec, tuple(self.history), digest(state)))

    def public_map(self):
        if self.live is None:
            rows = self.entry["maps"].get(str(self.shared))
            if rows is not None:
                return deepcopy(rows)
            self._start_live()
        return self.live.public_map()

    def step(self, action):
        command = action.command()
        if self.live is None:
            actions = self.entry["actions"]
            proposed = {"id": action.id, "snapshot": action.snapshot, "command": command}
            if self.shared < len(actions) and canonical_json(proposed) == canonical_json(actions[self.shared]):
                self.shared += 1
                self.history.append(command)
                return deepcopy(self.entry["frames"][self.shared])
            self._start_live()
        state = self.live.step(action)
        self.history.append(command)
        return state

    def close(self):
        if self.live is not None:
            self.live.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
