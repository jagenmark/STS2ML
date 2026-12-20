"""Pin the private practice adapter to the exact combat-v2 host and reviewed clone code."""
import hashlib
import json
from pathlib import Path

from schema14_cpu import private_dir
from schema14_env import _COMBAT_RUNTIME, _COMBAT_SHA, _DLL
from schema14_private import _GAME

HOST = _COMBAT_RUNTIME / _DLL
GAME = _COMBAT_RUNTIME / "lib/sts2.dll"
AUDIT = Path(__file__).with_name("Perf06Audit.cs")
SYNC = AUDIT.with_name("CombatSync.cs")
HARMONY = _COMBAT_RUNTIME / "client/artifacts/upstreams/sts2-cli/lib/0Harmony.dll"
SYNC_DIR = "perf06-map-sync1"
BINARY = "Perf06Save.dll"
FILES = (BINARY, "Perf06Save.deps.json", "Perf06Save.runtimeconfig.json")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sync_source():
    # Keep the exact original Windows build input across Git line-ending conversions.
    return SYNC.read_text(encoding="utf8").replace("\n", "\r\n").encode()


def source(sync=False):
    from pimc_eval import CLONE_HOST
    marker = '            case "training_restore":'
    extra = '''            case "perf06_audit" when args.Length == 1 && args[0] == "--audit":
                result = Perf06Audit.Inspect(sim!, CurrentRun());
                break;
'''
    if CLONE_HOST.count(marker) != 1 or CLONE_HOST.count("/* staging host */") != 1:
        raise ValueError("Check clone adapter before building")
    if sync:
        hook = 'var program = assembly.GetType("Sts2Headless.Program", true)!;'
        if CLONE_HOST.count(hook) != 1:
            raise ValueError("Check adapter initialization")
        CLONE_HOST = CLONE_HOST.replace(hook, hook + "\nCombatSync.Install(simulator);")
    return CLONE_HOST.replace(marker, extra + marker).replace("/* staging host */", json.dumps(str(HOST)))


def identity(sync=False):
    if sha(HOST) != _COMBAT_SHA or sha(GAME) != _GAME:
        raise ValueError("Pinned combat host or game changed")
    extra = {}
    if sync:
        if sha(HARMONY) != "ef1898322c9f5c86dc1b0758b272a9c440823b4a41ca9a0b82a3aa6b3d206387":
            raise ValueError("Unexpected Harmony library")
        extra = dict(sync=hashlib.sha256(sync_source()).hexdigest(), harmony=sha(HARMONY))
    return dict(**extra, host=_COMBAT_SHA, game=_GAME, adapter=hashlib.sha256(source(sync).encode()).hexdigest(),
                audit=sha(AUDIT))


def verify(folder):
    from schema14_sequence_bundle import NAME, verify as verify_sequence
    folder = private_dir(folder)
    if folder.name == "perf06-events-void-v1":
        from schema14_void_bundle import verify as verify_void
        return verify_void(folder)
    if folder.name == "perf06-events-v3":
        from schema14_event_bundle import verify as verify_events
        return verify_events(folder)
    if folder.name == NAME:
        return verify_sequence(folder)
    binaries = folder/"host"
    expected = json.loads((folder/"save-helper.json").read_bytes())
    if (binaries.resolve(strict=True) != binaries or
            any((binaries/f).resolve(strict=True).parent != binaries for f in FILES)
            or expected != dict(**identity(folder.name == SYNC_DIR), files={f: sha(binaries/f) for f in FILES})):
        raise ValueError("Unexpected private save adapter")
    return binaries/BINARY
