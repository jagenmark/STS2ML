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
BINARY = "Perf06Save.dll"
FILES = (BINARY, "Perf06Save.deps.json", "Perf06Save.runtimeconfig.json")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source():
    from pimc_eval import CLONE_HOST
    marker = '            case "training_restore":'
    extra = '''            case "perf06_audit" when args.Length == 1 && args[0] == "--audit":
                result = Perf06Audit.Inspect(sim!, CurrentRun());
                break;
'''
    if CLONE_HOST.count(marker) != 1 or CLONE_HOST.count("/* staging host */") != 1:
        raise ValueError("Check clone adapter before building")
    return CLONE_HOST.replace(marker, extra + marker).replace("/* staging host */", json.dumps(str(HOST)))


def identity():
    if sha(HOST) != _COMBAT_SHA or sha(GAME) != _GAME:
        raise ValueError("Pinned combat host or game changed")
    return dict(host=_COMBAT_SHA, game=_GAME, adapter=hashlib.sha256(source().encode()).hexdigest(),
                audit=sha(AUDIT))


def verify(folder):
    folder = private_dir(folder)
    binaries = folder/"host"
    expected = json.loads((folder/"save-helper.json").read_bytes())
    if (binaries.resolve(strict=True) != binaries or
            any((binaries/f).resolve(strict=True).parent != binaries for f in FILES)
            or expected != dict(**identity(), files={f: sha(binaries/f) for f in FILES})):
        raise ValueError("Unexpected private save adapter")
    return binaries/BINARY
