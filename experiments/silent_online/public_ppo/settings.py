import json
import os
from argparse import ArgumentTypeError
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[2]
OUTPUT = REPO / "artifacts/transformer-helmer-1129"
PATCH_RUNTIME = Path(runtime).resolve() if (runtime := os.getenv("PUBLIC_PATCH_RUNTIME")) else None

ACT_LISTS = ("default", "seeded")
DEFAULT_GAMMA = 0.995


def discount_factor(value):
    gamma = float(value)
    if not 0 <= gamma <= 1:
        raise ArgumentTypeError("gamma must be between 0 and 1")
    return gamma


def runtime_host(root, manifest=None):
    if manifest is None:
        manifest = json.loads((root / "runtime.json").read_text(encoding="utf-8-sig"))
    candidates = [
        path for config in ("Curriculum", "Release")
        if (path := f"src/Sts2Headless/bin/{config}/net9.0/Sts2Headless.dll") in manifest["files"]
    ]
    if len(candidates) != 1:
        raise ValueError(f"Expected one Sts2Headless DLL in {root / 'runtime.json'}")
    return root / candidates[0]


def positive_learning_rate(value):
    rate = float(value)
    if not 0 < rate < float("inf"):
        raise ArgumentTypeError("learning rate must be finite and positive")
    return rate


def act_list_mode(value=None):
    value = os.getenv("PUBLIC_ACT_LIST", "default") if value is None else value
    if value not in ACT_LISTS:
        raise ValueError(f"Unknown act list {value!r}")
    return value
