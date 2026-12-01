"""Materialize the archived Python sources and compiled kernels if the verified export is absent."""

import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from settings import REPO

CERT = REPO / "artifacts/csv44dev-v92-certification"
ARM = json.loads((CERT / "frozen-manifest.json").read_text())["arms"]["candidate"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_source(src):
    for name, digest in ARM["source_files"].items():
        if sha(src / name) != digest:
            raise RuntimeError(f"Incorrect certified source {name}")
    for name, digest in ARM["compiled_kernels_sha256"].items():
        if sha(src / "sts2rl/combat_search_v2" / name) != digest:
            raise RuntimeError(f"Incorrect native kernel {name}")


def source():
    old = Path(tempfile.gettempdir()) / "sts2-csv44dev-v92-certification/candidate/src"
    if (old / "sts2rl/native.py").exists():
        verify_source(old)
        return old
    exported = REPO / "artifacts" / ("public-ppo-source-" + ARM["commit"]) / "src"
    if not exported.exists():
        archive = CERT / "protocol/candidate-source.zip"
        if sha(archive) != ARM["source_archive_sha256"]:
            raise RuntimeError("Incorrect v92 source archive")
        with tempfile.TemporaryDirectory(dir=exported.parents[1]) as tmp:
            src = Path(tmp) / "src"
            with zipfile.ZipFile(archive) as z:
                for name in ARM["source_files"]:
                    dest = src / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(z.read("src/" + name))
            for name in ARM["compiled_kernels_sha256"]:
                shutil.copyfile(
                    CERT / "protocol/frozen-kernels/candidate" / name,
                    src / "sts2rl/combat_search_v2" / name,
                )
            verify_source(src)
            exported.parent.mkdir(exist_ok=True)
            try:
                src.rename(exported)
            except FileExistsError:
                pass
    verify_source(exported)
    return exported
