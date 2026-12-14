"""Build the writer, projection, slicer and native overlap modules for Windows CPython 3.11.

Use .venv/cpu/Scripts/python.exe on this file. Requires the same Rtools and
py -3.14 -m cython as build-schema12-wire.ps1. No Schema 13 binaries are touched.
"""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

from schema14_native_build import ART, HERE, TOOLS, _guard


def build(projection=False, *, slicer=False, overlap=False):
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if suffix != ".cp311-win_amd64.pyd":
        raise RuntimeError("Requires Windows CPython 3.11 x64")
    directory = ART / "schema14-wire-py311"
    directory.mkdir(exist_ok=True)
    if overlap:
        from schema14_workers import overlap_source
        name, source = overlap_source()
    elif slicer:
        source = (HERE / "_schema14_slice.pyx").read_bytes()
        name = "_schema14_slice_" + hashlib.sha256(source).hexdigest()[:16]
    elif projection:
        from schema14_packed import projection_source
        name, source = projection_source()
    else:
        source = (HERE / "_response_canonical_v2.pyx").read_bytes()
        name = "_schema14_response_v2_" + hashlib.sha256(source).hexdigest()[:16]
        source += b"\n\ndef clone(dict row):\n    return _copy_child(row)\n"
    target = directory / (name + suffix)
    if target.exists():
        return target
    python = Path(sys.base_prefix)
    with tempfile.TemporaryDirectory(dir=directory) as work:
        unit = Path(work) / (name + ".pyx")
        unit.write_bytes(source)
        subprocess.run(["py", "-3.14", "-m", "cython", "-3", unit], check=True, timeout=30)
        binary = Path(work) / target.name
        subprocess.run([TOOLS / "bin/gcc.exe", "-DMS_WIN64", "-O3", "-fno-strict-aliasing", "-shared",
                        "-static", "-s", "-Wl,--no-insert-timestamp", f"-I{python}/Include",
                        "-o", binary, unit.with_suffix(".c"), python / "libs/python311.lib"],
                       check=True, timeout=30)
        binary.rename(target)
    return target


if __name__ == "__main__":
    lock = os.open(ART / "s14-cpu.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY)
    try:
        _guard()
        print(build())
        print(build(projection=True))
        print(build(slicer=True))
        print(build(overlap=True))
    finally:
        os.close(lock)
