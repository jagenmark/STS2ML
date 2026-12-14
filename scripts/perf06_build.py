"""Build the opt-in PERF-06 actor extension in a fresh private folder only."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

from perf06_bench import setup, digest


def build(folder, guard):
    from schema14_cpu import source, private_dir
    from schema14_native_build import TOOLS

    path = private_dir(folder)
    name, code = source()
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if suffix != ".cp311-win_amd64.pyd":
        raise RuntimeError("Use the Windows CPU venv")
    target = path / (name + suffix)
    report = path / "cpu.json"
    if report.exists() or target.exists():
        raise FileExistsError("Use a new private folder, never replace an extension")
    python = Path(sys.base_prefix)
    with tempfile.TemporaryDirectory(dir=path) as work:
        unit = Path(work) / (name + ".pyx")
        unit.write_bytes(code)
        # One CPU and inherited affinity. Never compete with a running learner.
        for args in (["py", "-3.14", "-B", "-m", "cython", "-3", unit],
                     [TOOLS/"bin/gcc.exe", "-DMS_WIN64", "-O3", "-fno-strict-aliasing", "-shared",
                      "-static", "-s", "-Wl,--no-insert-timestamp", f"-I{python}/Include",
                      "-o", Path(work)/target.name, unit.with_suffix(".c"), python/"libs/python311.lib"]):
            guard()
            subprocess.run(args, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS, check=True, timeout=30)
        guard()
        (Path(work) / target.name).rename(target)
        with report.open("x", encoding="utf-8") as file:
            json.dump(dict(binary=target.name, sha256=digest(target)), file)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    check, _ = setup()
    print(build(args.folder, check))
