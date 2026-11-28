"""Build the optional combat kernels on Windows with GCC and Cython 3.2.4.

Run with the same CPython interpreter used for evaluation.
"""

import argparse
from pathlib import Path
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gcc", default="gcc")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.implementation.name != "cpython":
        parser.error("This build command requires Windows CPython")

    import Cython

    if Cython.__version__ != "3.2.4":
        parser.error("Install Cython==3.2.4 into this interpreter")

    package = Path(__file__).resolve().parents[1] / "src/sts2rl/combat_search_v2"
    base = Path(sys.base_prefix)
    version = sysconfig.get_config_var("py_version_nodot")
    library = base / "libs" / f"python{version}.lib"
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    flags = ("-shared", "-O2", "-fno-fast-math", "-ffp-contract=off")
    with TemporaryDirectory(dir=package) as folder:
        staged = []
        for stem in ("_state_kernels", "_feature_kernels"):
            module = stem + "_cy"
            c_file = Path(folder) / f"{module}.c"
            binary = Path(folder) / f"{module}{suffix}"
            subprocess.run([
                sys.executable, "-m", "cython", "-3", "--module-name",
                f"sts2rl.combat_search_v2.{module}", "-o", str(c_file),
                str(package / f"{stem}.py"),
            ], check=True)
            subprocess.run([
                args.gcc, *flags, "-I", sysconfig.get_path("include"), str(c_file),
                str(library), "-o", str(binary),
            ], check=True)
            staged.append(binary)
        for binary in staged:
            binary.replace(package / binary.name)
            print(f"Built {binary.name}")


if __name__ == "__main__":
    main()
