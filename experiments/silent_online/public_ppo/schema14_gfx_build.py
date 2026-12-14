"""Compile a private, source-keyed gfx1201 device program without initializing a GPU."""
import ctypes as C
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SDK = ROOT / ".venv/rocm/Lib/site-packages/_rocm_sdk_core/bin"
BUNDLE = ROOT / "artifacts/perf07-gfx1201-20261214"
SOURCE = HERE / "schema14_gfx.hip"
OPTIONS = (b"--gpu-architecture=gfx1201", b"-O3", b"-ffp-contract=off", b"-fno-fast-math")
PACKER_SHA = "e6160fc049948fc30dc5a9cfe3e83e57c3b977af78c05533d392eeb4d103cc73"
PROGRAM_SHA = "c32e8993c22d0bd1863ccbc3d8e183dd6a5bdea056a4d802e95335e0251aac4f"


def packer_name():
    code = (HERE / "schema14_gfx_pack.pyx").read_bytes()
    return "_schema14_gfx_pack_" + hashlib.sha256(code).hexdigest()[:16]


def check_deployment(folder):
    """Only enable the exact host and device programs exercised in the private trial."""
    root = Path(folder).resolve(strict=True)
    if root != BUNDLE.resolve(strict=True) or root.parent != ROOT / "artifacts":
        raise ValueError("Unexpected desktop GPU deployment")
    extension = root / (packer_name() + sysconfig.get_config_var("EXT_SUFFIX"))
    for path, digest in ((extension, PACKER_SHA), (binary(root), PROGRAM_SHA)):
        if (path.resolve(strict=True).parent != root
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
            raise ValueError("Changed desktop GPU program or packer")
    return root


def packer(folder, *, build=False):
    """Isolate the public request encoder from both active wire bundles."""
    code = (HERE / "schema14_gfx_pack.pyx").read_bytes()
    name = packer_name()
    target = Path(folder) / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    if build and not target.exists():
        from schema14_native_build import TOOLS
        if sys.version_info[:2] != (3, 11) or os.name != "nt":
            raise RuntimeError("Expected Windows CPU Python 3.11")
        python = Path(sys.base_prefix)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            unit = Path(temp) / (name + ".pyx")
            unit.write_bytes(code)
            subprocess.run(["py", "-3.14", "-B", "-m", "cython", "-3", unit], check=True, timeout=30)
            output = Path(temp) / target.name
            subprocess.run([TOOLS / "bin/gcc.exe", "-DMS_WIN64", "-O3", "-fno-strict-aliasing",
                            "-shared", "-static", "-s", "-Wl,--no-insert-timestamp",
                            f"-I{python}/Include", "-o", output, unit.with_suffix(".c"),
                            python / "libs/python311.lib"], check=True, timeout=60)
            output.rename(target)
    if not target.is_file():
        raise FileNotFoundError(target)
    spec = importlib.util.spec_from_file_location(name, target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def binary(folder):
    digest = hashlib.sha256(SOURCE.read_bytes() + b"\0".join(OPTIONS)).hexdigest()
    return Path(folder) / ("public-" + digest[:20] + ".hsaco")


def compile_program(folder):
    """Keep the caller's guard, affinity and environment. Never replace a loaded program."""
    target = binary(folder)
    if target.exists():
        raise FileExistsError(target)
    with os.add_dll_directory(str(SDK)):
        rtc = C.WinDLL(str(SDK / "hiprtc0716.dll"))

        def check(status):
            if status != 0:
                raise RuntimeError(f"hiprtc failed with status {status}")

        program = C.c_void_p()
        check(rtc.hiprtcCreateProgram(C.byref(program), SOURCE.read_bytes(), SOURCE.name.encode(),
                                      0, None, None))
        try:
            args = (C.c_char_p * len(OPTIONS))(*OPTIONS)
            status = rtc.hiprtcCompileProgram(program, len(args), args)
            size = C.c_size_t()
            check(rtc.hiprtcGetProgramLogSize(program, C.byref(size)))
            if size.value > 1:
                log = C.create_string_buffer(size.value)
                check(rtc.hiprtcGetProgramLog(program, log))
                print(log.value.decode())
            check(status)
            check(rtc.hiprtcGetCodeSize(program, C.byref(size)))
            code = C.create_string_buffer(size.value)
            check(rtc.hiprtcGetCode(program, code))
            with target.open("xb") as file:
                file.write(code.raw)
            return target
        finally:
            check(rtc.hiprtcDestroyProgram(C.byref(program)))
