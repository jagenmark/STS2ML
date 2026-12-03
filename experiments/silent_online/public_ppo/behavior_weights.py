"""Publish an ordinary Schema 11 checkpoint with aligned, mappable raw tensors."""

import hashlib
import mmap
import os
import struct
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np


class HashingWriter:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.offset = 0

    def write(self, data):
        count = self.stream.write(data)
        self.digest.update(data)
        self.offset += count
        return count

    def flush(self):
        self.stream.flush()


def file_identity(stat):
    # On Windows the 3.11 learner gets a 32-bit volume serial while 3.14 can get 64 bits.
    device = stat.st_dev & 0xFFFFFFFF if os.name == "nt" else stat.st_dev
    return [device, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def publish(path, raw, ema):
    """Write and hash the same byte stream, and index only its raw weights."""
    temp = path.with_suffix(".tmp.npz")
    arrays = {}
    with temp.open("wb") as stream:
        writer = HashingWriter(stream)
        with ZipFile(writer, "w", compression=ZIP_STORED) as archive:
            for name, value in {**raw, **ema}.items():
                value = np.asarray(value, order="C")
                entry = ZipInfo(f"{name}.npy")
                # Align the NPY header within the archive. NPY aligns its array relative to that header.
                entry.CRC = entry.compress_size = 0
                header_size = len(entry.FileHeader(zip64=True)) + 4
                padding = (-(writer.offset + header_size)) % 64
                entry.extra = struct.pack("<HH", 0xA11E, padding) + bytes(padding)
                with archive.open(entry, "w", force_zip64=True) as member:
                    np.lib.format.write_array_header_1_0(member, {
                        "descr": np.lib.format.dtype_to_descr(value.dtype),
                        "fortran_order": False,
                        "shape": value.shape,
                    })
                    if name in raw:
                        arrays[name] = [writer.offset, list(value.shape), value.dtype.str]
                    member.write(memoryview(value).cast("B"))
    digest = writer.digest.hexdigest()
    temp.replace(path)
    return dict(sha=digest, file=file_identity(path.stat()), arrays=arrays)


def open_shared(path):
    if os.name != "nt":
        return path.open("rb")

    # A worker may still hold the previous mapping when the supervisor unlinks it.
    import ctypes as c
    import msvcrt

    open_file = c.WinDLL("kernel32", use_last_error=True).CreateFileW
    open_file.argtypes = [c.c_wchar_p, c.c_uint32, c.c_uint32, c.c_void_p,
                          c.c_uint32, c.c_uint32, c.c_void_p]
    open_file.restype = c.c_void_p
    generic_read, share_read_delete, open_existing, normal = 0x80000000, 5, 3, 0x80
    handle = open_file(str(path), generic_read, share_read_delete, None, open_existing, normal, None)
    if handle == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    return os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY), "rb")


def read_view(path, expected_sha, view):
    if view["sha"] != expected_sha:
        raise ValueError(f"Invalid behavior view SHA for {path.name}")
    with open_shared(path) as stream:
        if file_identity(os.fstat(stream.fileno())) != view["file"]:
            raise ValueError(f"Behavior checkpoint changed after publication: {path.name}")
        mapped = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
    return {name: np.ndarray(shape, dtype=dtype, buffer=mapped, offset=offset)
            for name, (offset, shape, dtype) in view["arrays"].items()}
