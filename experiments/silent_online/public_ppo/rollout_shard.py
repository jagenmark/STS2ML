"""Write Schema 13 byte documents without joining an entire lane group in RAM."""

from collections import deque
from dataclasses import dataclass
import io
import mmap
import uuid
from zipfile import BadZipFile, ZipFile, ZIP_STORED
from zlib import crc32

try:
    from compression import zstd as codec
    LEVEL = -3
except ImportError:  # Python < 3.14
    import zlib as codec
    LEVEL = 1

import numpy as np


@dataclass(frozen=True, slots=True)
class CompressedBoard:
    size: int
    data: bytes

    def __len__(self):
        return self.size

    @classmethod
    def pack(cls, board):
        return cls(len(board), codec.compress(board, level=LEVEL))

    def unpack(self):
        board = codec.decompress(self.data)
        if len(board) != self.size:
            raise ValueError("Invalid compressed board length")
        return board


@dataclass(frozen=True, slots=True)
class TrainingBoard:
    """Keep only the metadata needed outside a learner minibatch uncompressed."""
    board: CompressedBoard
    counts: tuple
    phase: int

    @classmethod
    def pack(cls, raw):
        from schema13_features import decode

        _, groups, history, board = decode(raw)
        return cls(CompressedBoard.pack(raw), (len(groups), len(history)), int(board["ids"][0, 0]))


def expand_row(row):
    from sparse_wire import SparseBoard

    state = row[0]
    if isinstance(state, SparseBoard):
        return (state.unpack(), *row[1:])
    return (state.board.unpack(), *row[1:]) if isinstance(state, TrainingBoard) else row


def _documents(archive, name, docs):
    offsets = np.cumsum([0, *map(len, docs)], dtype=np.int64)
    with archive.open(name + ".npy", "w", force_zip64=True) as fp:
        np.lib.format.write_array_header_1_0(
            fp, dict(descr="|u1", fortran_order=False, shape=(int(offsets[-1]),))
        )
        # A single host can publish six large shards at the same time. Bound
        # transient storage per writer, while still coalescing tiny actions.
        chunk = bytearray()
        for doc in docs:
            if isinstance(doc, CompressedBoard):
                doc = doc.unpack()
            if len(chunk) + len(doc) > 1024 * 1024:
                fp.write(chunk)
                chunk.clear()
            if len(doc) >= 1024 * 1024:
                fp.write(doc)
            else:
                chunk.extend(doc)
        if chunk:
            fp.write(chunk)
    return offsets


def save_shard(path, rows, *, sparse=False, **arrays):
    with ZipFile(path, "w") as archive:
        if sparse:
            xo = _documents(archive, "sx", [row[0].data for row in rows])
        else:
            xo = _documents(archive, "x", [row[0] for row in rows])
        ao = _documents(archive, "a", [doc for row in rows for doc in row[1]])
        for name, value in dict(xo=xo, ao=ao, **arrays).items():
            with archive.open(name + ".npy", "w", force_zip64=True) as fp:
                np.lib.format.write_array(fp, np.asanyarray(value), allow_pickle=False)


class ShardMap(mmap.mmap):
    """Named local Windows mapping with the file interface needed by ZipFile."""

    def seekable(self):
        return True


def shard_source(path, shared):
    if shared is None:
        return open(path, "rb")
    return ShardMap(-1, shared["size"], tagname=shared["name"], access=mmap.ACCESS_READ)


class ShardPublisher:
    """Own ephemeral shards until the supervisor has consumed them.

    With one-generation overlap, dispatch of n proves the learner finished
    n-2. The learner materializes its own verified NPZ members before ack.
    No names or handles enter a checkpoint.
    """

    def __init__(self):
        self.pending = deque()

    def begin(self, *, keep_latest=True):
        """Release acknowledged mappings, retaining one for an overlapping update."""
        released = 0
        while len(self.pending) > int(keep_latest):
            mapping = self.pending.popleft()
            released += len(mapping)
            mapping.close()
        return released

    def close(self):
        self.begin(keep_latest=False)

    def save(self, path, rows, **arrays):
        from sparse_wire import SparseBoard

        # Macro rows must remain dense until auxiliary labels have been collected.
        rows = [r if isinstance(r[0], SparseBoard) else (SparseBoard.pack(r[0]), *r[1:]) for r in rows]
        with io.BytesIO() as buf:
            save_shard(buf, rows, sparse=True, **arrays)
            size = buf.tell()
            raw_size = size + sum(r[0].raw_size - len(r[0].data) for r in rows)
            name = "Local\\sts2-shard-" + uuid.uuid4().hex
            with buf.getbuffer() as data:
                try:
                    mapping = ShardMap(-1, size, tagname=name)
                except OSError:
                    # Preserve the same sparse representation and CRC checks.
                    temp = path.with_suffix(".tmp.npz")
                    temp.write_bytes(data)
                    temp.replace(path)
                    return dict(shared=None, size=size, raw_size=raw_size)
                self.pending.append(mapping)
                mapping[:] = data
        return dict(shared=dict(name=name, size=size), size=size, raw_size=raw_size)


def read_boards(source, archive):
    """Map the actor's uncompressed x.npy until the last training row is released."""
    info = archive.zip.getinfo("x.npy")
    if info.compress_type != ZIP_STORED or info.flag_bits & 1:
        return archive["x"]
    # ZipFile validates the local header (including ZIP64 extras) on open.
    # The caller owns this file exclusively. Before any buffered member reads,
    # the underlying file position is the start of the NPY member.
    with archive.zip.open(info) as member:
        offset = source.tell()
        if np.lib.format.read_magic(member) != (1, 0):
            return archive["x"]
        shape, _, dtype = np.lib.format.read_array_header_1_0(member)
        header = member.tell()
    if dtype != np.uint8 or shape != (info.file_size - header,) or not shape[0]:
        return archive["x"]
    raw = np.memmap(source, dtype=np.uint8, mode="r", offset=offset, shape=(info.file_size,))
    if crc32(raw) != info.CRC:
        raise BadZipFile("Bad CRC-32 for x.npy")
    return raw[header:]


def document_views(data, offsets):
    """Keep the original NPZ member alive through read-only row slices."""
    buf = memoryview(data).toreadonly()
    if data.ndim != 1 or data.dtype != np.uint8:
        raise ValueError("Invalid byte document array")
    if (offsets.ndim != 1 or offsets.dtype.kind not in "iu" or not len(offsets)
            or offsets[0] != 0 or offsets[-1] != len(buf) or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("Invalid document offsets")
    return [buf[a:b] for a, b in zip(offsets, offsets[1:])]
