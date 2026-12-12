"""Write Schema 13 byte documents without joining an entire lane group in RAM."""

from collections import deque
from dataclasses import dataclass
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


def _documents(archive, name, docs, *, packed=False):
    offsets = np.cumsum([0, *map(len, docs)], dtype=np.int64)
    with archive.open(name + ".npy", "w", force_zip64=True) as fp:
        np.lib.format.write_array_header_1_0(
            fp, dict(descr="|u1", fortran_order=False, shape=(int(offsets[-1]),))
        )
        if packed:
            # Sparse rows and actions are already bytes. Bound each join by
            # the recorded offsets. A single oversized document writes as is.
            start = 0
            while start < len(docs):
                end = int(offsets.searchsorted(offsets[start] + 256 * 1024, side="right")) - 1
                end = max(start + 1, end)
                fp.write(b"".join(docs[start:end]))
                start = end
            return offsets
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
            xo = _documents(archive, "sx", [row[0].data for row in rows], packed=True)
        else:
            xo = _documents(archive, "x", [row[0] for row in rows])
        ao = _documents(archive, "a", [doc for row in rows for doc in row[1]], packed=sparse)
        for name, value in dict(xo=xo, ao=ao, **arrays).items():
            with archive.open(name + ".npy", "w", force_zip64=True) as fp:
                a = np.asanyarray(value)
                # NumPy's generic ZIP path makes a temporary bytes object
                # per block. Contiguous primitive arrays can use their buffer.
                if (sparse and type(a) is np.ndarray and a.flags.c_contiguous and a.size
                        and a.dtype.kind in "biufSU" and not a.dtype.metadata):
                    np.lib.format.write_array_header_1_0(fp, np.lib.format.header_data_from_array_1_0(a))
                    fp.write(memoryview(a).cast("B"))
                else:
                    np.lib.format.write_array(fp, a, allow_pickle=False)


class ShardMap(mmap.mmap):
    """Named local Windows mapping with the file interface needed by ZipFile."""

    def write(self, data):
        if self.tell() + memoryview(data).nbytes > len(self):
            raise OSError("NPZ exceeds the shared mapping")
        return super().write(data)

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
            released += mapping.published_size
            mapping.close()
        return released

    def close(self):
        self.begin(keep_latest=False)

    def save(self, path, rows, **arrays):
        from sparse_wire import SparseBoard

        # Macro rows must remain dense until auxiliary labels have been collected.
        rows = [r if isinstance(r[0], SparseBoard) else (SparseBoard.pack(r[0]), *r[1:]) for r in rows]
        # ZIP_STORED writes the payload verbatim. Allow 32 KiB for the
        # small NPY headers and directory. Readers see only the actual NPZ.
        # If the header budget ever changes, the disk path has no such limit.
        actions = sum(len(doc) for row in rows for doc in row[1])
        offsets = 8 * (len(rows) + sum(len(row[1]) for row in rows) + 2)
        boards = sum(len(row[0].data) for row in rows)
        capacity = boards + actions + offsets + sum(np.asarray(v).nbytes for v in arrays.values()) + 32 * 1024
        name = "Local\\sts2-shard-" + uuid.uuid4().hex
        try:
            mapping = ShardMap(-1, capacity, tagname=name)
            try:
                save_shard(mapping, rows, sparse=True, **arrays)
                size = mapping.published_size = mapping.tell()
                mapping.seek(0)
            except BaseException:
                mapping.close()
                raise
        except OSError:
            temp = path.with_suffix(".tmp.npz")
            save_shard(temp, rows, sparse=True, **arrays)
            size = temp.stat().st_size
            temp.replace(path)
            shared = None
        else:
            self.pending.append(mapping)
            shared = dict(name=name, size=size)
        raw_size = size + sum(row[0].raw_size for row in rows) - boards
        return dict(shared=shared, size=size, raw_size=raw_size)


def _stored_bytes(source, archive, name):
    """Locate a stored 1-D byte array after validating its ZIP and NPY headers."""
    info = archive.zip.getinfo(name + ".npy")
    if info.compress_type != ZIP_STORED or info.flag_bits & 1:
        return None
    # The caller owns the source exclusively. The current position before
    # any buffered member reads is the start of the NPY header.
    with archive.zip.open(info) as member:
        offset = source.tell()
        if np.lib.format.read_magic(member) != (1, 0):
            return None
        shape, _, dtype = np.lib.format.read_array_header_1_0(member)
        header = member.tell()
    if dtype != np.uint8 or shape != (info.file_size - header,) or not shape[0]:
        return None
    return info, offset, header


def read_boards(source, archive):
    """Map the actor's uncompressed x.npy until the last training row is released."""
    member = _stored_bytes(source, archive, "x")
    if member is None:
        return archive["x"]
    info, offset, header = member
    raw = np.memmap(source, dtype=np.uint8, mode="r", offset=offset, shape=(info.file_size,))
    if crc32(raw) != info.CRC:
        raise BadZipFile("Bad CRC-32 for x.npy")
    return raw[header:]


def _validate_offsets(offsets, size):
    if (offsets.ndim != 1 or offsets.dtype.kind not in "iu" or not len(offsets)
            or offsets[0] != 0 or offsets[-1] != size or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("Invalid document offsets")


def read_documents(source, archive, name, offsets):
    """Copy each sparse document once, without retaining an exported mapping view."""
    member = _stored_bytes(source, archive, name) if isinstance(source, mmap.mmap) else None
    if member is None:
        return [bytes(doc) for doc in document_views(archive[name], offsets)]
    info, offset, header = member
    _validate_offsets(offsets, info.file_size - header)
    with memoryview(source)[offset:offset + info.file_size] as raw:
        if len(raw) != info.file_size or crc32(raw) != info.CRC:
            raise BadZipFile(f"Bad CRC-32 for {name}.npy")
    start = offset + header
    positions = offsets.tolist()
    return [source[start + i:start + j] for i, j in zip(positions, positions[1:])]


def document_views(data, offsets):
    """Keep the original NPZ member alive through read-only row slices."""
    buf = memoryview(data).toreadonly()
    if data.ndim != 1 or data.dtype != np.uint8:
        raise ValueError("Invalid byte document array")
    _validate_offsets(offsets, len(buf))
    return [buf[a:b] for a, b in zip(offsets, offsets[1:])]
