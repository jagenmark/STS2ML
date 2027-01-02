"""Isolated C++20 fused merge, public slice, inline Bounds check, and flat transfer packer.

Builds into a dedicated temp directory outside the checkout and never modifies schema15/
or schema16/. Keeps schema15/mix.py as the exact reference implementation.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np
import torch

if __package__ and "." in __package__:
    from ..schema15.manifest import LAYOUTS
    from ..schema15.overlap_collect import ForestBlock
    from ..schema15.packed_batch import Level, PublicBatch, Spans, SparseSlice
else:
    from schema15.manifest import LAYOUTS
    from schema15.overlap_collect import ForestBlock
    from schema15.packed_batch import Level, PublicBatch, Spans, SparseSlice

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "native_merge.cpp"
DEFAULT_BUILD_DIR = Path(tempfile.gettempdir()) / "sts2ml-learner-perf-lab-493075bc"
N_LAYOUTS = len(LAYOUTS)

_DTYPE_MAP = (
    np.int32,   # 0: DT_I32
    np.uint16,  # 1: DT_U16
    np.uint8,   # 2: DT_U8
    np.float32, # 3: DT_F32
    np.int64,   # 4: DT_I64
    np.bool_,   # 5: DT_BOOL
)


def _source_hash() -> str:
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]


def extension_path(build_dir: Path | None = None) -> Path:
    root = Path(build_dir or os.environ.get("STS2_LAB_BUILD_DIR", DEFAULT_BUILD_DIR))
    return root / f"_learner_perf_merge-{sys.implementation.cache_tag}-{_source_hash()}.pyd"


def build_extension(build_dir: Path | None = None) -> Path:
    root = Path(build_dir or os.environ.get("STS2_LAB_BUILD_DIR", DEFAULT_BUILD_DIR)).resolve()
    repo_root = HERE.parents[3].resolve()
    if root.is_relative_to(repo_root):
        raise ValueError(f"Refusing to build inside checkout: {root}")
    root.mkdir(parents=True, exist_ok=True)
    dest = extension_path(root)
    if dest.is_file():
        return dest
    runtime = Path(sys.base_prefix) / f"python{sys.version_info.major}{sys.version_info.minor}.dll"
    with tempfile.TemporaryDirectory(dir=root, prefix="build-") as work:
        target = Path(work) / dest.name
        subprocess.run(
            [
                "g++", "-std=c++20", "-O3", "-shared", "-static", "-s",
                "-Wall", "-Wextra", "-Werror",
                "-Wl,--no-insert-timestamp",
                "-I", sysconfig.get_path("include"),
                str(SOURCE.resolve()),
                str(runtime),
                "-o", str(target),
            ],
            cwd=work,
            check=True,
        )
        tmp_dest = root / (dest.name + ".tmp")
        tmp_dest.write_bytes(target.read_bytes())
        tmp_dest.replace(dest)
    return dest


@lru_cache(maxsize=1)
def load_extension(build_dir: str | None = None):
    path = build_extension(Path(build_dir) if build_dir else None)
    spec = importlib.util.spec_from_file_location("_learner_perf_merge", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _contig(a: np.ndarray, dtype) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=dtype)


def pack_block_input(b: ForestBlock) -> tuple:
    levels = tuple(
        (
            _contig(r, np.int64),
            _contig(p, np.int64),
            _contig(c, np.int64),
            _contig(w, np.float32),
        )
        for r, p, c, w in b.levels
    )
    tags = _contig(b.tags, np.int64)
    if tags.ndim != 2:
        raise ValueError("tags must be 2D")
    return (
        levels,
        _contig(b.targets, np.int64),
        _contig(b.links, np.int64),
        _contig(b.offsets, np.int32),
        _contig(b.layouts, np.uint16),
        _contig(b.flags, np.uint8),
        _contig(b.ordinals, np.uint8),
        _contig(b.values, np.float32),
        _contig(b.tag_ids, np.int64),
        tags,
        int(tags.shape[1]),
        _contig(b.prior_ids, np.int64),
        _contig(b.priors, np.float32),
        _contig(b.live, np.int64),
        _contig(b.hist, np.int64),
        _contig(b.act, np.int64),
        _contig(b.refs, np.int64),
        _contig(b.groups, np.int64),
        _contig(b.order, np.int64),
        _contig(b.routes, np.int64),
        _contig(b.scale, np.float32),
        _contig(b.bias, np.float32),
        _contig(b.lengths, np.int64),
        _contig(b.menus, np.int64),
        _contig(b.macro, np.bool_),
        _contig(b.mode, np.int64),
    )


def _view(buf: bytearray, dtype, shape=None) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=dtype)
    return arr.reshape(shape) if shape is not None else arr


def _prefix_i64(values: np.ndarray) -> np.ndarray:
    out = np.empty(len(values) + 1, dtype=np.int64)
    out[0] = 0
    if len(values):
        np.cumsum(values, dtype=np.int64, out=out[1:])
    return out


class NativeMergedBlock(ForestBlock):
    """Writable zero-copy merged ForestBlock with precomputed slice prefix sums.

    Exposes the exact same attributes as schema15.overlap_collect.ForestBlock,
    plus fused C++ public_slice() with inline Bounds.check and optional flat packing.
    """

    def __init__(self, raw: tuple, s16_maps: tuple[np.ndarray, np.ndarray] | None = None):
        (
            raw_levels,
            targets,
            links,
            offsets,
            layouts,
            flags,
            ordinals,
            values,
            tag_ids,
            tags,
            tag_width,
            prior_ids,
            priors,
            live,
            hist,
            act,
            refs,
            groups,
            order,
            routes,
            scale,
            bias,
            lengths,
            menus,
            macro,
            mode,
            total_n,
            _s16,
        ) = raw
        self.levels = [
            (
                _view(r, np.int64),
                _view(p, np.int64),
                _view(c, np.int64),
                _view(w, np.float32),
            )
            for r, p, c, w in raw_levels
        ]
        self.targets = _view(targets, np.int64)
        self.links = _view(links, np.int64)
        self.offsets = _view(offsets, np.int32)
        self.layouts = _view(layouts, np.uint16)
        self.flags = _view(flags, np.uint8)
        self.ordinals = _view(ordinals, np.uint8)
        self.values = _view(values, np.float32)
        self.tag_ids = _view(tag_ids, np.int64)
        self.tags = (
            _view(tags, np.int64, (-1, tag_width))
            if tag_width
            else np.empty((0, 0), np.int64)
        )
        self.prior_ids = _view(prior_ids, np.int64)
        self.priors = _view(priors, np.float32, (-1, 128))
        self.live = _view(live, np.int64)
        self.hist = _view(hist, np.int64)
        self.act = _view(act, np.int64)
        self.refs = _view(refs, np.int64, (-1, 2))
        self.groups = _view(groups, np.int64)
        self.order = _view(order, np.int64)
        self.routes = _view(routes, np.int64)
        self.scale = _view(scale, np.float32)
        self.bias = _view(bias, np.float32)
        self.lengths = _view(lengths, np.int64)
        self.menus = _view(menus, np.int64)
        self.macro = _view(macro, np.bool_)
        self.mode = _view(mode, np.int64)
        self.total_n = int(total_n)
        self.s16_maps = s16_maps
        self._len_off = _prefix_i64(self.lengths)
        self._menu_off = _prefix_i64(self.menus)
        self._packed_cache = None

    def _packed(self) -> tuple:
        if self._packed_cache is None:
            self._packed_cache = pack_block_input(self)
        return self._packed_cache

    def public_fast(self, start: int, end: int) -> PublicBatch:
        """Fused C++ owner slice + forest_plan + Spans + routes + inline Bounds.check."""
        ext = load_extension()
        res = ext.public_slice(
            self._packed(),
            self._len_off,
            self._menu_off,
            int(start),
            int(end),
            N_LAYOUTS,
        )
        (
            sparse_raw,
            tags_b,
            tw,
            priors_b,
            dst_b,
            prior_inv_b,
            plans_raw,
            board_raw,
            menu_raw,
            mem_raw,
            live_b,
            hist_b,
            grp_b,
            scale_b,
            order_b,
            act_b,
            owner_b,
            refs_b,
            bias_b,
            mode_b,
            macro_b,
            act_routes_raw,
            routes_raw,
            extra_raw,
            _n,
        ) = res

        def t(buf, dtype, shape=None):
            return torch.from_numpy(_view(buf, dtype, shape))

        s_off, s_lay, s_flg, s_ord, s_val, s_rows = sparse_raw
        sparse = SparseSlice(
            t(s_off, np.int32),
            t(s_lay, np.uint16),
            t(s_flg, np.uint8),
            t(s_ord, np.uint8),
            t(s_val, np.float32),
            t(s_rows, np.int32),
        )
        levels = tuple(
            Level(
                torch.arange(st, st + cnt, dtype=torch.int64),
                t(par_b, np.int64),
                t(w_b, np.float32),
                t(conn_b, np.int64),
                t(link_b, np.int64),
                t(edg_b, np.int64),
            )
            for st, cnt, par_b, w_b, conn_b, link_b, edg_b in plans_raw
        )

        def make_span(raw_sp):
            off_b, slots_b, valid_b, mx, tot = raw_sp
            return Spans(
                t(off_b, np.int32),
                t(slots_b, np.int64),
                t(valid_b, np.bool_, (int(end) - int(start), int(mx))),
                int(tot),
            )

        tag_inv_b, score_src_b, non_cls_b = extra_raw
        tags = t(tags_b, np.int64, (-1, int(tw))) if tw else torch.empty((0, 0), dtype=torch.int64)
        return PublicBatch(
            sparse,
            tags,
            t(priors_b, np.float32, (-1, 128)),
            t(dst_b, np.int64),
            t(prior_inv_b, np.int64),
            levels,
            make_span(board_raw),
            make_span(menu_raw),
            make_span(mem_raw),
            t(live_b, np.int64),
            t(hist_b, np.int64),
            t(grp_b, np.int64),
            t(scale_b, np.float32),
            t(order_b, np.int64),
            t(act_b, np.int64),
            t(owner_b, np.int64),
            t(refs_b, np.int64, (-1, 2)),
            t(bias_b, np.float32),
            t(mode_b, np.int64),
            t(macro_b, np.bool_),
            (t(act_routes_raw[0], np.int64), t(act_routes_raw[1], np.int64)),
            (t(routes_raw[0], np.int64), t(routes_raw[1], np.int64)),
            t(tag_inv_b, np.int64),
            t(score_src_b, np.int64),
            t(non_cls_b, np.int64),
        )

    def public_flat_into(self, start: int, end: int, flat_buf: bytearray | np.ndarray) -> tuple[int, PublicBatch]:
        """Pack a validated public slice directly into a 256-byte-aligned flat buffer.

        Zeroes every alignment gap inline, eliminating the second copy in Transfers.move().
        Returns (bytes_written, PublicBatch backed by views of flat_buf).
        """
        ext = load_extension()
        written, meta, lvl_meta, span_totals = ext.public_slice(
            self._packed(),
            self._len_off,
            self._menu_off,
            int(start),
            int(end),
            N_LAYOUTS,
            flat_buf,
        )
        base = torch.frombuffer(flat_buf, dtype=torch.uint8)
        it = iter(meta)

        def nxt():
            entry = next(it)
            off, nbytes, dt_code = entry[0], entry[1], entry[2]
            shape = entry[3:]
            dtype = _DTYPE_MAP[dt_code]
            t_dtype = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
            if nbytes == 0:
                return torch.empty(shape, dtype=t_dtype)
            return base.narrow(0, off, nbytes).view(t_dtype).reshape(shape)

        sparse = SparseSlice(nxt(), nxt(), nxt(), nxt(), nxt(), nxt())
        tags = nxt()
        prior = nxt()
        dst = nxt()
        prior_idx = nxt()
        levels = tuple(
            Level(
                torch.arange(st, st + cnt, dtype=torch.int64),
                nxt(),
                nxt(),
                nxt(),
                nxt(),
                nxt(),
            )
            for st, cnt in lvl_meta
        )
        board = Spans(nxt(), nxt(), nxt(), int(span_totals[0]))
        menu = Spans(nxt(), nxt(), nxt(), int(span_totals[1]))
        memory = Spans(nxt(), nxt(), nxt(), int(span_totals[2]))
        live = nxt()
        hist = nxt()
        hist_grp = nxt()
        hist_scale = nxt()
        board_order = nxt()
        act = nxt()
        owner = nxt()
        refs = nxt()
        bias = nxt()
        mode = nxt()
        macro = nxt()
        ar0, ar1 = nxt(), nxt()
        r0, r1 = nxt(), nxt()
        tag_idx = nxt()
        score_src = nxt()
        non_cls = nxt()
        batch = PublicBatch(
            sparse, tags, prior, dst, prior_idx, levels, board, menu, memory,
            live, hist, hist_grp, hist_scale, board_order, act, owner, refs,
            bias, mode, macro, (ar0, ar1), (r0, r1), tag_idx, score_src, non_cls,
        )
        return int(written), batch


def merge_native(blocks, ids, *, want_s16: bool = False) -> NativeMergedBlock:
    """Drop-in C++20 replacement for schema15.mix.merge()."""
    ext = load_extension()
    packed = tuple(pack_block_input(b) for b in blocks)
    ids_c = np.ascontiguousarray(ids, dtype=np.int64)
    raw = ext.merge_blocks(packed, ids_c, bool(want_s16))
    s16_maps = None
    if want_s16:
        ctx_b, act_b = raw[27]
        s16_maps = (_view(ctx_b, np.int64), _view(act_b, np.int64))
    return NativeMergedBlock(raw, s16_maps=s16_maps)


def _decode_public_tuple(res: tuple) -> PublicBatch:
    (
        sparse_raw,
        tags_b,
        tw,
        priors_b,
        dst_b,
        prior_inv_b,
        plans_raw,
        board_raw,
        menu_raw,
        mem_raw,
        live_b,
        hist_b,
        grp_b,
        scale_b,
        order_b,
        act_b,
        owner_b,
        refs_b,
        bias_b,
        mode_b,
        macro_b,
        act_routes_raw,
        routes_raw,
        extra_raw,
        total_n,
    ) = res

    def t(buf, dtype, shape=None):
        return torch.from_numpy(_view(buf, dtype, shape))

    s_off, s_lay, s_flg, s_ord, s_val, s_rows = sparse_raw
    sparse = SparseSlice(
        t(s_off, np.int32),
        t(s_lay, np.uint16),
        t(s_flg, np.uint8),
        t(s_ord, np.uint8),
        t(s_val, np.float32),
        t(s_rows, np.int32),
    )
    levels = tuple(
        Level(
            torch.arange(st, st + cnt, dtype=torch.int64),
            t(par_b, np.int64),
            t(w_b, np.float32),
            t(conn_b, np.int64),
            t(link_b, np.int64),
            t(edg_b, np.int64),
        )
        for st, cnt, par_b, w_b, conn_b, link_b, edg_b in plans_raw
    )

    def make_span(raw_sp):
        off_b, slots_b, valid_b, mx, tot = raw_sp
        return Spans(
            t(off_b, np.int32),
            t(slots_b, np.int64),
            t(valid_b, np.bool_, (int(total_n), int(mx))),
            int(tot),
        )

    tag_inv_b, score_src_b, non_cls_b = extra_raw
    tags = t(tags_b, np.int64, (-1, int(tw))) if tw else torch.empty((0, 0), dtype=torch.int64)
    return PublicBatch(
        sparse,
        tags,
        t(priors_b, np.float32, (-1, 128)),
        t(dst_b, np.int64),
        t(prior_inv_b, np.int64),
        levels,
        make_span(board_raw),
        make_span(menu_raw),
        make_span(mem_raw),
        t(live_b, np.int64),
        t(hist_b, np.int64),
        t(grp_b, np.int64),
        t(scale_b, np.float32),
        t(order_b, np.int64),
        t(act_b, np.int64),
        t(owner_b, np.int64),
        t(refs_b, np.int64, (-1, 2)),
        t(bias_b, np.float32),
        t(mode_b, np.int64),
        t(macro_b, np.bool_),
        (t(act_routes_raw[0], np.int64), t(act_routes_raw[1], np.int64)),
        (t(routes_raw[0], np.int64), t(routes_raw[1], np.int64)),
        t(tag_inv_b, np.int64),
        t(score_src_b, np.int64),
        t(non_cls_b, np.int64),
    )


def _decode_flat_tuple(written: int, meta: list, lvl_meta: tuple, span_totals: tuple, flat_buf) -> tuple[int, PublicBatch]:
    base = torch.frombuffer(flat_buf, dtype=torch.uint8)
    it = iter(meta)

    def nxt():
        entry = next(it)
        off, nbytes, dt_code = entry[0], entry[1], entry[2]
        shape = entry[3:]
        dtype = _DTYPE_MAP[dt_code]
        t_dtype = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
        if nbytes == 0:
            return torch.empty(shape, dtype=t_dtype)
        return base.narrow(0, off, nbytes).view(t_dtype).reshape(shape)

    sparse = SparseSlice(nxt(), nxt(), nxt(), nxt(), nxt(), nxt())
    tags = nxt()
    prior = nxt()
    dst = nxt()
    prior_idx = nxt()
    levels = tuple(
        Level(torch.arange(st, st + cnt, dtype=torch.int64), nxt(), nxt(), nxt(), nxt(), nxt())
        for st, cnt in lvl_meta
    )
    board = Spans(nxt(), nxt(), nxt(), int(span_totals[0]))
    menu = Spans(nxt(), nxt(), nxt(), int(span_totals[1]))
    memory = Spans(nxt(), nxt(), nxt(), int(span_totals[2]))
    live, hist, hist_grp, hist_scale, board_order = nxt(), nxt(), nxt(), nxt(), nxt()
    act, owner, refs, bias, mode, macro = nxt(), nxt(), nxt(), nxt(), nxt(), nxt()
    ar0, ar1, r0, r1 = nxt(), nxt(), nxt(), nxt()
    tag_idx, score_src, non_cls = nxt(), nxt(), nxt()
    batch = PublicBatch(
        sparse, tags, prior, dst, prior_idx, levels, board, menu, memory,
        live, hist, hist_grp, hist_scale, board_order, act, owner, refs,
        bias, mode, macro, (ar0, ar1), (r0, r1), tag_idx, score_src, non_cls,
    )
    return int(written), batch


class NativeMergedHandle:
    """Persistent C++ merged group handle with zero per-slice buffer reparsing or mallocs.

    Supports both single contiguous slices and arbitrary non-adjacent (start, end) pairs
    for zero-GPU-cat same-group microbatch pairing (1024 / 2048 / 4096).
    """

    def __init__(self, cap, s16_maps=None):
        self._cap = cap
        self.s16_maps = s16_maps

    def public_slice(self, start: int, end: int) -> PublicBatch:
        return self.public_ranges(((int(start), int(end)),))

    def public_ranges(self, ranges) -> PublicBatch:
        res = load_extension().handle_public_ranges(self._cap, tuple(ranges), N_LAYOUTS)
        return _decode_public_tuple(res)

    def public_flat_into(self, start: int, end: int, flat_buf) -> tuple[int, PublicBatch]:
        return self.public_ranges_flat_into(((int(start), int(end)),), flat_buf)

    def public_ranges_flat_into(self, ranges, flat_buf) -> tuple[int, PublicBatch]:
        written, meta, lvl_meta, span_totals = load_extension().handle_public_ranges(
            self._cap, tuple(ranges), N_LAYOUTS, flat_buf
        )
        return _decode_flat_tuple(written, meta, lvl_meta, span_totals, flat_buf)


def create_merged_handle(blocks, ids, *, want_s16: bool = False) -> NativeMergedHandle:
    """Single-pass C++20 merge directly into a persistent reusable MergedState capsule."""
    ext = load_extension()
    packed = tuple(pack_block_input(b) for b in blocks)
    ids_c = np.ascontiguousarray(ids, dtype=np.int64)
    cap, s16_raw = ext.create_merged_handle(packed, ids_c, bool(want_s16))
    s16_maps = None
    if want_s16 and s16_raw is not None:
        s16_maps = (_view(s16_raw[0], np.int64), _view(s16_raw[1], np.int64))
    return NativeMergedHandle(cap, s16_maps=s16_maps)


def merge_s16_base_only(blocks, keys, ids, *, validate_fn=None):
    """Accelerate S16 forest.merge() base DAG merge + owner index maps.

    Reuses S16's existing public_codec.gather_rows / dense_rows without duplicating them.
    If validate_fn is supplied, calls it once per block (caller controls deduplication policy).
    """
    if validate_fn is not None:
        blocks = tuple(validate_fn(b, k) for b, k in zip(blocks, keys, strict=True))
    merged_base = merge_native([b.base for b in blocks], ids, want_s16=True)
    ctx_ids, act_ids = merged_base.s16_maps
    return merged_base, ctx_ids, act_ids
