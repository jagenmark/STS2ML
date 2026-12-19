"""Private numeric rollout format. Only validated public inputs enter the actor."""
from dataclasses import replace
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sysconfig

import numpy as np

from schema14_rows import decision_mode
from schema14_tensor import _encode, history_layout, history_plan


def projection_source():
    here = Path(__file__).parent
    source = ((here / "schema14_public.py").read_bytes() + b"\n" +
              (here / "schema14_matrix.pyx").read_bytes())
    return "_schema14_public_" + hashlib.sha256(source).hexdigest()[:16], source


@lru_cache(maxsize=1)
def projection():
    name, _ = projection_source()
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    binary = Path(__file__).resolve().parents[3] / "artifacts/schema14-wire-py311" / (name + suffix)
    if not binary.is_file():
        return None
    spec = importlib.util.spec_from_file_location(name, binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Encoder:
    """Share repeated immutable record encodings within one frozen vocabulary."""
    layout = staticmethod(history_layout)
    layout_arrays = None

    def __init__(self, vocab):
        # No row, lookup table or trained activation crosses vocabularies.
        vocab = dict(vocab)
        @lru_cache(maxsize=8192)
        def record(items):
            return next(_encode([dict(items)], vocab))
        self.record = record
        self.compiled = projection()
        self._last_flat = None
        if self.compiled is not None:
            pack = self.compiled.PackedRow
            self.packed_record = lru_cache(maxsize=8192)(
                lambda items: pack(next(_encode([dict(items)], vocab))))

    def _matrix(self, records):
        if self.compiled is not None:
            return self.compiled.matrix(records, self.packed_record)
        rows = [self.record(tuple(row.items())) for row in records]
        width = max(map(len, rows))
        ids = np.zeros((len(rows), width), dtype=np.int64)
        weights = np.zeros(ids.shape, dtype=np.float32)
        for i, row in enumerate(rows):
            ids[i, :len(row)], weights[i, :len(row)] = zip(*row)
        return ids, weights

    def __call__(self, public, menu):
        t, n = len(public["records"]), len(menu["records"])
        if (not t or not n or type(public["macro"]) is not bool
                or len(menu["bindings"]) != n or len(menu["refs"]) != n):
            raise ValueError("Invalid public menu")
        la = self.layout_arrays
        if la is not None:
            ordered, history_age, refs = la(public, menu)
        else:
            ordered, age, mapped = self.layout(public, menu)
            refs = np.asarray(mapped, dtype=np.int64)
            if refs.shape != (n, 2):
                raise ValueError("Expected two action references")
            history_age = np.array([age], dtype=np.int64)
        mwf = getattr(self.compiled, "matrix_with_flat", None) if self.compiled is not None else None
        if mwf is not None:
            ids, weights, p_fids, p_fw, p_len = mwf(ordered, self.packed_record)
            actions, aw, a_fids, a_fw, a_len = mwf(menu["records"], self.packed_record)
            self._last_flat = ((p_fids, p_fw, p_len), (a_fids, a_fw, a_len, actions.shape))
        else:
            ids, weights = self._matrix(ordered)
            actions, aw = self._matrix(menu["records"])
            self._last_flat = None
        return dict(history_age=history_age, public_ids=ids[None], public_weights=weights[None],
                    action_ids=actions, action_weights=aw, refs=refs,
                    valid=np.ones((1, t), bool), owner=np.zeros(n, np.int64),
                    macro=np.array([public["macro"]]), mode=np.array([decision_mode(public)], np.int64))


def compact(obs, batch, *, flat=None):
    # The binding index is local to this exact ordered menu. Host commands have
    # already executed. Keep no simulator objects or learned activations.
    if flat is not None:
        pub_flat, act_flat = flat
        packed = dict(history_age=batch["history_age"], refs=batch["refs"],
                      macro=batch["macro"], _flat_pub=pub_flat, _flat_act=act_flat)
    else:
        packed = batch
    if int(batch["mode"][0]) != decision_mode(obs.public):
        raise ValueError("Packed decision mode mismatch")
    return replace(obs, public=dict(macro=obs.public["macro"], mode=decision_mode(obs.public), packed=packed),
                   actions=dict(bindings=range(len(batch["refs"]))))


def gather(observations, *, sparse=False):
    """Match the reference's local padding and reduction order for every microbatch."""
    import torch
    batches = [o.public["packed"] for o in observations]
    if "lengths" in batches[0]:
        return _flat(observations, batches, sparse)
    b = len(batches)
    t = max(x["public_ids"].shape[1] for x in batches)
    f = max(x["public_ids"].shape[2] for x in batches)
    a = max(x["action_ids"].shape[1] for x in batches)
    n = sum(len(x["refs"]) for x in batches)
    data = dict(history_age=np.zeros((b,t), np.int64), public_ids=np.zeros((b,t,f), np.int64), public_weights=np.zeros((b,t,f), np.float32),
                action_ids=np.zeros((n,a), np.int64), action_weights=np.zeros((n,a), np.float32),
                owner=np.empty(n, np.int64), refs=np.empty((n,2), np.int64),
                valid=np.zeros((b,t), bool), macro=np.empty(b, bool),
                mode=np.array([decision_mode(o.public) for o in observations], np.int64))
    start = 0
    for i, x in enumerate(batches):
        _, length, fields = x["public_ids"].shape
        size, width = x["action_ids"].shape
        end = start + size
        for key in ("public_ids", "public_weights"):
            data[key][i, :length, :fields] = x[key][0]
        for key in ("action_ids", "action_weights"):
            data[key][start:end, :width] = x[key]
        data["valid"][i, :length] = True
        data["history_age"][i, :length] = x["history_age"][0]
        data["macro"][i] = x["macro"][0]
        data["owner"][start:end] = i
        data["refs"][start:end] = x["refs"]
        start = end
    if sparse:
        counts = np.bincount(data["owner"], minlength=b)
        stride = int(counts.max())
        # Pad queries within their owner, keeping one K/V memory per board.
        if stride * b <= 8 * n:
            local = np.arange(n) - np.repeat(counts.cumsum() - counts, counts)
            data["query_slot"] = data["owner"] * stride + local
            data["query_grid"] = np.zeros((b, stride), dtype=bool)
        # One bag per public record, including empty padding records. Build
        # offsets on CPU to avoid a synchronizing nonzero on the accelerator.
        ids = data["public_ids"].reshape(b*t, f)
        keep = ids != 0
        offsets = np.empty(b*t + 1, np.int64)
        offsets[0] = 0
        np.cumsum(keep.sum(axis=1), out=offsets[1:])
        data["public_offsets"] = offsets
        data["public_ids"] = ids[keep]
        data["public_weights"] = data["public_weights"].reshape(b*t, f)[keep]
    return {k: torch.from_numpy(v) for k, v in data.items()}


def _flat(observations, batches, sparse):
    import torch
    sizes = np.array([len(x["lengths"]) for x in batches])
    counts = np.array([len(x["refs"]) for x in batches])
    b, t = len(sizes), int(sizes.max())
    valid = np.arange(t)[None, :] < sizes[:, None]
    lengths = np.concatenate([x["lengths"] for x in batches])
    ids = np.concatenate([x["ids"] for x in batches]).astype(np.int64)
    weights = np.concatenate([x["weights"] for x in batches])
    owner = np.repeat(np.arange(b), counts)
    a = max(x["action_ids"].shape[1] for x in batches)
    ages = np.zeros((b,t), np.int64)
    ages[valid] = np.concatenate([x["history_age"] for x in batches])
    data = dict(valid=valid, history_age=ages, mode=np.array([decision_mode(o.public) for o in observations], np.int64),
                macro=np.array([o.public["macro"] for o in observations]),
                owner=owner, refs=np.concatenate([x["refs"] for x in batches]).astype(np.int64),
                action_ids=np.zeros((len(owner), a), np.int64),
                action_weights=np.zeros((len(owner), a), np.float32))
    start = 0
    for x in batches:
        n, width = x["action_ids"].shape
        data["action_ids"][start:start+n, :width] = x["action_ids"]
        data["action_weights"][start:start+n, :width] = x["action_weights"]
        start += n
    if sparse:
        offsets = np.empty(len(lengths)+1, np.int64)
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
        data.update(public_ids=ids, public_weights=weights, public_offsets=offsets,
                    record_slot=np.flatnonzero(valid), state_slot=np.flatnonzero(
                        np.pad(valid, ((0,0),(1,0)), constant_values=True)))
        stride = int(counts.max())
        if stride * b <= 8 * len(owner):
            local = np.arange(len(owner)) - np.repeat(counts.cumsum() - counts, counts)
            data["query_slot"] = owner * stride + local
            data["query_grid"] = np.zeros((b, stride), bool)
    else:
        f = int(lengths.max())
        keep = np.zeros((b,t,f), bool)
        keep[valid] = np.arange(f)[None, :] < lengths[:, None]
        data["public_ids"] = np.zeros(keep.shape, np.int64)
        data["public_weights"] = np.zeros(keep.shape, np.float32)
        data["public_ids"][keep] = ids
        data["public_weights"][keep] = weights
    return {k: torch.from_numpy(v) for k, v in data.items()}


def event_offsets(observations):
    import torch
    batches = [o.public["packed"] for o in observations]
    if any("event_bias" in b for b in batches):
        return torch.from_numpy(np.concatenate([
            b["event_bias"] if "event_bias" in b else np.zeros(len(b["refs"]), dtype=np.float32)
            for b in batches]))


def _prepare(observations, actions, indices, pin):
    """Prepare a microbatch on CPU, keeping private fields outside the public dict."""
    import torch
    obs = [observations[i] for i in indices.tolist()]
    batch = gather(obs, sparse=True)
    batch.update(history_plan(batch["valid"].numpy(), batch.pop("history_age").numpy()))
    lengths = batch.get("short_valid", batch["valid"]).numpy().sum(1) + 1
    batch["board_offsets"] = torch.from_numpy(np.r_[0, lengths.cumsum()].astype(np.int32))
    action_ids = batch["action_ids"].numpy()
    used = action_ids != 0
    batch["action_offsets"] = torch.from_numpy(np.r_[0, used.sum(1).cumsum()])
    batch["action_ids"] = torch.from_numpy(action_ids[used])
    batch["action_weights"] = torch.from_numpy(batch["action_weights"].numpy()[used])
    counts = np.asarray([len(o.actions["bindings"]) for o in obs])
    owner = np.repeat(np.arange(len(obs)), counts)
    macro = batch["macro"].numpy()
    if (not np.array_equal(batch["owner"].numpy(), owner) or counts.min() < 1
            or any(len(o.future_ids) != len(o.future_slots) for o in obs)):
        raise ValueError("Invalid packed owners or private records")
    columns = np.arange(counts.max())[None, :]
    positions = (counts.cumsum() - counts)[:, None] + columns
    positions[columns >= counts[:, None]] = len(owner)
    # One immutable tuple pair per episode in a decoded shard. All objects
    # remain live in obs. Repeated private embeddings share one autograd graph
    # inside this microbatch only, including when observations are shuffled.
    owners, unique = {}, []
    inverse = np.empty(len(obs), np.int64)
    for i, o in enumerate(obs):
        key = id(o.future_ids), id(o.future_slots)
        if key not in owners:
            owners[key] = len(unique)
            unique.append(o)
        inverse[i] = owners[key]
    private = np.zeros((2, len(unique), max(len(o.future_ids) for o in unique)), np.int64)
    for i, o in enumerate(unique):
        private[:, i, :len(o.future_ids)] = o.future_ids, o.future_slots
    aux = dict(indices=indices, actions=actions[indices], choice=torch.from_numpy(counts > 1),
               private_owner=torch.from_numpy(inverse), positions=torch.from_numpy(positions),
               private=torch.from_numpy(private))
    offsets = event_offsets(obs)
    if offsets is not None:
        aux["event_bias"] = offsets
    for prefix, mask in (("row", macro), ("candidate", macro[owner])):
        aux[prefix + "_combat"] = torch.from_numpy(np.flatnonzero(~mask))
        aux[prefix + "_macro"] = torch.from_numpy(np.flatnonzero(mask))
    if pin:
        for group in (batch, aux):
            for key, tensor in group.items():
                group[key] = tensor.pin_memory()
    return batch, aux


def prefetch(observations, actions, batches, device):
    """Bound host staging to one lookahead while the learner submits GPU work."""
    from concurrent.futures import ThreadPoolExecutor
    pin = device.type == "cuda"
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        for indices in batches:
            ready = pending
            pending = pool.submit(_prepare, observations, actions, indices, pin)
            if ready is not None:
                yield _transfer(ready.result(), device)
        if pending is not None:
            yield _transfer(pending.result(), device)


def _transfer(groups, device):
    return tuple({k: t.to(device, non_blocking=True) for k, t in group.items()}
                 for group in groups)


@lru_cache(maxsize=1)
def slice_ext():
    here = Path(__file__).parent
    src_path = here / "_schema14_slice.pyx"
    if not src_path.is_file():
        return None
    name = "_schema14_slice_" + hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    binary = Path(__file__).resolve().parents[3] / "artifacts/schema14-wire-py311" / (name + suffix)
    if not binary.is_file():
        return None
    spec = importlib.util.spec_from_file_location(name, binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _segment_gather_idx(starts, counts, total_len, arange_buf):
    """Build flat gather indices for variable-length segments without any GPU-CPU sync."""
    import torch
    # Each source segment differs from its destination by one constant offset.
    # Expand only that delta and reuse the fresh output, never the shared arange.
    delta = starts - (counts.cumsum(0) - counts)
    return torch.repeat_interleave(delta, counts, output_size=total_len).add_(arange_buf[:total_len])


class _GpuPool:
    """Reusable high-water-mark GPU buffers to prevent ROCm allocator fragmentation across generations."""

    def __init__(self, device):
        import torch
        self.device = torch.device(device)
        self.bufs = {}

    def _upload_ids(self, dest, source, chunk=8 * 1024 * 1024):
        """Expand flat uint16 IDs on device with at most 16 MiB of shared scratch."""
        import torch
        n = len(source)
        if not n:
            return
        scratch = self.bufs.get("staging_u16")
        if scratch is None or len(scratch) < min(n, chunk):
            scratch = self.bufs["staging_u16"] = torch.empty(
                min(n, chunk), device=self.device, dtype=torch.uint16)
        # Both copies run on the upload stream. The next chunk can only overwrite
        # scratch after its previous conversion, including across ID columns.
        for start in range(0, n, chunk):
            part = source[start:start + chunk]
            view = scratch[:len(part)]
            view.copy_(part, non_blocking=True)
            dest[start:start + chunk].copy_(view)

    def upload(self, name, arr, dtype):
        import torch
        t_cpu = torch.from_numpy(arr)
        n = t_cpu.shape[0]
        tail = t_cpu.shape[1:]
        buf = self.bufs.get(name)
        if buf is None or buf.shape[0] < n or buf.shape[1:] != tail or buf.dtype != dtype:
            cap = max(n, int(n * 1.15) + 64)
            buf = torch.empty((cap, *tail), device=self.device, dtype=dtype)
            self.bufs[name] = buf
        view = buf[:n]
        if t_cpu.dtype == dtype:
            view.copy_(t_cpu, non_blocking=True)
        elif self.device.type == "cuda" and arr.dtype == np.uint16:
            self._upload_ids(view, t_cpu)
        else:
            view.copy_(t_cpu.to(dtype), non_blocking=True)
        return view


class GpuGeneration:
    """Keep one generation's flat packed arrays resident on the learner device.

    Uploads flat arrays once per generation into reusable GPU pool buffers and
    slices zero-sync fully-packed microbatches using nogil Cython index packing.
    """

    def __init__(self, flat, device, *, pool=None):
        import torch
        self.device = torch.device(device)
        self.flat = flat
        self.need_rect_slots = not (self.device.type == "cuda" and bool(torch.version.hip))
        mod = slice_ext()
        self._slice_c = mod.slice_indices if mod is not None else None

        # CPU mirrors of tiny per-observation metadata for O(B) index packing.
        self.rec_starts_cpu = np.ascontiguousarray(flat.rec_starts, dtype=np.int64)
        self.rec_counts_cpu = np.ascontiguousarray(flat.rec_counts, dtype=np.int32)
        self.term_counts_cpu = np.ascontiguousarray(flat.term_counts, dtype=np.int32)
        self.act_starts_cpu = np.ascontiguousarray(flat.act_starts, dtype=np.int64)
        self.act_counts_cpu = np.ascontiguousarray(flat.act_counts, dtype=np.int32)
        self.act_term_counts_cpu = np.ascontiguousarray(flat.act_term_counts, dtype=np.int32)
        self.base_cnt_cpu = np.ascontiguousarray(flat.base_cnt, dtype=np.int32)
        self.cmd_cnt_cpu = np.ascontiguousarray(flat.cmd_cnt, dtype=np.int32)
        self.enm_cnt_cpu = np.ascontiguousarray(flat.enm_cnt, dtype=np.int32)
        self.short_size_cpu = np.ascontiguousarray(flat.short_size, dtype=np.int32)
        self.macro_cpu = np.ascontiguousarray(flat.macro, dtype=np.bool_)
        self.macro_u8_cpu = self.macro_cpu.view(np.uint8)
        self.private_idx_cpu = np.ascontiguousarray(flat.private_idx, dtype=np.int32)

        dev = self.device
        if pool is None:
            pool = _GpuPool(dev)
        self._pool = pool

        self.rec_starts = pool.upload("rec_starts", flat.rec_starts, torch.int64)
        self.rec_counts = pool.upload("rec_counts", flat.rec_counts, torch.int64)
        self.term_starts = pool.upload("term_starts", flat.term_starts, torch.int64)
        self.term_counts = pool.upload("term_counts", flat.term_counts, torch.int64)
        self.act_starts = pool.upload("act_starts", flat.act_starts, torch.int64)
        self.act_counts = pool.upload("act_counts", flat.act_counts, torch.int64)
        self.act_term_starts = pool.upload("act_term_starts", flat.act_term_starts, torch.int64)
        self.act_term_counts = pool.upload("act_term_counts", flat.act_term_counts, torch.int64)
        self.base_cnt = pool.upload("base_cnt", flat.base_cnt, torch.int64)
        self.short_size = pool.upload("short_size", flat.short_size, torch.int64)
        self.macro = pool.upload("macro", flat.macro, torch.bool)
        self.mode = pool.upload("mode", flat.mode, torch.long)
        actions_pad = np.zeros(flat.n_obs, dtype=np.int64)
        actions_pad[:flat.n_decisions] = flat.action
        self.actions = pool.upload("actions", actions_pad, torch.int64)

        self.lengths = pool.upload("lengths", flat.lengths, torch.int32)
        self.hist_scale = pool.upload("hist_scale", flat.hist_scale, torch.float32)
        self.ids = pool.upload("ids", flat.ids, torch.int32)
        self.weights = pool.upload("weights", flat.weights, torch.float32)
        # FlatBatch already stores int32. Adding the int64 CLS offset below
        # promotes positions before indexing without a full host-side cast.
        self.refs = pool.upload("refs", flat.refs, torch.int32)
        self.act_lengths = pool.upload("act_lengths", flat.act_lengths, torch.int32)
        self.act_ids = pool.upload("act_ids", flat.act_ids, torch.int32)
        self.event_bias = (pool.upload("event_bias", flat.event_bias, torch.float32)
                           if getattr(flat, "event_bias", None) is not None else None)
        self.act_weights = pool.upload("act_weights", flat.act_weights, torch.float32)

        self.private_ids = pool.upload("private_ids", flat.private_ids, torch.int64)
        self.private_slots = pool.upload("private_slots", flat.private_slots, torch.int64)
        self.zero1_i32 = pool.bufs.setdefault("zero1_i32", torch.zeros(1, device=dev, dtype=torch.int32))
        self.zero1 = pool.bufs.setdefault("zero1", torch.zeros(1, device=dev, dtype=torch.int64))
        want_ar = max(65536, int(flat.term_counts.max()) * 256)
        ar = pool.bufs.get("arange")
        if ar is None or len(ar) < want_ar:
            ar = torch.arange(want_ar, device=dev, dtype=torch.int64)
            pool.bufs["arange"] = ar
        self._arange_buf = ar
        if dev.type == "cuda":
            torch.cuda.current_stream(dev).synchronize()
            flat.release_arrays()

    def _arange(self, n):
        import torch
        if n > len(self._arange_buf):
            self._arange_buf = torch.arange(1 << (n - 1).bit_length(),
                                            device=self.device, dtype=torch.int64)
            self._pool.bufs["arange"] = self._arange_buf
        return self._arange_buf[:n]

    def slice(self, indices_cpu, *, private_owner_gpu=None, private_encoded=None):
        """Build a zero-churn packed_v2 microbatch on self.device without GPU-CPU sync."""
        import torch
        raw = np.asarray(indices_cpu)
        if (raw.ndim != 1 or not raw.size or raw.dtype.kind not in "iu"
                or raw.min() < 0 or raw.max() >= len(self.rec_counts_cpu)):
            raise ValueError("Invalid generation indices")
        idx_np = np.ascontiguousarray(raw, dtype=np.int64)
        b = len(idx_np)
        dev = self.device

        if self._slice_c is not None:
            (packed_meta, lens, m_raw, m_terms, n_act, m_act_terms,
             m_hist, max_short, max_ac, total_short) = self._slice_c(
                idx_np, self.rec_starts_cpu, self.rec_counts_cpu,
                self.base_cnt_cpu, self.cmd_cnt_cpu, self.enm_cnt_cpu,
                self.short_size_cpu, self.act_starts_cpu, self.act_counts_cpu,
                self.macro_u8_cpu, self.term_counts_cpu, self.act_term_counts_cpu,
            )
            if private_owner_gpu is None:
                uniq_p, inv_p = np.unique(self.private_idx_cpu[idx_np], return_inverse=True)
                full = np.empty(len(packed_meta) + len(uniq_p) + len(inv_p), dtype=np.int64)
                full[:len(packed_meta)] = packed_meta
                full[len(packed_meta):len(packed_meta) + len(uniq_p)] = uniq_p
                full[len(packed_meta) + len(uniq_p):] = inv_p
                meta_gpu = torch.from_numpy(full).to(dev, non_blocking=True)
                splits = meta_gpu.split(lens + [len(uniq_p), len(inv_p)])
                uniq_p_g, inv_p_g = splits[18], splits[19]
            else:
                meta_gpu = torch.from_numpy(packed_meta).to(dev, non_blocking=True)
                splits = meta_gpu.split(lens)
                uniq_p_g = inv_p_g = None

            (idx_g, row_combat_g, row_macro_g, cand_combat_g, cand_macro_g,
             board_offsets_i64, rec_idx, live_src, live_dst,
             history_src, history_group, history_dst,
             non_cls_slots, kv_slot, owner, act_idx,
             positions_flat, query_slot_g) = splits[:18]

            board_offsets = board_offsets_i64.to(torch.int32)
            cls_dst = board_offsets_i64[:-1]
            tc_g = self.term_counts[idx_g]
            atc_g = self.act_term_counts[idx_g]
            ac_g = self.act_counts[idx_g]
            ss_g = self.short_size[idx_g]

            arange_t = self._arange(max(m_terms, m_act_terms, max_short + 1, total_short))
            term_idx = _segment_gather_idx(self.term_starts[idx_g], tc_g, m_terms, arange_t)
            act_term_idx = _segment_gather_idx(self.act_term_starts[idx_g], atc_g, m_act_terms, arange_t)

            public_offsets = torch.cat((self.zero1_i32, self.lengths[rec_idx].cumsum(0, dtype=torch.int32)))
            action_offsets = torch.cat((self.zero1_i32, self.act_lengths[act_idx].cumsum(0, dtype=torch.int32)))

            refs = self.refs[act_idx]
            ref_missing = refs < 0
            ref_pos = cls_dst[owner][:, None] + 1 + refs.clamp_min(0)
            short_valid = arange_t[:max_short][None, :] < ss_g[:, None]

            batch = dict(
                packed_v2=True,
                public_ids=self.ids[term_idx],
                public_weights=self.weights[term_idx],
                public_offsets=public_offsets,
                action_ids=self.act_ids[act_term_idx],
                action_weights=self.act_weights[act_term_idx],
                action_offsets=action_offsets,
                board_offsets=board_offsets,
                max_short_len=max_short + 1,
                total_short=total_short,
                cls_dst=cls_dst,
                live_src=live_src,
                live_dst=live_dst,
                non_cls_slots=non_cls_slots,
                kv_slot=kv_slot,
                short_valid=short_valid,
                owner=owner,
                refs=refs,
                ref_pos=ref_pos,
                ref_missing=ref_missing,
                macro=self.macro[idx_g], mode=self.mode[idx_g],
            )
            if m_hist > 0:
                batch["history_src"] = history_src
                batch["history_scale"] = self.hist_scale[rec_idx[history_src]]
                batch["history_group"] = history_group
                batch["history_dst"] = history_dst
            if len(query_slot_g):
                batch["query_slot"] = query_slot_g
                batch["query_grid_shape"] = (b, max_ac)
            if self.need_rect_slots:
                board_lens = ss_g + 1
                with_cls = arange_t[:max_short + 1][None, :] < board_lens[:, None]
                sc_b = torch.repeat_interleave(arange_t[:b], board_lens, output_size=total_short)
                sc_local = arange_t[:total_short] - cls_dst[sc_b]
                batch["with_cls"] = with_cls
                batch["short_slots"] = sc_b * (max_short + 1) + sc_local

            aux = dict(
                indices=idx_g,
                actions=self.actions[idx_g],
                choice=ac_g > 1,
                positions=positions_flat.view(b, max_ac),
                row_combat=row_combat_g,
                row_macro=row_macro_g,
                candidate_combat=cand_combat_g,
                candidate_macro=cand_macro_g,
            )
            if private_encoded is not None:
                aux["private_encoded"] = private_encoded
                aux["private_owner"] = private_owner_gpu
            else:
                aux["private"] = (self.private_ids[uniq_p_g], self.private_slots[uniq_p_g])
                aux["private_owner"] = inv_p_g
            if self.event_bias is not None:
                aux["event_bias"] = self.event_bias[act_idx]
            return batch, aux

        # Pure-Python/Torch fallback when _schema14_slice is not built.
        rc_c = self.rec_counts_cpu[idx_np]
        tc_c = self.term_counts_cpu[idx_np]
        ac_c = self.act_counts_cpu[idx_np]
        atc_c = self.act_term_counts_cpu[idx_np]
        base_c = self.base_cnt_cpu[idx_np]
        cmd_c = self.cmd_cnt_cpu[idx_np]
        enm_c = self.enm_cnt_cpu[idx_np]
        ss_c = self.short_size_cpu[idx_np]
        mac_c = self.macro_cpu[idx_np]

        m_raw = int(rc_c.sum())
        m_terms = int(tc_c.sum())
        n_act = int(ac_c.sum())
        m_act_terms = int(atc_c.sum())
        m_live = int(base_c.sum())
        m_hist = m_raw - m_live
        max_short = int(ss_c.max())
        max_ac = int(ac_c.max())
        total_short_no_cls = int(ss_c.sum())
        total_short = total_short_no_cls + b

        row_combat = np.flatnonzero(~mac_c)
        row_macro = np.flatnonzero(mac_c)
        cand_mac = np.repeat(mac_c, ac_c)
        cand_combat = np.flatnonzero(~cand_mac)
        cand_macro = np.flatnonzero(cand_mac)

        if m_hist > 0:
            raw_starts_c = np.empty(b, dtype=np.int64)
            raw_starts_c[0] = 0
            if b > 1:
                np.cumsum(rc_c[:-1], out=raw_starts_c[1:])
            cls_dst_c = np.empty(b, dtype=np.int64)
            cls_dst_c[0] = 0
            if b > 1:
                np.cumsum(ss_c[:-1] + 1, out=cls_dst_c[1:])
            g_counts = np.empty(2 * b, dtype=np.int64)
            g_counts[0::2] = cmd_c
            g_counts[1::2] = enm_c
            g_starts = np.empty(2 * b, dtype=np.int64)
            g_starts[0::2] = raw_starts_c + base_c
            g_starts[1::2] = raw_starts_c + base_c + cmd_c
            g_dst = np.empty(2 * b, dtype=np.int64)
            g_dst[0::2] = cls_dst_c + 1 + base_c
            g_dst[1::2] = cls_dst_c + 1 + base_c + (cmd_c > 0)
            active = g_counts > 0
            act_g_counts = g_counts[active]
            act_g_starts = g_starts[active]
            act_g_dst = g_dst[active]
            num_groups = len(act_g_counts)
        else:
            act_g_counts = act_g_starts = act_g_dst = np.empty(0, dtype=np.int64)
            num_groups = 0

        if private_owner_gpu is None:
            uniq_p, inv_p = np.unique(self.private_idx_cpu[idx_np], return_inverse=True)
        else:
            uniq_p = inv_p = np.empty(0, dtype=np.int64)

        parts = (idx_np, row_combat, row_macro, cand_combat, cand_macro,
                 act_g_counts, act_g_starts, act_g_dst, uniq_p, inv_p)
        lens = [len(p) for p in parts]
        packed_meta = np.empty(sum(lens), dtype=np.int64)
        pos = 0
        for p in parts:
            ln = len(p)
            if ln:
                packed_meta[pos:pos + ln] = p
                pos += ln
        meta_gpu = torch.from_numpy(packed_meta).to(dev, non_blocking=True)
        (idx_g, row_combat_g, row_macro_g, cand_combat_g, cand_macro_g,
         g_counts_g, g_starts_g, g_dst_g, uniq_p_g, inv_p_g) = meta_gpu.split(lens)

        rc_g = self.rec_counts[idx_g]
        tc_g = self.term_counts[idx_g]
        ac_g = self.act_counts[idx_g]
        atc_g = self.act_term_counts[idx_g]
        base_g = self.base_cnt[idx_g]
        ss_g = self.short_size[idx_g]

        board_lens = ss_g + 1
        board_offsets_i64 = torch.cat((self.zero1, board_lens.cumsum(0)))
        board_offsets = board_offsets_i64.to(torch.int32)
        cls_dst = board_offsets_i64[:-1]

        arange_t = self._arange(max(m_raw, m_terms, n_act, m_act_terms, total_short, max_short + 1, max_ac, b))
        rec_idx = _segment_gather_idx(self.rec_starts[idx_g], rc_g, m_raw, arange_t)
        term_idx = _segment_gather_idx(self.term_starts[idx_g], tc_g, m_terms, arange_t)
        act_idx = _segment_gather_idx(self.act_starts[idx_g], ac_g, n_act, arange_t)
        act_term_idx = _segment_gather_idx(self.act_term_starts[idx_g], atc_g, m_act_terms, arange_t)

        public_offsets = torch.cat((self.zero1_i32, self.lengths[rec_idx].cumsum(0, dtype=torch.int32)))
        action_offsets = torch.cat((self.zero1_i32, self.act_lengths[act_idx].cumsum(0, dtype=torch.int32)))

        raw_starts_g = rc_g.cumsum(0) - rc_g
        b_range = arange_t[:b]
        live_b = torch.repeat_interleave(b_range, base_g, output_size=m_live)
        live_local = arange_t[:m_live] - (base_g.cumsum(0) - base_g)[live_b]
        live_src = raw_starts_g[live_b] + live_local
        live_dst = cls_dst[live_b] + 1 + live_local

        nc_b = torch.repeat_interleave(b_range, ss_g, output_size=total_short_no_cls)
        nc_local = arange_t[:total_short_no_cls] - (ss_g.cumsum(0) - ss_g)[nc_b]
        non_cls_slots = cls_dst[nc_b] + 1 + nc_local
        kv_slot = nc_b * max_short + nc_local
        short_valid = arange_t[:max_short][None, :] < ss_g[:, None]

        owner = torch.repeat_interleave(b_range, ac_g, output_size=n_act)
        act_offsets_b = ac_g.cumsum(0) - ac_g
        act_local = arange_t[:n_act] - act_offsets_b[owner]
        refs = self.refs[act_idx]
        ref_missing = refs < 0
        ref_pos = cls_dst[owner][:, None] + 1 + refs.clamp_min(0)

        col = arange_t[:max_ac][None, :]
        positions = (act_offsets_b[:, None] + col).masked_fill(col >= ac_g[:, None], n_act)

        batch = dict(
            packed_v2=True,
            public_ids=self.ids[term_idx],
            public_weights=self.weights[term_idx],
            public_offsets=public_offsets,
            action_ids=self.act_ids[act_term_idx],
            action_weights=self.act_weights[act_term_idx],
            action_offsets=action_offsets,
            board_offsets=board_offsets,
            max_short_len=max_short + 1,
            total_short=total_short,
            cls_dst=cls_dst,
            live_src=live_src,
            live_dst=live_dst,
            non_cls_slots=non_cls_slots,
            kv_slot=kv_slot,
            short_valid=short_valid,
            owner=owner,
            refs=refs,
            ref_pos=ref_pos,
            ref_missing=ref_missing,
            macro=self.macro[idx_g], mode=self.mode[idx_g],
        )
        if m_hist > 0:
            history_group = torch.repeat_interleave(arange_t[:num_groups], g_counts_g, output_size=m_hist)
            h_local = arange_t[:m_hist] - (g_counts_g.cumsum(0) - g_counts_g)[history_group]
            history_src = g_starts_g[history_group] + h_local
            batch["history_src"] = history_src
            batch["history_scale"] = self.hist_scale[rec_idx[history_src]]
            batch["history_group"] = history_group
            batch["history_dst"] = g_dst_g
        if max_ac * b <= 8 * n_act:
            batch["query_slot"] = owner * max_ac + act_local
            batch["query_grid_shape"] = (b, max_ac)
        if self.need_rect_slots:
            with_cls = arange_t[:max_short + 1][None, :] < board_lens[:, None]
            sc_b = torch.repeat_interleave(b_range, board_lens, output_size=total_short)
            sc_local = arange_t[:total_short] - cls_dst[sc_b]
            batch["with_cls"] = with_cls
            batch["short_slots"] = sc_b * (max_short + 1) + sc_local

        aux = dict(
            indices=idx_g,
            actions=self.actions[idx_g],
            choice=ac_g > 1,
            positions=positions,
            row_combat=row_combat_g,
            row_macro=row_macro_g,
            candidate_combat=cand_combat_g,
            candidate_macro=cand_macro_g,
        )
        if private_encoded is not None:
            aux["private_encoded"] = private_encoded
            aux["private_owner"] = private_owner_gpu
        else:
            aux["private"] = (self.private_ids[uniq_p_g], self.private_slots[uniq_p_g])
            aux["private_owner"] = inv_p_g
        if self.event_bias is not None:
            aux["event_bias"] = self.event_bias[act_idx]
        return batch, aux
