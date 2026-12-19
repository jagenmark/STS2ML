"""One local numeric lane shard. No host objects, learned values or Python pickle."""
from dataclasses import dataclass
import json
import math
import struct
import zlib

import numpy as np

from schema14_rows import Observation, Decision, decision_mode

_MAGIC = b"S14D"
_HEADER = struct.Struct("<4sIIIIIIIIIIII")
_FLAG_U16 = 1

try:
    from schema14_env import _codec as _load_codec
except Exception:
    _load_codec = None

_JSON_DECODE = None


def _decode_json(buf):
    global _JSON_DECODE
    if _JSON_DECODE is None:
        codec = _load_codec() if _load_codec is not None else None
        _JSON_DECODE = codec.json.decode if codec is not None else json.loads
    return _JSON_DECODE(buf)


def encode(rows, stream):
    obs = [r.observation for r in rows]
    if not rows or any(r.behavior_version != stream["last_version"] for r in rows):
        raise ValueError("Missing or mixed behavior rows")
    if any(r.cut_successor is not None for r in rows[:-1]):
        raise ValueError("Only final cuts can be published")
    if rows[-1].cut_successor is not None:
        obs.append(rows[-1].cut_successor)

    n_obs = len(obs)
    n_dec = len(rows)
    private = {}
    traj_arr = np.empty(n_obs, dtype=np.int64)
    step_arr = np.empty(n_obs, dtype=np.int32)
    macro_arr = np.empty(n_obs, dtype=np.uint8)
    rec_cnt_arr = np.empty(n_obs, dtype=np.int32)
    act_cnt_arr = np.empty(n_obs, dtype=np.int32)
    act_w_arr = np.empty(n_obs, dtype=np.int32)

    terms, weights, lengths = [], [], []
    ages_list, refs_list = [], []
    act_terms, act_weights, act_lengths = [], [], []
    lane_id = stream["lane"]

    for idx, o in enumerate(obs):
        p = o.public["packed"]
        flat_pub = p.get("_flat_pub")
        if flat_pub is not None:
            t_ids, t_w, t_len = flat_pub
            n_rec = len(t_len)
        else:
            ids = p["public_ids"][0]
            used = ids != 0
            t_ids = ids[used]
            t_w = p["public_weights"][0][used]
            t_len = used.sum(1, dtype=np.int32)
            n_rec = len(ids)
        terms.append(t_ids)
        weights.append(t_w)
        lengths.append(t_len)
        ages_list.append(p["history_age"][0])
        refs_list.append(p["refs"])

        flat_act = p.get("_flat_act")
        if flat_act is not None:
            a_ids, a_w, a_len, a_shape = flat_act
        else:
            a_mat = p["action_ids"]
            a_shape = a_mat.shape
            a_used = a_mat != 0
            a_ids = a_mat[a_used]
            a_w = p["action_weights"][a_used]
            a_len = a_used.sum(1, dtype=np.int32)
        act_terms.append(a_ids)
        act_weights.append(a_w)
        act_lengths.append(a_len)

        record = o.future_ids, o.future_slots
        if o.lane != lane_id or private.setdefault(o.trajectory, record) != record:
            raise ValueError("Changed lane or private episode record")
        traj_arr[idx] = o.trajectory
        step_arr[idx] = o.step
        macro_arr[idx] = int(o.public["macro"]) | (decision_mode(o.public) << 1)
        rec_cnt_arr[idx] = n_rec
        act_cnt_arr[idx] = a_shape[0]
        act_w_arr[idx] = a_shape[1]

    action_arr = np.empty(n_dec, dtype=np.int32)
    logp_arr = np.empty(n_dec, dtype=np.float32)
    reward_arr = np.empty(n_dec, dtype=np.float32)
    term_arr = np.empty(n_dec, dtype=np.uint8)
    for idx, r in enumerate(rows):
        if (type(r.action) is not int or type(r.terminal) is not bool
                or not math.isfinite(r.behavior_logp) or not math.isfinite(r.reward)):
            raise ValueError("Invalid decision choice values")
        action_arr[idx] = r.action
        logp_arr[idx] = r.behavior_logp
        reward_arr[idx] = r.reward
        term_arr[idx] = 1 if r.terminal else 0

    header = [stream, private]
    if "event_start" in stream:
        header.append([[i, o.public["packed"]["event_bias"].tolist()]
                       for i, o in enumerate(obs) if "event_bias" in o.public["packed"]])
    header_bytes = json.dumps(
        header, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")

    ids_arr, act_ids_arr = np.concatenate(terms), np.concatenate(act_terms)
    for ids in (ids_arr, act_ids_arr):
        if (ids.dtype.kind not in "iu" or not ids.size or ids.min() <= 0 or ids.max() > 2**31 - 1):
            raise ValueError("Invalid packed feature ID")
    use_u16 = max(ids_arr.max(), act_ids_arr.max()) <= 65535
    id_dtype = np.uint16 if use_u16 else np.int32
    id_size = 2 if use_u16 else 4

    n_records = int(rec_cnt_arr.sum(dtype=np.int64))
    n_actions = sum(len(group) for group in act_lengths)
    ids_arr = ids_arr.astype(id_dtype, copy=False)
    act_ids_arr = act_ids_arr.astype(id_dtype, copy=False)

    h_len = len(header_bytes)
    h_pad = (-(_HEADER.size + h_len)) & 7
    # Pad uint8 arrays to 4-byte boundary.
    mac_pad = (-n_obs) & 3
    term_pad = (-n_dec) & 3
    ids_bytes = ids_arr.size * id_size
    ids_pad = (-ids_bytes) & 3
    a_ids_bytes = act_ids_arr.size * id_size
    a_ids_pad = (-a_ids_bytes) & 3

    total = (
        _HEADER.size + h_len + h_pad
        + traj_arr.nbytes
        + step_arr.nbytes + rec_cnt_arr.nbytes + act_cnt_arr.nbytes + act_w_arr.nbytes
        + action_arr.nbytes + logp_arr.nbytes + reward_arr.nbytes
        + n_records * 8 + ids_arr.size * 4
        + n_actions * 12 + act_ids_arr.size * 4
        + ids_bytes + ids_pad + a_ids_bytes + a_ids_pad
        + macro_arr.nbytes + mac_pad + term_arr.nbytes + term_pad
    )
    # Assigning a memoryview into a bytearray slice can materialize another
    # temporary array. Fill a fixed-size view of the final frame directly.
    frame = bytearray(total)
    out = memoryview(frame)
    pos = _HEADER.size
    out[pos:pos + h_len] = header_bytes
    pos += h_len + h_pad

    for arr in (traj_arr, step_arr, rec_cnt_arr, act_cnt_arr, act_w_arr,
                action_arr, logp_arr, reward_arr):
        n = arr.nbytes
        if n:
            out[pos:pos + n] = memoryview(np.ascontiguousarray(arr)).cast("B")
            pos += n
    # Join straight into the wire frame. Only IDs need a temporary vector
    # because the largest validated term selects the frame's element width.
    for parts, shape, dtype in ((ages_list, n_records, np.int32),
                                (lengths, n_records, np.int32),
                                (weights, ids_arr.size, np.float32),
                                (refs_list, (n_actions, 2), np.int32),
                                (act_lengths, n_actions, np.int32),
                                (act_weights, act_ids_arr.size, np.float32)):
        target = np.ndarray(shape, dtype=dtype, buffer=out, offset=pos)
        np.concatenate(parts, out=target, casting="same_kind")
        pos += target.nbytes
    if ids_bytes:
        out[pos:pos + ids_bytes] = memoryview(np.ascontiguousarray(ids_arr)).cast("B")
    pos += ids_bytes + ids_pad
    if a_ids_bytes:
        out[pos:pos + a_ids_bytes] = memoryview(np.ascontiguousarray(act_ids_arr)).cast("B")
    pos += a_ids_bytes + a_ids_pad
    out[pos:pos + n_obs] = memoryview(macro_arr).cast("B")
    pos += n_obs + mac_pad
    out[pos:pos + n_dec] = memoryview(term_arr).cast("B")
    pos += n_dec + term_pad
    if pos != total:
        raise RuntimeError("Internal shard framing error")

    crc = zlib.crc32(out[_HEADER.size:]) & 0xFFFFFFFF
    _HEADER.pack_into(
        out, 0, _MAGIC, _FLAG_U16 if use_u16 else 0, h_len, n_obs, n_dec,
        n_records, ids_arr.size, 2 * n_actions, n_actions, act_ids_arr.size,
        total, crc, 0,
    )
    return frame


def _parse_frame(data, lane, version, manifest, *, verify_crc=True):
    # A bad frame must not leave an exported pointer alive during pipe cleanup.
    with memoryview(data).cast("B") as mv:
        return _unpack(mv, lane, version, manifest, verify_crc=verify_crc)


def _unpack(mv, lane, version, manifest, *, verify_crc):
    if len(mv) < _HEADER.size:
        raise ValueError("Truncated lane shard")
    (magic, flags, h_len, n_obs, n_dec, n_ages, n_ids, n_refs,
     n_act_lengths, n_act_ids, total, crc, _) = _HEADER.unpack_from(mv, 0)
    if magic != _MAGIC or len(mv) != total or total > 256 * 1024**2 or n_dec < 1 or n_obs < n_dec:
        raise ValueError("Invalid or truncated lane shard")
    if flags & ~_FLAG_U16:
        raise ValueError("Unsupported shard flags")
    if verify_crc and (zlib.crc32(mv[_HEADER.size:]) & 0xFFFFFFFF) != crc:
        raise ValueError("Corrupt lane shard")
    use_u16 = bool(flags & _FLAG_U16)
    id_dtype = np.uint16 if use_u16 else np.int32
    id_size = 2 if use_u16 else 4

    h_pad = (-(_HEADER.size + h_len)) & 7
    mac_pad = (-n_obs) & 3
    term_pad = (-n_dec) & 3
    ids_bytes = n_ids * id_size
    ids_pad = (-ids_bytes) & 3
    a_ids_bytes = n_act_ids * id_size
    a_ids_pad = (-a_ids_bytes) & 3
    expected = (
        _HEADER.size + h_len + h_pad
        + n_obs * 8 + n_obs * 16 + n_dec * 12
        + n_ages * 8 + n_ids * 4 + n_refs * 4
        + n_act_lengths * 4 + n_act_ids * 4
        + ids_bytes + ids_pad + a_ids_bytes + a_ids_pad
        + n_obs + mac_pad + n_dec + term_pad
    )
    if expected != total or n_refs != 2 * n_act_lengths:
        raise ValueError("Inconsistent lane shard layout")

    # Each NumPy view keeps its entire backing allocation alive. Store the
    # metadata separately so combining one lane releases its large features
    # immediately, even while the other lane descriptors are still alive.
    first = _HEADER.size + h_len + h_pad
    features = first + n_obs * 24 + n_dec * 12
    flags_at = total - n_obs - mac_pad - n_dec - term_pad
    header = _decode_json(bytes(mv[_HEADER.size:_HEADER.size + h_len]))
    stream, private = header[:2]
    if len(header) != (3 if "event_start" in stream else 2):
        raise ValueError("Invalid event policy metadata")
    shifts = header[2] if len(header) == 3 else []
    meta = bytearray(mv[first:features])
    bulk = bytearray(mv[features:flags_at])
    flags_data = bytearray(mv[flags_at:])
    buf, pos = meta, 0

    def take(count, dtype):
        nonlocal pos
        n = count * np.dtype(dtype).itemsize
        arr = np.frombuffer(buf, dtype=dtype, count=count, offset=pos)
        pos += n
        return arr

    traj = take(n_obs, np.int64)
    step = take(n_obs, np.int32)
    sizes = take(n_obs, np.int32)
    act_counts = take(n_obs, np.int32)
    act_widths = take(n_obs, np.int32)
    action = take(n_dec, np.int32)
    logp = take(n_dec, np.float32)
    reward = take(n_dec, np.float32)
    if pos != len(meta):
        raise ValueError("Invalid lane metadata size")
    buf, pos = bulk, 0
    ages = take(n_ages, np.int32)
    lengths = take(n_ages, np.int32)
    weights = take(n_ids, np.float32)
    refs = take(n_refs, np.int32).reshape(n_act_lengths, 2)
    act_lengths = take(n_act_lengths, np.int32)
    act_weights = take(n_act_ids, np.float32)
    ids = take(n_ids, id_dtype)
    pos += ids_pad
    act_ids = take(n_act_ids, id_dtype)
    pos += a_ids_pad
    if pos != len(bulk):
        raise ValueError("Invalid lane feature size")
    buf, pos = flags_data, 0
    macro = take(n_obs, np.uint8)
    pos += mac_pad
    terminal = take(n_dec, np.uint8)
    pos += term_pad

    if pos != len(flags_data) or macro.max() > 3 or terminal.max() > 1:
        raise ValueError("Invalid lane flags or length")
    mode = (macro >> 1).astype(np.int64)
    macro, terminal = (macro & 1).view(np.bool_), terminal.view(np.bool_)
    if (stream["lane"] != lane or stream["last_version"] != version
            or stream["manifest"] != manifest
            or n_obs != n_dec + int(not bool(terminal[-1]))):
        raise ValueError("Lane identity or cut mismatch")
    return (stream, private, traj, step, macro, mode, sizes, act_counts, act_widths,
            action, logp, reward, terminal, ages, lengths, ids, weights,
            refs, act_lengths, act_ids, act_weights, shifts)


@dataclass
class LaneShard:
    """Zero-object-allocation decoded shard for one lane."""
    lane: int
    version: int
    private: dict
    traj: np.ndarray
    step: np.ndarray
    macro: np.ndarray
    mode: np.ndarray
    sizes: np.ndarray
    act_counts: np.ndarray
    act_widths: np.ndarray
    action: np.ndarray
    logp: np.ndarray
    reward: np.ndarray
    terminal: np.ndarray
    ages: np.ndarray
    lengths: np.ndarray
    ids: np.ndarray
    weights: np.ndarray
    refs: np.ndarray
    act_lengths: np.ndarray
    act_ids: np.ndarray
    act_weights: np.ndarray
    base_cnt: np.ndarray
    cmd_cnt: np.ndarray
    enm_cnt: np.ndarray
    short_sizes: np.ndarray
    hist_scale: np.ndarray
    event_bias: np.ndarray | None = None

    def __len__(self):
        return len(self.action)


def decode_flat(data, lane, version, manifest, *, verify_crc=True):
    """Decode one lane directly into flat NumPy arrays without 2048 Python Observation objects."""
    (stream, private_raw, traj, step, macro, mode, sizes, act_counts, act_widths,
     action, logp, reward, terminal, ages, lengths, ids, weights,
     refs, act_lengths, act_ids, act_weights, shifts) = _parse_frame(
        data, lane, version, manifest, verify_crc=verify_crc)

    if (np.any(sizes < 1) or int(sizes.sum()) != len(ages) or len(ages) != len(lengths)
            or np.any(act_counts < 1) or int(act_counts.sum()) != len(act_lengths)):
        raise ValueError("Invalid lane lengths")
    if (lengths.min() < 1 or act_lengths.min() < 1 or sizes.max() > 65535
            or int(lengths.sum(dtype=np.int64)) != len(ids) or int(act_lengths.sum(dtype=np.int64)) != len(act_ids)):
        raise ValueError("Inconsistent lane offsets")

    if (ages.min() < -65535 or ages.max() > 65535 or ids.min() < 1 or act_ids.min() < 1
            or not np.isfinite(weights).all() or not np.isfinite(act_weights).all()
            or np.any(act_lengths > np.repeat(act_widths, act_counts))
            or act_widths.max() > len(act_ids)):
        raise ValueError("Invalid lane features or action shape")
    starts = np.empty(len(sizes), dtype=np.int64)
    starts[0] = 0
    if len(sizes) > 1:
        np.cumsum(sizes[:-1], out=starts[1:])

    base_cnt = np.add.reduceat(ages == 0, starts).astype(np.int32)
    cmd_cnt = np.add.reduceat(ages > 0, starts).astype(np.int32)
    enm_cnt = np.add.reduceat(ages < 0, starts).astype(np.int32)
    if np.any(base_cnt < 1) or not np.array_equal(base_cnt + cmd_cnt + enm_cnt, sizes):
        raise ValueError("Invalid history counts")
    if refs.min() < -1 or np.any(refs >= np.repeat(base_cnt, act_counts)[:, None]):
        raise ValueError("Action references must address live public tokens")
    short_sizes = base_cnt + (cmd_cnt > 0).astype(np.int32) + (enm_cnt > 0).astype(np.int32)

    # Precompute static 1 / sqrt(|age| * group_count) for every historical record once per lane.
    hist_scale = np.zeros(len(ages), dtype=np.float32)
    hist_mask = ages != 0
    if np.any(hist_mask):
        obs_of_rec = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        pos_in_obs = np.arange(len(ages), dtype=np.int64) - starts[obs_of_rec]
        b_rec = base_cnt[obs_of_rec]
        c_rec = cmd_cnt[obs_of_rec]
        if (not np.array_equal(ages == 0, pos_in_obs < b_rec)
                or not np.array_equal(ages > 0, (pos_in_obs >= b_rec) & (pos_in_obs < b_rec + c_rec))):
            raise ValueError("Non-canonical history ordering in lane shard")
        h_ages = ages[hist_mask]
        h_obs = obs_of_rec[hist_mask]
        group_cnt = np.where(h_ages > 0, cmd_cnt[h_obs], enm_cnt[h_obs])
        scale = 1.0 / np.sqrt(group_cnt.astype(np.float64) * np.abs(h_ages).astype(np.float64))
        hist_scale[hist_mask] = scale.astype(np.float32)

    private = {int(k): (tuple(v[0]), tuple(v[1])) for k, v in private_raw.items()}
    event_bias = None
    if shifts:
        event_bias = np.zeros(len(act_lengths), dtype=np.float32)
        ends = act_counts.cumsum()
        previous = -1
        for i, values in shifts:
            if (type(i) is not int or not previous < i < len(action) or not macro[i] or not mode[i]
                    or act_counts[i] < 2 or not isinstance(values, list) or len(values) != act_counts[i]):
                raise ValueError("Invalid exploration menu")
            previous = i
            event_bias[ends[i] - act_counts[i]:ends[i]] = values
        if not np.isfinite(event_bias).all():
            raise ValueError("Invalid exploration offsets")

    shard = LaneShard(event_bias=event_bias,
        lane=lane, version=version, private=private,
        traj=traj, step=step, macro=macro, mode=mode, sizes=sizes,
        act_counts=act_counts, act_widths=act_widths,
        action=action, logp=logp, reward=reward, terminal=terminal,
        ages=ages, lengths=lengths, ids=ids, weights=weights, refs=refs,
        act_lengths=act_lengths, act_ids=act_ids, act_weights=act_weights,
        base_cnt=base_cnt, cmd_cnt=cmd_cnt, enm_cnt=enm_cnt,
        short_sizes=short_sizes, hist_scale=hist_scale,
    )
    return shard, stream


def decode(data, lane, version, manifest):
    """Legacy object-list decode for unit tests and non-flat callers."""
    shard, stream = decode_flat(data, lane, version, manifest, verify_crc=True)
    lengths = shard.lengths
    offsets = np.empty(len(lengths) + 1, np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])

    act_offsets = np.empty(len(shard.act_lengths) + 1, np.int64)
    act_offsets[0] = 0
    np.cumsum(shard.act_lengths, out=act_offsets[1:])

    ids_i32 = shard.ids.astype(np.int32, copy=False)
    act_ids_i32 = shard.act_ids.astype(np.int32, copy=False)
    obs = []
    t = n = 0
    for j in range(len(shard.traj)):
        trajectory = int(shard.traj[j])
        stp = int(shard.step[j])
        mac = bool(shard.macro[j])
        size = int(shard.sizes[j])
        count = int(shard.act_counts[j])
        width = int(shard.act_widths[j])
        width_short = int(shard.short_sizes[j])
        span = slice(offsets[t], offsets[t + size])
        a_ids = np.zeros((count, width), dtype=np.int32)
        a_w = np.zeros((count, width), dtype=np.float32)
        for c in range(count):
            a0, a1 = int(act_offsets[n + c]), int(act_offsets[n + c + 1])
            k = a1 - a0
            if k:
                a_ids[c, :k] = act_ids_i32[a0:a1]
                a_w[c, :k] = shard.act_weights[a0:a1]
        x = dict(
            history_age=shard.ages[t:t + size], short_size=width_short,
            lengths=lengths[t:t + size], ids=ids_i32[span], weights=shard.weights[span],
            action_ids=a_ids, action_weights=a_w, refs=shard.refs[n:n + count],
        )
        if shard.event_bias is not None:
            x["event_bias"] = shard.event_bias[n:n + count]
        obs.append(Observation(lane, trajectory, stp, dict(macro=mac, mode=int(shard.mode[j]), packed=x),
                               dict(bindings=range(count)), *shard.private[trajectory]))
        t += size
        n += count
    rows = [Decision(obs[i], int(shard.action[i]), version, float(shard.logp[i]),
                     float(shard.reward[i]), bool(shard.terminal[i]))
            for i in range(len(shard.action))]
    if len(obs) > len(rows):
        from dataclasses import replace
        rows[-1] = replace(rows[-1], cut_successor=obs[-1])
    return rows, stream


class FlatBatch:
    """Complete multi-lane collection stored as flat contiguous NumPy arrays (zero Python per-row loops)."""

    def __init__(self, shards):
        if not shards:
            raise ValueError("Empty collection")
        n_dec = sum(len(s.action) for s in shards)
        n_cuts = sum(len(s.traj) - len(s.action) for s in shards)
        n_obs = n_dec + n_cuts
        self.n_decisions = n_dec
        self.n_obs = n_obs
        self.behavior_version = shards[0].version

        self.action = np.empty(n_dec, dtype=np.int64)
        self.behavior_logp = np.empty(n_dec, dtype=np.float32)
        self.reward = np.empty(n_dec, dtype=np.float32)
        self.terminal = np.empty(n_dec, dtype=np.bool_)
        self.cut = np.empty(n_dec, dtype=np.bool_)
        self.successor = np.empty(n_dec, dtype=np.int64)
        self.lane = np.empty(n_obs, dtype=np.int32)
        self.trajectory = np.empty(n_obs, dtype=np.int64)
        self.step = np.empty(n_obs, dtype=np.int32)
        self.macro = np.empty(n_obs, dtype=np.bool_)
        self.mode = np.empty(n_obs, dtype=np.int64)
        self.rec_counts = np.empty(n_obs, dtype=np.int32)
        self.act_counts = np.empty(n_obs, dtype=np.int32)
        self.base_cnt = np.empty(n_obs, dtype=np.int32)
        self.cmd_cnt = np.empty(n_obs, dtype=np.int32)
        self.enm_cnt = np.empty(n_obs, dtype=np.int32)
        self.short_size = np.empty(n_obs, dtype=np.int32)
        self.private_idx = np.empty(n_obs, dtype=np.int32)

        priv_map = {}
        priv_list = []
        max_priv_len = 0

        def intern_private(rec):
            nonlocal max_priv_len
            idx = priv_map.get(rec)
            if idx is None:
                if len(rec[0]) != len(rec[1]):
                    raise ValueError("Misaligned private records")
                idx = len(priv_list)
                priv_map[rec] = idx
                priv_list.append(rec)
                if len(rec[0]) > max_priv_len:
                    max_priv_len = len(rec[0])
            return idx

        dec_pos = 0
        cut_pos = n_dec

        rec_starts = np.empty(n_obs, dtype=np.int64)
        term_counts = np.empty(n_obs, dtype=np.int32)
        term_starts = np.empty(n_obs, dtype=np.int64)
        act_starts = np.empty(n_obs, dtype=np.int64)
        act_term_counts = np.empty(n_obs, dtype=np.int32)
        act_term_starts = np.empty(n_obs, dtype=np.int64)

        global_rec = global_term = global_act = global_act_term = 0
        use_u16 = all(s.ids.dtype == np.uint16 and s.act_ids.dtype == np.uint16 for s in shards)
        id_dtype = np.uint16 if use_u16 else np.int32

        for s in shards:
            if s.version != self.behavior_version:
                raise ValueError("Mixed behavior versions across lanes")
            k = len(s.action)
            m = len(s.traj)
            has_cut = m == k + 1
            lane_id = s.lane

            s_rec_starts = np.empty(m, dtype=np.int64)
            s_rec_starts[0] = 0
            if m > 1:
                np.cumsum(s.sizes[:-1], out=s_rec_starts[1:])
            s_term_counts = np.add.reduceat(s.lengths, s_rec_starts).astype(np.int32)
            s_term_starts = np.empty(m, dtype=np.int64)
            s_term_starts[0] = 0
            if m > 1:
                np.cumsum(s_term_counts[:-1], out=s_term_starts[1:])

            s_act_starts = np.empty(m, dtype=np.int64)
            s_act_starts[0] = 0
            if m > 1:
                np.cumsum(s.act_counts[:-1], out=s_act_starts[1:])
            s_act_term_counts = np.add.reduceat(s.act_lengths, s_act_starts).astype(np.int32)
            s_act_term_starts = np.empty(m, dtype=np.int64)
            s_act_term_starts[0] = 0
            if m > 1:
                np.cumsum(s_act_term_counts[:-1], out=s_act_term_starts[1:])

            # Vectorized trajectory -> private_idx lookup (typically ~10 unique trajectories per lane).
            t_keys = np.array(sorted(s.private), dtype=np.int64)
            t_vals = np.array([intern_private(s.private[int(t)]) for t in t_keys], dtype=np.int32)
            pos_in_keys = np.searchsorted(t_keys, s.traj)
            if np.any(pos_in_keys >= len(t_keys)) or not np.array_equal(t_keys[pos_in_keys], s.traj):
                raise ValueError("Missing private episode record")
            s_pidx = t_vals[pos_in_keys]

            sl = slice(dec_pos, dec_pos + k)
            self.lane[sl] = lane_id
            self.trajectory[sl] = s.traj[:k]
            self.step[sl] = s.step[:k]
            self.macro[sl] = s.macro[:k]
            self.mode[sl] = s.mode[:k]
            self.private_idx[sl] = s_pidx[:k]
            self.rec_counts[sl] = s.sizes[:k]
            self.act_counts[sl] = s.act_counts[:k]
            self.base_cnt[sl] = s.base_cnt[:k]
            self.cmd_cnt[sl] = s.cmd_cnt[:k]
            self.enm_cnt[sl] = s.enm_cnt[:k]
            self.short_size[sl] = s.short_sizes[:k]
            rec_starts[sl] = global_rec + s_rec_starts[:k]
            term_counts[sl] = s_term_counts[:k]
            term_starts[sl] = global_term + s_term_starts[:k]
            act_starts[sl] = global_act + s_act_starts[:k]
            act_term_counts[sl] = s_act_term_counts[:k]
            act_term_starts[sl] = global_act_term + s_act_term_starts[:k]

            self.action[sl] = s.action
            self.behavior_logp[sl] = s.logp
            self.reward[sl] = s.reward
            self.terminal[sl] = s.terminal

            # Vectorized cut & successor computation.
            idx_range = np.arange(dec_pos, dec_pos + k, dtype=np.int64)
            succ = idx_range + 1
            succ[s.terminal] = idx_range[s.terminal]
            cut_flags = s.terminal.copy()
            if not bool(s.terminal[-1]):
                if not has_cut:
                    raise ValueError("Missing cut successor")
                cut_flags[-1] = True
                succ[-1] = cut_pos
            self.cut[sl] = cut_flags
            self.successor[sl] = succ

            if has_cut:
                self.lane[cut_pos] = lane_id
                self.trajectory[cut_pos] = s.traj[k]
                self.step[cut_pos] = s.step[k]
                self.macro[cut_pos] = s.macro[k]
                self.mode[cut_pos] = s.mode[k]
                self.private_idx[cut_pos] = s_pidx[k]
                self.rec_counts[cut_pos] = s.sizes[k]
                self.act_counts[cut_pos] = s.act_counts[k]
                self.base_cnt[cut_pos] = s.base_cnt[k]
                self.cmd_cnt[cut_pos] = s.cmd_cnt[k]
                self.enm_cnt[cut_pos] = s.enm_cnt[k]
                self.short_size[cut_pos] = s.short_sizes[k]
                rec_starts[cut_pos] = global_rec + s_rec_starts[k]
                term_counts[cut_pos] = s_term_counts[k]
                term_starts[cut_pos] = global_term + s_term_starts[k]
                act_starts[cut_pos] = global_act + s_act_starts[k]
                act_term_counts[cut_pos] = s_act_term_counts[k]
                act_term_starts[cut_pos] = global_act_term + s_act_term_starts[k]
                cut_pos += 1

            dec_pos += k
            global_rec += len(s.ages)
            global_term += len(s.ids)
            global_act += len(s.act_lengths)
            global_act_term += len(s.act_ids)

        self.rec_starts = rec_starts
        self.term_counts = term_counts
        self.term_starts = term_starts
        self.act_starts = act_starts
        self.act_term_counts = act_term_counts
        self.act_term_starts = act_term_starts
        self.terminal_count = int(self.terminal.sum())

        # decode_flat validated the ages and folded them into counts and hist_scale.
        self.lengths = np.empty(global_rec, dtype=np.int32)
        self.hist_scale = np.empty(global_rec, dtype=np.float32)
        self.ids = np.empty(global_term, dtype=id_dtype)
        self.weights = np.empty(global_term, dtype=np.float32)
        self.refs = np.empty((global_act, 2), dtype=np.int32)
        self.act_lengths = np.empty(global_act, dtype=np.int32)
        self.act_ids = np.empty(global_act_term, dtype=id_dtype)
        self.act_weights = np.empty(global_act_term, dtype=np.float32)
        self.event_bias = (np.zeros(global_act, dtype=np.float32)
                           if any(s.event_bias is not None for s in shards) else None)
        p_rec = p_term = p_act = p_act_term = 0
        for s in shards:
            nr, nt, na, nat = len(s.ages), len(s.ids), len(s.act_lengths), len(s.act_ids)
            self.lengths[p_rec:p_rec + nr] = s.lengths
            self.hist_scale[p_rec:p_rec + nr] = s.hist_scale
            self.ids[p_term:p_term + nt] = s.ids
            self.weights[p_term:p_term + nt] = s.weights
            self.refs[p_act:p_act + na] = s.refs
            self.act_lengths[p_act:p_act + na] = s.act_lengths
            self.act_ids[p_act_term:p_act_term + nat] = s.act_ids
            self.act_weights[p_act_term:p_act_term + nat] = s.act_weights
            if s.event_bias is not None:
                self.event_bias[p_act:p_act + na] = s.event_bias
            p_rec += nr
            p_term += nt
            p_act += na
            p_act_term += nat
            s.ages = s.lengths = s.hist_scale = s.ids = s.weights = None
            s.refs = s.act_lengths = s.act_ids = s.act_weights = None

        self.private_ids = np.zeros((len(priv_list), max_priv_len), dtype=np.int64)
        self.private_slots = np.zeros((len(priv_list), max_priv_len), dtype=np.int64)
        for i, (f_ids, f_slots) in enumerate(priv_list):
            if f_ids:
                self.private_ids[i, :len(f_ids)] = f_ids
                self.private_slots[i, :len(f_slots)] = f_slots

    def release_arrays(self):
        """Free large CPU flat arrays once uploaded to the accelerator."""
        self.lengths = self.hist_scale = None
        self.ids = self.weights = self.refs = None
        self.act_lengths = self.act_ids = self.act_weights = None
        self.private_ids = self.private_slots = None

    def __len__(self):
        return self.n_decisions

    def validate(self, behavior_version):
        """Vectorized equivalent of schema14_learner._validate."""
        if self.behavior_version != behavior_version:
            raise ValueError("Unexpected behavior version")
        n = self.n_decisions
        if not (np.isfinite(self.behavior_logp).all() and np.all(self.behavior_logp <= 0)
                and np.isfinite(self.reward).all()):
            raise ValueError("Invalid behavior logp or reward")
        if np.any(self.action < 0) or np.any(self.action >= self.act_counts[:n]):
            raise ValueError("Invalid local action index")
        if np.any(self.lane < 0) or np.any(self.trajectory < 0) or np.any(self.step < 0):
            raise ValueError("Invalid or duplicate lane/trajectory/step")
        non_term = ~self.terminal
        if np.any(non_term):
            idx = np.flatnonzero(non_term)
            nxt = self.successor[idx]
            if (not np.array_equal(self.lane[nxt], self.lane[idx])
                    or not np.array_equal(self.mode[nxt], self.mode[idx])
                    or not np.array_equal(self.trajectory[nxt], self.trajectory[idx])
                    or not np.array_equal(self.step[nxt], self.step[idx] + 1)):
                raise ValueError("Missing or mismatched trajectory successor")
        lane, episode, step = self.lane[:n], self.trajectory[:n], self.step[:n]
        order = np.lexsort((step, episode, lane))
        prev, cur = order[:-1], order[1:]
        same = (lane[prev] == lane[cur]) & (episode[prev] == episode[cur])
        if np.any(same & ((step[prev] == step[cur]) | self.terminal[prev])):
            raise ValueError("Invalid or duplicate lane/trajectory/step")
        return self.successor
