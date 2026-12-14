"""One local numeric lane shard. No host objects, learned values or Python pickle."""
from io import BytesIO
import json
import zlib

import numpy as np

from schema14_learner import Observation, Decision


def encode(rows, stream):
    obs = [r.observation for r in rows]
    if not rows or any(r.behavior_version != stream["last_version"] for r in rows):
        raise ValueError("Missing or mixed behavior rows")
    if any(r.cut_successor is not None for r in rows[:-1]):
        raise ValueError("Only final cuts can be published")
    if rows[-1].cut_successor is not None:
        obs.append(rows[-1].cut_successor)
    private = {}
    meta = []
    terms, weights, lengths, refs, actions, coefficients = [], [], [], [], [], []
    for o in obs:
        p = o.public["packed"]
        ids = p["public_ids"][0]
        used = ids != 0
        terms.append(ids[used])
        weights.append(p["public_weights"][0][used])
        lengths.append(used.sum(1))
        refs.append(p["refs"])
        actions.append(p["action_ids"].ravel())
        coefficients.append(p["action_weights"].ravel())
        record = o.future_ids, o.future_slots
        if o.lane != stream["lane"] or private.setdefault(o.trajectory, record) != record:
            raise ValueError("Changed lane or private episode record")
        meta.append((o.trajectory, o.step, o.public["macro"], len(ids), *p["action_ids"].shape))
    choices = [(r.action, r.behavior_logp, r.reward, r.terminal) for r in rows]
    header = json.dumps([stream, meta, private, choices], allow_nan=False, separators=(",", ":"))
    buf = BytesIO()
    np.savez(buf, header=np.frombuffer(header.encode(), np.uint8),
             ages=np.concatenate([o.public["packed"]["history_age"][0] for o in obs]).astype(np.int32),
             ids=np.concatenate(terms).astype(np.int32), weights=np.concatenate(weights),
             lengths=np.concatenate(lengths).astype(np.int32), refs=np.concatenate(refs).astype(np.int32),
             actions=np.concatenate(actions).astype(np.int32), coefficients=np.concatenate(coefficients))
    return zlib.compress(buf.getbuffer(), 1)


def decode(data, lane, version, manifest):
    raw = zlib.decompressobj()
    content = raw.decompress(data, 256 * 1024**2)
    if not raw.eof or raw.unused_data:
        raise ValueError("Invalid lane compression")
    with np.load(BytesIO(content), allow_pickle=False) as archive:
        stream, meta, private, choices = json.loads(archive["header"].tobytes())
        ages = archive["ages"]
        ids, weights = archive["ids"], archive["weights"]
        lengths, refs = archive["lengths"], archive["refs"]
        actions, coefficients = archive["actions"], archive["coefficients"]
    if (stream["lane"] != lane or stream["last_version"] != version
            or stream["manifest"] != manifest or len(meta) != len(choices) + int(not choices[-1][3])):
        raise ValueError("Lane identity or cut mismatch")
    private = {int(k): (tuple(v[0]), tuple(v[1])) for k, v in private.items()}
    offsets = np.empty(len(lengths) + 1, np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    # Precompute the compressed board lengths in bulk. Count each nonempty
    # history group once, regardless of the number of records in its pool.
    sizes = np.fromiter((item[3] for item in meta), dtype=np.int64)
    if np.any(sizes < 1) or sizes.sum() != len(ages) or len(ages) != len(lengths):
        raise ValueError("Invalid lane lengths")
    starts = sizes.cumsum() - sizes
    short = np.add.reduceat(ages == 0, starts)
    short += np.logical_or.reduceat(ages > 0, starts)
    short += np.logical_or.reduceat(ages < 0, starts)
    obs = []
    t = n = a = 0
    for (trajectory, step, macro, size, count, width), width_short in zip(meta, short.tolist(), strict=True):
        span = slice(offsets[t], offsets[t + size])
        act = slice(a, a + count * width)
        age = ages[t:t+size]
        x = dict(history_age=age, short_size=width_short, lengths=lengths[t:t+size],
                 ids=ids[span], weights=weights[span],
                 action_ids=actions[act].reshape(count, width),
                 action_weights=coefficients[act].reshape(count, width), refs=refs[n:n+count])
        obs.append(Observation(lane, trajectory, step, dict(macro=macro, packed=x),
                               dict(bindings=range(count)), *private[trajectory]))
        t += size
        n += count
        a += count * width
    if (t != len(ages) or t != len(lengths) or n != len(refs) or a != len(actions) or a != len(coefficients)
            or offsets[-1] != len(ids) or len(weights) != len(ids)):
        raise ValueError("Inconsistent lane offsets")
    rows = [Decision(obs[i], action, version, logp, reward, terminal)
            for i, (action, logp, reward, terminal) in enumerate(choices)]
    if len(obs) > len(rows):
        from dataclasses import replace
        rows[-1] = replace(rows[-1], cut_successor=obs[-1])
    return rows, stream
