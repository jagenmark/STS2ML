"""Private numeric rollout format. Only validated public inputs enter the actor."""
from dataclasses import replace
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sysconfig

import numpy as np
import torch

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

    def __init__(self, vocab):
        # No row, lookup table or trained activation crosses vocabularies.
        vocab = dict(vocab)
        @lru_cache(maxsize=8192)
        def record(items):
            return next(_encode([dict(items)], vocab))
        self.record = record
        self.compiled = projection()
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
        ordered, age, mapped = self.layout(public, menu)
        refs = np.asarray(mapped, dtype=np.int64)
        if refs.shape != (n, 2):
            raise ValueError("Expected two action references")
        ids, weights = self._matrix(ordered)
        actions, aw = self._matrix(menu["records"])
        return dict(history_age=np.array([age], dtype=np.int64), public_ids=ids[None], public_weights=weights[None],
                    action_ids=actions, action_weights=aw, refs=refs,
                    valid=np.ones((1, t), bool), owner=np.zeros(n, np.int64),
                    macro=np.array([public["macro"]]))


def compact(obs, batch):
    # The binding index is local to this exact ordered menu. Host commands have
    # already executed. Keep no simulator objects or learned activations.
    return replace(obs, public=dict(macro=obs.public["macro"], packed=batch),
                   actions=dict(bindings=range(len(batch["refs"]))))


def gather(observations, *, sparse=False):
    """Match the reference's local padding and reduction order for every microbatch."""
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
                valid=np.zeros((b,t), bool), macro=np.empty(b, bool))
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
    data = dict(valid=valid, history_age=ages, macro=np.array([o.public["macro"] for o in observations]),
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


def _prepare(observations, actions, indices, pin):
    """Prepare a microbatch on CPU, keeping private fields outside the public dict."""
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
