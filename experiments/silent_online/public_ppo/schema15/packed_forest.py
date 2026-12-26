"""Compile immutable public records once, then gather a compact DAG per slice."""

import numpy as np

from .accelerated import SPECS, kernels
from .manifest import MAIN, REFERENCES, VOCAB


def _age(row):
    ordinal, age = row.live.pairs[0]
    if ordinal != 0 or MAIN[row.role].fields[0] != "age":
        raise ValueError("Missing history age")
    return abs(age)


def _index(data):
    return np.frombuffer(data, np.int64)


def _tensor(a):
    import torch

    return torch.from_numpy(a if a.flags.writeable else a.copy())


class PublicForest:
    """Only structure is shared. Recompute all learned quantities at every forward."""

    def __init__(self, decisions):
        self.decisions = tuple(decisions)
        native = kernels()
        # The same frozen decision can occur in multiple trajectories. Bindings
        # and mode are validated even when just the immutable roots are shared.
        unique = {}
        cache = native.new_cache()
        order = []
        for d in self.decisions:
            key = id(d.board), id(d.menu)
            if key in unique:
                if unique[key][1] is not d:
                    native.validate(d, REFERENCES, len(VOCAB), cache)
            else:
                unique[key] = len(unique), d
            order.append(unique[key][0])
        roots, rows, levels, sparse, targets, links = native.forest(
            tuple(d for _, d in unique.values()), REFERENCES, len(VOCAB), SPECS, cache
        )
        per_owner = [_index(x).tolist() for x in roots]
        self.roots = [per_owner[i] for i in order]
        self.levels = [
            (_index(r), _index(p), _index(c), np.frombuffer(w, np.float32)) for r, p, c, w in levels
        ]
        self.targets, self.links = _index(targets), _index(links)
        self.offsets, self.layouts, self.flags, self.ordinals, self.values = (
            np.frombuffer(data, dtype)
            for data, dtype in zip(
                sparse, (np.int32, np.uint16, np.uint8, np.uint8, np.float32), strict=True
            )
        )
        tags, priors = {}, {}
        self.tag_ids = np.array([tags.setdefault(r.tags, len(tags)) for r in rows], np.int64)
        # A StaticPrior's equality hash scans all 128 floats. Rows own the
        # immutable objects throughout this call, so hash each identity once.
        by_id = {id(None): -1}
        for r in rows:
            if id(r.prior) not in by_id:
                by_id[id(r.prior)] = priors.setdefault(r.prior, len(priors))
        self.prior_ids = np.fromiter((by_id[id(r.prior)] for r in rows), np.int64, len(rows))
        width = max(map(len, tags), default=0)
        self.tags = np.array([t + (0,) * (width - len(t)) for t in tags], np.int64)
        self.priors = np.array([p.row for p in priors], np.float32).reshape(-1, 128)
        # Pooling uses the original age, even when two ages round to the same
        # FP32 feature. Cache owner-local history positions, not learned data.
        self.history = {}
        for _, d in unique.values():
            self.history[id(d.board)] = tuple(
                [(j, _age(r)) for j, r in enumerate(d.board) if r.role == role]
                for role in ("history", "past_enemy")
            )

    def slice(self, indices, **sidecars):
        from .packed_batch import collate

        indices = tuple(indices)
        return collate(
            [self.decisions[i] for i in indices],
            _forest=self,
            _roots=[self.roots[i] for i in indices],
            **sidecars,
        )

    def sparse(self, ids):
        from .packed_batch import SparseSlice

        start = self.offsets[ids]
        counts = self.offsets[ids + 1] - start
        offsets = np.empty(len(ids) + 1, np.int32)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        loc = np.arange(offsets[-1], dtype=np.int32) + np.repeat(start - offsets[:-1], counts)
        return SparseSlice(
            _tensor(offsets),
            _tensor(self.layouts[ids]),
            _tensor(self.flags[ids]),
            _tensor(self.ordinals[loc]),
            _tensor(self.values[loc]),
        )

    def plan(self, live, history, actions):
        import torch
        from .packed_batch import Level, SparseSlice

        sparse_bufs, uniq_tags, uniq_priors, dst_b, prior_inv_b, plans_raw, tag_inv_b, live_b, hist_b, act_b = (
            kernels().forest_plan(
                tuple(self.levels),
                self.targets,
                self.links,
                self.offsets,
                self.layouts,
                self.flags,
                self.ordinals,
                self.values,
                self.tag_ids,
                self.prior_ids,
                len(self.tags),
                len(self.priors),
                np.ascontiguousarray(live, dtype=np.int64),
                np.ascontiguousarray(history, dtype=np.int64),
                np.ascontiguousarray(actions, dtype=np.int64),
            )
        )
        off_b, lay_b, flg_b, ord_b, val_b, rows_b = sparse_bufs
        sparse = SparseSlice(
            _tensor(np.frombuffer(off_b, np.int32)),
            _tensor(np.frombuffer(lay_b, np.uint16)),
            _tensor(np.frombuffer(flg_b, np.uint8)),
            _tensor(np.frombuffer(ord_b, np.uint8)),
            _tensor(np.frombuffer(val_b, np.float32)),
            _tensor(np.frombuffer(rows_b, np.int32)),
        )
        plans = tuple(
            Level(
                torch.arange(start, start + count),
                _tensor(np.frombuffer(par_b, np.int64)),
                _tensor(np.frombuffer(w_b, np.float32)),
                _tensor(np.frombuffer(conn_b, np.int64)),
                _tensor(np.frombuffer(link_b, np.int64)),
                _tensor(np.frombuffer(edg_b, np.int64)),
            )
            for start, count, par_b, w_b, conn_b, link_b, edg_b in plans_raw
        )
        tag_ids = np.frombuffer(uniq_tags, np.int64)
        prior_ids = np.frombuffer(uniq_priors, np.int64)
        return (
            sparse,
            _tensor(self.tags[tag_ids]),
            _tensor(self.priors[prior_ids]),
            _tensor(np.frombuffer(dst_b, np.int64)),
            _tensor(np.frombuffer(prior_inv_b, np.int64)),
            plans,
            _tensor(np.frombuffer(tag_inv_b, np.int64)),
            _tensor(np.frombuffer(live_b, np.int64)),
            _tensor(np.frombuffer(hist_b, np.int64)),
            _tensor(np.frombuffer(act_b, np.int64)),
        )
