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
        from .packed_batch import Level

        # Descend the selected roots and keep every incoming edge. All linked
        # enemies are already present as live roots of their respective owners.
        active = np.zeros(len(self.layouts), bool)
        active[live] = active[history] = active[actions] = True
        local = np.empty(len(active), np.int64)
        selected = []
        for records, parents, children, weights in reversed(self.levels):
            take = active[parents]
            edges = children[take]
            active[edges] = True
            ids = records[active[records]]
            local[ids] = np.arange(len(ids))
            selected.append((ids, parents[take], edges, weights[take]))
        selected.reverse()
        records = np.concatenate([r for r, *_ in selected])
        plans = []
        target = np.full(len(active), -1, np.int64)
        target[self.targets] = self.links
        start = 0
        for ids, parents, edges, weights in selected:
            connected = np.flatnonzero(target[ids] >= 0)
            plans.append(
                Level(
                    torch.arange(start, start + len(ids)),
                    _tensor(local[parents]),
                    _tensor(weights),
                    _tensor(connected),
                    _tensor(local[target[ids[connected]]]),
                    _tensor(local[edges]),
                )
            )
            start += len(ids)
        local[selected[5][0]] += len(selected[2][0])
        tag_ids, tag_inverse = np.unique(self.tag_ids[records], return_inverse=True)
        priors = self.prior_ids[records]
        dst = np.flatnonzero(priors >= 0)
        prior_ids, inverse = np.unique(priors[dst], return_inverse=True)
        return (
            self.sparse(records),
            _tensor(self.tags[tag_ids]),
            _tensor(self.priors[prior_ids]),
            _tensor(dst),
            _tensor(inverse),
            tuple(plans),
            _tensor(tag_inverse),
            _tensor(local[live]),
            _tensor(local[history]),
            _tensor(local[actions]),
        )
