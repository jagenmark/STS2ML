"""Mix 8-row sequences into 512-row micros, preserving native owner-local references."""

from dataclasses import replace
import random
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .overlap_collect import ForestBlock
from .block_transfer import Bounds, Transfers
from .packed_batch import PackedBatch, collate
from .packed_learner import target_pass

CHUNK = 8
MICRO = 512
LANES = 24
GROUPS = 8


def row_plan(count, version, macro):
    """Three full lanes per working set. Every micro draws from all three."""
    rng = np.random.default_rng(15 + version)
    for group in range(GROUPS):
        lanes = np.arange(group, LANES, GROUPS)
        starts = np.stack([rng.permutation(count // CHUNK) * CHUNK + i * count for i in lanes], 1)
        ids = (starts.reshape(-1, 1) + np.arange(CHUNK)).reshape(-1, MICRO)
        # Stable within each domain. Never sort on a label, action or reward.
        ids = np.take_along_axis(ids, np.argsort(macro[ids], axis=1, kind="stable"), axis=1)
        yield lanes, ids


def epochs(size, version, effective_rows=4096):
    """Two independent balanced assignments of packed micros to Adam steps."""
    if effective_rows not in (4096, 8192) or not size or size * MICRO % effective_rows:
        raise ValueError("Invalid balanced step geometry")
    per_group = effective_rows // (GROUPS * MICRO)
    rng = random.Random(15 + version)
    groups = np.arange(size).reshape(GROUPS, -1).tolist()
    for _ in range(2):
        for g in groups:
            rng.shuffle(g)
        for j in range(0, len(groups[0]), per_group):
            step = [i for g in groups for i in g[j : j + per_group]]
            rng.shuffle(step)
            yield step


def offsets(lengths):
    return np.cumsum(lengths, dtype=np.int64) - lengths


def expand(lengths, ids):
    """Map permuted ragged positions back to their original flat indices."""
    sizes = lengths[ids]
    delta = np.repeat(offsets(lengths)[ids] - offsets(sizes), sizes)
    return np.arange(len(delta)) + delta, delta


def merge(blocks, ids):
    """Disjoint union of public DAGs. Reorder owners only, then reuse ForestBlock.public."""
    block = ForestBlock.__new__(ForestBlock)
    cat = np.concatenate

    def column(name):
        return cat([getattr(b, name) for b in blocks])

    records = offsets([len(b.tag_ids) for b in blocks])

    def shifted(name, base):
        return cat([getattr(b, name) + k for b, k in zip(blocks, base, strict=True)])

    block.levels = [
        tuple(
            cat(
                [
                    b.levels[level][j] + shift if j < 3 else b.levels[level][j]
                    for b, shift in zip(blocks, records, strict=True)
                ]
            )
            for j in range(4)
        )
        for level in range(6)
    ]
    block.targets, block.links = (shifted(name, records) for name in ("targets", "links"))
    block.layouts, block.flags, block.ordinals, block.values = map(
        column, ("layouts", "flags", "ordinals", "values")
    )
    if len(block.values) >= 2**31:
        raise ValueError("CSR exceeds int32")
    block.offsets = cat(
        [np.zeros(1, np.int32)]
        + [
            b.offsets[1:] + int(k)
            for b, k in zip(blocks, offsets([len(b.values) for b in blocks]), strict=True)
        ]
    )
    width = max(b.tags.shape[1] for b in blocks)
    block.tags = cat([np.pad(b.tags, ((0, 0), (0, width - b.tags.shape[1]))) for b in blocks])
    block.tag_ids = shifted("tag_ids", offsets([len(b.tags) for b in blocks]))
    block.priors = column("priors")
    block.prior_ids = np.where(
        column("prior_ids") < 0, -1, shifted("prior_ids", offsets([len(b.priors) for b in blocks]))
    )

    lengths, menus = column("lengths"), column("menus")
    n = len(ids)
    if not np.array_equal(np.sort(ids), np.arange(len(lengths))):
        raise ValueError("Invalid owner permutation")
    block.mode, block.macro = column("mode")[ids], column("macro")[ids]
    block.lengths, block.menus = lengths[ids], menus[ids]
    board, _ = expand(lengths, ids)
    action, menu_delta = expand(menus, ids)
    # StreamBlock stores CLS as a row, normal positions as n+live_idx,
    # and pooled history as -1-group_idx. Rebase all three namespaces.
    order = column("order")[board]
    pools = order < 0
    cls = offsets(block.lengths)
    live = ~pools
    live[cls] = False
    block.order = np.empty_like(order)
    block.order[cls] = np.arange(n)
    block.order[live] = n + np.arange(live.sum())
    block.order[pools] = -1 - np.arange(pools.sum())
    # Live roots and pooled groups are in board traversal order in each source.
    original_live = np.empty(len(order), bool)
    original_live[board] = live
    live_pos = np.cumsum(original_live) - 1
    block.live = shifted("live", records)[live_pos[board[live]]]
    original_pools = np.empty(len(order), bool)
    original_pools[board] = pools
    group_pos = np.cumsum(original_pools) - 1
    group_order = group_pos[board[pools]]
    group_sizes = cat([np.bincount(b.groups) for b in blocks])
    hist, _ = expand(group_sizes, group_order)
    block.groups = np.repeat(np.arange(len(group_order)), group_sizes[group_order])
    block.hist = shifted("hist", records)[hist]
    block.scale = column("scale")[hist]
    block.act = shifted("act", records)[action]
    block.bias = column("bias")[action]
    block.routes = shifted("routes", offsets([len(b.act) for b in blocks]))[action] - menu_delta
    refs = shifted("refs", offsets([len(b.order) for b in blocks]))[action]
    board_delta = np.repeat(offsets(lengths)[ids] - cls, block.menus)
    block.refs = np.where(column("refs")[action] < 0, -1, refs - board_delta[:, None])
    return block


def gather(batch, lanes, ids):
    count = batch.count
    rows = [batch.lanes[i] for i in lanes]
    local = (ids // count // GROUPS) * count + ids % count

    def select(name):
        return np.concatenate([r[name][:count] for r in rows])[local]

    widths = [r["private"].shape[2] for r in rows]
    private = np.concatenate(
        [
            np.pad(r["private"][:, :count], ((0, 0), (0, 0), (0, max(widths) - w)))
            for r, w in zip(rows, widths, strict=True)
        ],
        1,
    )
    return select("choice"), select("aux"), private[:, local, :]


def training_batches(batch, version, pool, bounds):
    count = batch.count
    macro = batch.join("macro")
    target = 2 * MICRO
    for lanes, plan in row_plan(count, version, macro):
        blocks = []
        for i in lanes:
            for j in range(0, count, target):
                b = batch.pop((i, j))
                if not np.array_equal(b.macro, batch.lanes[i]["macro"][j : j + target]):
                    raise ValueError("Domain order mismatch")
                batch.expansion.update(
                    packed_records=len(b.tag_ids),
                    board_tokens=int(b.lengths.sum()),
                    board_pairs=int(b.lengths @ b.lengths),
                    menu_tokens=int(b.menus.sum()),
                    menu_pairs=int(b.menus @ b.menus),
                )
                blocks.append(b)
        ids = plan.ravel()
        forest = merge(blocks, (ids // count // GROUPS) * count + ids % count)
        del blocks
        choices, aux, private = gather(batch, lanes, ids)
        if (
            not np.array_equal(forest.macro, macro[ids])
            or choices.dtype != np.int64
            or choices.shape != ids.shape
            or (choices < 0).any()
            or (choices >= forest.menus).any()
            or aux.shape != (len(ids), 12)
            or aux.dtype != np.float32
            or private.ndim != 3
            or private.shape[:2] != (2, len(ids))
        ):
            raise ValueError("Misaligned sidecars")
        for j in range(0, len(ids), target):
            pool.next_block()
            parts = tuple(
                bounds.check(forest.public(k, k + MICRO), f"group{lanes[0]}_{k}")
                for k in (j, j + MICRO)
            )
            sl = slice(j, j + target)
            c, p, a = pool.move(
                (
                    torch.from_numpy(choices[sl]),
                    tuple(torch.from_numpy(x[sl]).long() for x in private),
                    torch.from_numpy(aux[sl]),
                )
            )
            for pos, part in enumerate(pool.move(tuple(parts))):
                sub = slice(pos * MICRO, (pos + 1) * MICRO)
                yield (
                    ids[sl][sub],
                    PackedBatch(part, c[sub], tuple(x[sub] for x in p), a[sub], None),
                )
        del forest


def stage(batch, learner, monitor, device):
    pool = Transfers(device, prefetch=torch.device(device).type == "cuda")
    predicted, training, order = [], [], []
    try:
        for ids, sl in training_batches(batch, learner.version, pool, Bounds()):
            monitor.check()
            predicted.append(target_pass(learner.model, sl, temperature=learner.temperature))
            training.append(sl)
            order.append(ids)
        ids = np.concatenate(order)
        if batch.blocks or not np.array_equal(np.sort(ids), np.arange(LANES * batch.count)):
            raise ValueError("Lost rollout rows")
        perm = torch.from_numpy(ids).to(device)
        # Restore lane order before split credit, including the cut bootstraps.
        outputs = torch.cat(predicted)
        outputs = torch.empty_like(outputs).index_copy_(0, perm, outputs)
        macro = batch.join("macro")
        cuts = [batch.lanes[i] for i in range(LANES) if batch.lanes[i]["cut"] is not None]
        if cuts:
            private = tuple(
                pad_sequence(
                    [torch.from_numpy(r["private"][k, -1]).long() for r in cuts], batch_first=True
                )
                for k in range(2)
            )
            rows = [r["cut"] for r in cuts]
            packed = collate(rows, private=private)
            boot = target_pass(learner.model, packed.to(device), temperature=learner.temperature)
            outputs = torch.cat((outputs, boot))
            macro = np.concatenate((macro, [d.macro for d in rows]))
        return training, perm, outputs, torch.from_numpy(macro).to(device)
    finally:
        pool.close()


def attach(training, labels, perm):
    return [replace(b, targets=t) for b, t in zip(training, labels[perm].split(MICRO), strict=True)]
