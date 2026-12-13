"""One PPO update per rollout, with optional one-generation behavior lag."""

import hashlib
import logging
import os
from time import perf_counter
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import cache
from itertools import islice
from importlib import import_module

import numpy as np
import torch
from service import weights
from numeric import chunk_layout, positions, unpack, SCHEMA
from pipeline_state import DEFAULT_MINIBATCH, HORIZON, LANES, MINIBATCH, REWARD_WEIGHTS, STEP_LIMIT_PENALTY, actor_lanes
from settings import DEFAULT_GAMMA, discount_factor
from rollout_shard import TrainingBoard, expand_row

GAMMA = discount_factor(os.getenv("PUBLIC_GAMMA", DEFAULT_GAMMA))
LAMBDA = 0.95
LOGGER = logging.getLogger(__name__)


def adam_optimizer(parameters, saved_state=None, *, learning_rate=None):
    opt = torch.optim.Adam(parameters, lr=1e-4, eps=1e-5)
    if saved_state is not None:
        opt.load_state_dict(saved_state)
    if learning_rate is not None:
        for group in opt.param_groups:
            group["lr"] = learning_rate
    return opt


def advantages(rewards, values, next_values, terminal, cuts):
    gae = 0.0
    result = np.zeros(len(rewards), np.float32)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + GAMMA * (1 - int(terminal[t])) * next_values[t] - values[t]
        gae = delta + (0.0 if cuts[t] else GAMMA * LAMBDA * gae)
        result[t] = gae
    return result


def prepare(prefetched, gen, seen, *, diagnostics=True, rollout=None, act1_elite_bonus=0.0):
    rows = []
    arrays = []
    advs = []
    ablated = []
    macro_targets = []
    episode_aux = []
    fight_aux = []
    lanes = actor_lanes(SCHEMA)
    actors = range(LANES // lanes)
    if set(prefetched) != set(actors):
        raise ValueError(f"Incomplete or unexpected actor set for rollout {gen}")
    for actor in actors:
        data = prefetched.pop(actor).result()
        keys = (
            "action",
            "logp",
            "value",
            "reward",
            "next_v",
            "done",
            "cut",
            "lane",
            "seed",
            "episode_step",
            "parts",
        )
        if SCHEMA >= 10:
            keys += ("combat", "macro_v", "next_combat", "next_macro_v")
        if SCHEMA >= 12:
            from schema12_aux import AUX_FIELDS, AUX_OUTPUTS, BACKFILL_FIELDS, MAX_BACKFILL_PER_LANE

            keys += AUX_FIELDS
        arr = {k: data[k] for k in keys}
        if "origin" in data:
            arr["origin"] = data["origin"]
        off = data["offsets"]
        count = lanes * HORIZON
        arr["step_limit"] = data["step_limit"] if "step_limit" in data else np.zeros(count, dtype=bool)
        if rollout:
            rollout.validate(data, actor)
        if (int(data["schema"]) != SCHEMA or data["version"] != gen
                or any(len(values) != count for values in arr.values())
                or len(off) != count + 1
                or not np.array_equal(arr["lane"], np.repeat(range(lanes * actor, lanes * (actor + 1)), HORIZON))
                or not arr["cut"][HORIZON - 1::HORIZON].all()):
            raise ValueError(f"Invalid shard schema, lane or horizon for rollout {gen}, actor {actor}")
        if SCHEMA >= 12 and (
            arr["aux_target"].shape != (count, AUX_OUTPUTS) or arr["aux_target"].dtype != np.float32
            or not np.isfinite(arr["aux_target"]).all()
            or arr["aux_mask"].shape != (count, AUX_OUTPUTS) or arr["aux_mask"].dtype != np.bool_
        ):
            raise ValueError(f"Invalid Schema 12 auxiliary targets for rollout {gen}, actor {actor}")
        from entity import unpack_board_blocks, unpack_states

        if SCHEMA == 13:
            from rollout_shard import document_views

            decode = decode_actions = document_views
        else:
            decode = unpack_board_blocks if SCHEMA == 9 else unpack_states if SCHEMA == 8 else unpack
            decode_actions = unpack
        x = data["compact_x"] if "compact_x" in data else decode(data["x"], data["xo"])
        a = data["documents_a"] if "documents_a" in data else decode_actions(data["a"], data["ao"])
        p = data["p"]
        if len(x) != count or off[0] != 0 or off[-1] != len(a) or len(p) != len(a):
            raise ValueError(f"Invalid shard offsets for rollout {gen}, actor {actor}")
        assert np.all(arr["next_v"][arr["done"]] == 0) and np.all(arr["cut"][arr["done"]])
        limited = arr["step_limit"]
        assert limited.shape == (count,) and limited.dtype == np.bool_
        assert np.all(arr["done"][limited]) and not arr["parts"][limited, 2:].any()
        expected_reward = np.dot(arr["parts"], REWARD_WEIGHTS)
        if act1_elite_bonus:
            elite_clear = data.get("act1_elite_clear")
            if (elite_clear is None or elite_clear.shape != (count,) or elite_clear.dtype != np.bool_
                    or "origin" not in arr or np.any(elite_clear & (arr["origin"] != "fresh"))
                    or np.any(elite_clear & arr["done"] & ~limited)):
                raise ValueError(f"Invalid Act 1 elite clear flags for rollout {gen}, actor {actor}")
            arr["act1_elite_clear"] = elite_clear
            expected_reward[elite_clear] += act1_elite_bonus
        expected_reward[limited] += STEP_LIMIT_PENALTY
        assert np.allclose(arr["reward"], expected_reward)
        for lane, seed, step in zip(arr["lane"].tolist(), arr["seed"].tolist(),
                                    arr["episode_step"].tolist(), strict=True):
            seen.record(lane, seed, step)
        assert np.all((arr["action"] >= 0) & (arr["action"] < np.diff(off)))
        linked = np.flatnonzero(~arr["cut"])
        following = linked + 1
        assert np.array_equal(arr["lane"][linked], arr["lane"][following])
        assert np.array_equal(arr["seed"][linked], arr["seed"][following])
        assert np.array_equal(arr["episode_step"][linked] + 1, arr["episode_step"][following])
        assert np.all(abs(arr["next_v"][linked] - arr["value"][following]) < 1e-6)
        if SCHEMA >= 10:
            assert np.array_equal(arr["next_combat"][linked], arr["combat"][following])
            assert np.all(abs(arr["next_macro_v"][linked] - arr["macro_v"][following]) < 1e-6)
        rows.extend((state, a[start:end], p[start:end])
                    for state, start, end in zip(x, off[:-1], off[1:], strict=True))
        if SCHEMA >= 12 and any(key in data for key in BACKFILL_FIELDS):
            bx, bxo, ba, bao, targets, masks = (data[key] for key in BACKFILL_FIELDS)
            states, actions = unpack(bx, bxo), unpack(ba, bao)
            if (not 0 < len(states) <= lanes * MAX_BACKFILL_PER_LANE or len(states) != len(actions)
                    or targets.shape != (len(states), AUX_OUTPUTS) or targets.dtype != np.float32
                    or not np.isfinite(targets).all() or masks.shape != targets.shape or masks.dtype != np.bool_
                    or masks[:, :3].any() or not masks[:, [3, 5]].all()):
                raise ValueError(f"Invalid Schema 12 episode backfill for rollout {gen}, actor {actor}")
            zero_prior = np.zeros(1, np.float32)
            episode_aux.extend(((state, (action,), zero_prior), target, mask)
                               for state, action, target, mask in zip(states, actions, targets, masks, strict=True))
        if "pf_x" in data:
            from online_prefight import unpack_labels
            fight_aux.extend(unpack_labels(data))
        for i in range(0, count, HORIZON):
            sl = slice(i, i + HORIZON)
            params = [arr[k][sl] for k in ("value", "next_v", "done", "cut")]
            if SCHEMA >= 10:
                from schema10_credit import split_advantages

                params.extend(arr[k][sl] for k in ("combat", "next_combat", "macro_v", "next_macro_v"))
                advantage, macro_target = split_advantages(arr["reward"][sl], *params, gamma=GAMMA, lam=LAMBDA)
                advs.extend(advantage)
                if diagnostics:
                    no_reward, _ = split_advantages(np.zeros(HORIZON), *params, gamma=GAMMA, lam=LAMBDA)
                    ablated.extend(no_reward)
                macro_targets.extend(macro_target)
            else:
                advs.extend(advantages(arr["reward"][sl], *params))
                if diagnostics:
                    ablated.extend(advantages(np.zeros(HORIZON), *params))
        arrays.append(arr)
    arr = {k: np.concatenate([s[k] for s in arrays]) for k in arrays[0]}
    if SCHEMA >= 10:
        arr["macro_target"] = np.asarray(macro_targets)
    if fight_aux:
        arr["fight_aux"] = fight_aux
    if episode_aux:
        arr["episode_aux"] = episode_aux
    return rows, arr, np.asarray(advs), np.asarray(ablated) if diagnostics else None


class DeviceCollator:
    def __init__(self):
        self.phase_table = None

    def __call__(self, rows):
        def tensor(x):
            return torch.as_tensor(x, device="cuda")

        if SCHEMA >= 10:
            features = import_module(f"schema{SCHEMA}_features")
            return tuple(map(tensor, features.collate(rows)))
        if SCHEMA >= 8:
            from entity import layout

            if SCHEMA == 9:
                from attention import collate

                return tuple(map(tensor, collate(rows)))
            return tuple(map(tensor, layout(rows)))
        raw, owners, sizes, indexes, prior = chunk_layout(rows)
        longest = int(sizes.max())
        if self.phase_table is None or len(self.phase_table) < longest:
            self.phase_table = tensor(positions(longest))
        starts = tensor(np.cumsum(sizes) - sizes)
        owners = tensor(owners)
        pos = torch.arange(len(owners), device=owners.device) - starts[owners]
        features = torch.cat(
            (tensor(raw.copy()).float().mul_(1 / 128), self.phase_table[pos]), dim=1
        )
        return features, owners, tensor(sizes).float(), tensor(indexes), tensor(prior)


class GenerationBatch:
    """Upload each public feature block once, then gather shuffled ragged slices."""

    def __init__(self, rows):
        from entity import layout

        if SCHEMA == 9:
            from attention import split

            boards, bindings, rows = split(rows)
            sizes = np.asarray(list(map(len, boards)))
            self.board_lengths = sizes
            self.board_offsets = torch.as_tensor(np.cumsum(sizes) - sizes, device="cuda")
            self.board_sizes = torch.as_tensor(sizes, device="cuda")
            records = np.concatenate(boards)
            self.board_ids = torch.as_tensor(records["ids"].astype(np.int64), device="cuda")
            self.board_fields = torch.as_tensor(records["features"].copy(), device="cuda")
            addresses = np.full((len(rows), max(map(len, bindings)), 2), -1, np.int64)
            for i, binding in enumerate(bindings):
                addresses[i, : len(binding)] = binding
            self.addresses = torch.as_tensor(addresses, device="cuda")
            self.positions = torch.arange(int(sizes.max()), device="cuda")
        ids, features, sizes, links, counts, indexes, prior = layout(rows)
        self.ids = torch.as_tensor(ids, device="cuda")
        self.features = torch.as_tensor(features, device="cuda")
        self.sizes, self.links, self.counts = sizes, links, counts
        self.indexes, self.prior = indexes, prior
        self.starts = np.cumsum(sizes) - sizes
        self.doc_starts = np.cumsum(counts) - counts
        if SCHEMA == 9:
            self.block_present = np.empty(len(sizes), np.bool_)
            self.local_ids = np.empty(len(sizes), np.int64)
            self.device_prior = torch.as_tensor(prior, device="cuda")

    @staticmethod
    def ranges(starts, counts):
        offsets = starts - (np.cumsum(counts) - counts)
        return np.arange(counts.sum()) + np.repeat(offsets, counts)

    @staticmethod
    def segment_offsets(sizes):
        out = np.empty(len(sizes) + 1, np.int64)
        out[0] = 0
        np.cumsum(sizes, out=out[1:])
        return out

    def _select_schema9(self, ix):
        valid = self.indexes[ix] != 0
        docs = np.concatenate((ix, ix + len(self.prior), self.indexes[ix][valid]))
        counts = self.counts[docs]
        links = self.links[self.ranges(self.doc_starts[docs], counts)]
        # Match the sorted unique blocks and inverse map without sorting duplicate links.
        self.block_present.fill(False)
        self.block_present[links] = True
        blocks = np.flatnonzero(self.block_present)
        self.local_ids[blocks] = np.arange(len(blocks))
        local = self.local_ids[links]
        sizes = self.sizes[blocks]
        records = self.ranges(self.starts[blocks], sizes)
        indexes = np.zeros_like(valid, dtype=np.int64)
        indexes[valid] = np.arange(valid.sum()) + 2 * len(ix)
        arrays = (
            records,
            self.segment_offsets(sizes),
            local,
            self.segment_offsets(counts),
            indexes.ravel(),
            ix,
        )
        device_buffer = torch.as_tensor(np.concatenate(arrays), device="cuda")
        records, sizes, local, counts, flat_indexes, selected = device_buffer.split(
            [len(a) for a in arrays]
        )
        pos = self.positions[: int(self.board_lengths[ix].max())]
        mask = pos < self.board_sizes[selected, None]
        address = self.board_offsets[selected, None] + torch.where(mask, pos, 0)
        return (
            self.ids[records], self.features[records], sizes, local, counts,
            flat_indexes.view(indexes.shape), self.device_prior[selected],
            self.board_ids[address], self.board_fields[address], mask, self.addresses[selected],
        )

    def select(self, ix):
        if SCHEMA == 9:
            return self._select_schema9(ix)
        prior = self.prior[ix]
        valid = self.indexes[ix] != 0
        docs = np.concatenate((ix, ix + len(self.prior), self.indexes[ix][valid]))
        counts = self.counts[docs]
        links = self.links[self.ranges(self.doc_starts[docs], counts)]
        blocks, local = np.unique(links, return_inverse=True)
        sizes = self.sizes[blocks]
        records = torch.as_tensor(self.ranges(self.starts[blocks], sizes), device="cuda")
        indexes = np.zeros_like(prior, dtype=np.int64)
        indexes[valid] = np.arange(valid.sum()) + 2 * len(ix)
        arrays = (sizes, local, counts, indexes, prior)
        return (
            self.ids[records],
            self.features[records],
            *(torch.as_tensor(a, device="cuda") for a in arrays),
        )


@cache
def transfer_stream(device):
    # Reuse the stream so the caching allocator can reuse its buffers across generations.
    return torch.cuda.Stream(device=device)


class BoardFields:
    """Keep row views until we know the aligned address of the transfer buffer."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.dtype = chunks[0].dtype
        self.shape = (sum(map(len, chunks)), chunks[0].shape[1])
        self.nbytes = self.shape[0] * self.shape[1] * self.dtype.itemsize


def pack_transfer(arrays, *, pin_memory=True):
    from sparse_gather import FieldPlane

    # Keep each view aligned for the GEMM and attention kernels.
    starts = [0]
    for a in arrays:
        starts.append(starts[-1] + (a.nbytes + 255) // 256 * 256)
    cpu = torch.empty(starts[-1], dtype=torch.uint8, pin_memory=pin_memory)
    packed = cpu.numpy()
    views = []
    for a, start in zip(arrays, starts):
        dest = packed[start:start + a.nbytes].view(a.dtype).reshape(a.shape)
        if isinstance(a, FieldPlane):
            a.fill(dest)
        elif isinstance(a, BoardFields):
            from sparse_wire import copy_fields

            copy_fields(a.chunks, dest)
        else:
            np.copyto(dest, a, casting="no")
        views.append((start, a.nbytes, torch.from_numpy(dest).dtype, a.shape))
    return cpu, views


class GenerationBatch10:
    """Decode once at full speed or expand just the selected rows when RAM is tight."""

    def __init__(self, rows, device="cuda", *, packed_attention=False):
        from sparse_wire import SparseBoard

        self.features = import_module(f"schema{SCHEMA}_features")
        self.compact = SCHEMA == 13 and bool(rows) and isinstance(rows[0][0], TrainingBoard)
        self.needs_expansion = self.compact or (SCHEMA == 13 and any(isinstance(r[0], SparseBoard) for r in rows))
        self.sparse = None
        if self.needs_expansion and not self.compact:
            from sparse_gather import AVAILABLE, SparseBatch

            if AVAILABLE:
                self.sparse = SparseBatch(rows)
        self.rows = rows if self.compact or self.sparse is not None else list(self.features.decoded_rows(rows))
        self.device = torch.device(device)
        self.packed_attention = packed_attention
        self.staging_seconds = self.staging_wait = 0.
        self.staging_bytes = 0
        self.gather_plans = 0

    @property
    def fast_packed(self):
        return self.packed_attention and SCHEMA == 13 and os.getenv("PUBLIC_SCHEMA13_GPU_FAST") == "1"

    def map_select_mask(self):
        map_role = self.features.ROLE_IDS["phase/map_select"]
        if self.sparse is not None:
            return self.sparse.map_select_mask(map_role)
        if self.compact:
            # Auxiliary rows are already uncompressed. Only live rows are
            # used for entropy weights, but keep the mask aligned with both.
            return np.fromiter(
                ((r[0].phase if isinstance(r[0], TrainingBoard) else self.features.decode(r[0])[3]["ids"][0, 0])
                 == map_role for r in self.rows), dtype=bool, count=len(self.rows))
        return np.fromiter((row[3]["ids"][0, 0] == map_role for row in self.rows),
                           dtype=bool, count=len(self.rows))

    def token_counts(self, live):
        if self.sparse is not None:
            return self.sparse.token_counts(live)
        if self.compact:
            return np.asarray([r[0].counts for r in self.rows[:live]])
        return np.asarray([(len(r[1]), len(r[2])) for r in self.rows[:live]])

    def collate(self, ix, *, transfer=False):
        options = {"board_fields": BoardFields} if transfer and SCHEMA == 13 else {}
        if self.sparse is not None:
            arrays = self.sparse.collate(ix, transfer)
        elif self.compact:
            arrays = self.features.collate([expand_row(self.rows[i]) for i in ix], **options)
        else:
            arrays = self.features.collate([self.rows[i] for i in ix], decoded=True, **options)
        if self.packed_attention:
            if transfer and self.fast_packed:
                from schema13_packed import pool_plan

                gather = os.getenv("PUBLIC_SCHEMA13_GATHER_GRADIENT") == "1"
                plan = pool_plan(arrays[16:23], gather_gradient=gather)
                self.gather_plans += int(gather)
                arrays = (*arrays[:16], *plan, *arrays[23:])
            board_mask = arrays[4]
            offsets = np.empty(len(board_mask) + 1, dtype=np.int32)
            offsets[0] = 0
            board_mask.sum(1).cumsum(out=offsets[1:])
            return (*arrays, offsets)
        return arrays

    def select(self, ix):
        return tuple(torch.as_tensor(a, device=self.device) for a in self.collate(ix))

    @contextmanager
    def prefetch(self, batches):
        """Collate upcoming batches and upload them on a separate CUDA stream."""
        consumer = torch.cuda.current_stream(self.device)
        transfer = transfer_stream(consumer.device)

        def stage(ix):
            started = perf_counter()
            cpu, views = pack_transfer(self.collate(ix, transfer=True))
            self.staging_seconds += perf_counter() - started
            self.staging_bytes += cpu.numel()
            with torch.cuda.stream(transfer):
                gpu = cpu.to(self.device, non_blocking=True)
                ready = transfer.record_event()
            inputs = tuple(gpu[start:start + size].view(dtype).view(shape)
                           for start, size, dtype, shape in views)
            return ready, gpu, inputs

        def consume():
            pending = deque(pool.submit(stage, ix) for ix in islice(batches, 3))
            for ixs in batches:
                pending.append(pool.submit(stage, ixs))
                yield receive(pending.popleft())
            while pending:
                yield receive(pending.popleft())

        def receive(job):
            started = perf_counter()
            ready, storage, inputs = job.result()
            self.staging_wait += perf_counter() - started
            consumer.wait_event(ready)
            storage.record_stream(consumer)
            return inputs

        batches = iter(batches)
        with ThreadPoolExecutor(max_workers=1) as pool:
            yield consume()


def inspect_partition(model, inputs, actions, *, current=None, choices=False):
    """Reuse the unshuffled diagnostic pass for parity or post-update policy statistics."""
    logits, value, macro = model(*inputs, all_values=True, bf16=False)
    logp = logits.log_softmax(-1)
    lp = logp.gather(1, actions[:, None]).squeeze(1)
    if choices:
        # Schema 13's valid mask excludes both padding and blocked menu entries.
        valid = inputs[13]
        probs = logp.exp()
        entropy = -torch.where(valid, probs * logp, 0.).sum(-1)
        stats = torch.stack((valid.sum(-1).float(), entropy, probs.amax(-1)), dim=-1)
        return lp, value, macro, stats
    if current is None:
        return lp, value, macro
    return lp, value, macro, current(*inputs, all_values=True, bf16=False)[1]


def choice_diagnostics(stats, combat):
    """Average normalized entropy per decision, never across a pooled menu."""
    counts, entropy, top = stats.T
    result = {}
    for domain, mask in (("combat", combat), ("macro", ~combat)):
        total = int(mask.sum())
        genuine = mask & (counts >= 2)
        n = int(genuine.sum())
        complete = total and n + int((mask & (counts == 1)).sum()) == total
        result[f"{domain}_forced_fraction"] = (total - n) / total if complete else None
        result[f"{domain}_choice_count"] = n
        normalized = confidence = None
        if n and complete and np.isfinite(stats[genuine]).all():
            relative = entropy[genuine] / np.log(counts[genuine])
            normalized = float(np.clip(relative.mean(dtype=np.float64), 0., 1.))
            confidence = float(top[genuine].mean(dtype=np.float64))
        result[f"{domain}_normalized_entropy"] = normalized
        result[f"{domain}_top_probability"] = confidence
    return result


def reward_diagnostics(net, probe, norm, tensor, adv, no_reward):
    # Compare policy-head gradients at fixed states, actions and old values.
    ix = np.arange(0, len(adv), 12)
    lp = probe(ix)[0]

    def gradient(ad):
        return torch.autograd.grad(
            -(lp * tensor(norm(ad)[ix])).mean(),
            net.policy_in if SCHEMA >= 10 else net.action, retain_graph=True,
        )[0]

    g = gradient(adv)
    g0 = gradient(no_reward)
    return dict(
        reward_ablation_gradient_l2=float((g - g0).norm().item()),
        reward_ablation_policy_grad_norm=float(g.norm().item()),
        advantage_return_rms_difference=float(np.mean((adv - no_reward) ** 2) ** 0.5),
    )


def loss_gradients(loss, parameters):
    return torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)


def term_grad_norms(parameters, value_gradients, continuation_gradients, *, aux_gradients=None, foreach=None):
    """Recover the policy gradient from the combined backward and other loss terms."""
    policy_gradients = []
    aux_terms = aux_gradients if aux_gradients is not None else (None,) * len(parameters)
    for parameter, value, continuation, aux in zip(
        parameters, value_gradients, continuation_gradients, aux_terms, strict=True
    ):
        policy = parameter.grad
        if policy is None:
            continue
        if value is not None:
            policy = policy - value
        if continuation is not None:
            policy = policy - continuation
        if aux is not None:
            policy = policy - aux
        policy_gradients.append(policy)
    groups = (policy_gradients, value_gradients, continuation_gradients)
    if aux_gradients is not None:
        groups += (aux_gradients,)
    return torch.stack(tuple(
        torch.nn.utils.get_total_norm([gradient for gradient in gradients if gradient is not None], foreach=foreach)
        for gradients in groups
    ))


def clip_fraction(delta):
    return float(np.mean(abs(np.expm1(delta)) > 0.2)) if len(delta) else None


def domain_diagnostics(delta, combat, multi):
    result = {}
    for name, mask in (("combat", combat), ("macro", ~combat)):
        change = delta[mask]
        result[f"{name}_approximate_kl"] = float(np.mean(np.expm1(change) - change)) if len(change) else None
        result[f"{name}_clip_fraction"] = clip_fraction(delta[mask & multi] if name == "macro" else change)
    return result


def schema12_aux_loss(prediction, target, mask, weights):
    import torch.nn.functional as F

    regression = F.smooth_l1_loss(prediction[:, :4], target[:, :4], reduction="none")
    binary = F.binary_cross_entropy_with_logits(prediction[:, 4:], target[:, 4:], reduction="none")
    losses = torch.cat((regression, binary), dim=1)
    per_output = torch.where(mask, losses, 0).sum(0) / mask.sum(0).clamp_min(1)
    return per_output @ weights


def schema12_critic_losses(distributions, combat, labels, continuation_labels):
    logits = distributions.log_softmax(dim=-1)
    domain = torch.where(combat[:, None], logits[:, 1], logits[:, 0])
    value = -(labels * domain).sum(-1).mean()
    continuation = (-(continuation_labels * logits[:, 0]).sum(-1) * combat).mean()
    return value, continuation


def epoch_indices(minibatches, extra_count, tensor):
    """Keep live rows first, and upload all live and auxiliary indices in one copy."""
    live_count = minibatches.size
    if not extra_count:
        return minibatches, tensor(minibatches)
    extra = np.arange(live_count, live_count + extra_count)
    batches = [np.concatenate((live, part)) for live, part in zip(
        minibatches, np.array_split(extra, len(minibatches)), strict=True)]
    return batches, tensor(np.concatenate(batches)).split([len(b) for b in batches])


def fight_slices(indices, live_count, fight_start):
    """Backfill rows precede the contiguous pre-fight suffix in each training batch."""
    last = int(indices[-1]) + 1
    count = min(last - fight_start, len(indices) - live_count)
    if count <= 0:
        return None
    return slice(-count, None), slice(last - fight_start - count, last - fight_start)


def update(prefetched, gen, net, opt, seen, rng, *, ema=None, diagnostics=True,
           rollout=None, behavior_net=None, bf16=False, act1_elite_bonus=0.0, expert_pairs=()):
    from copy import copy

    started = perf_counter()
    next_seen = copy(seen)
    next_seen.last = seen.last.copy()
    rows, a, adv, no_reward = prepare(prefetched, gen, next_seen, diagnostics=diagnostics, rollout=rollout,
                                      act1_elite_bonus=act1_elite_bonus)
    prepared = perf_counter()
    target = adv + a["value"].astype(np.float32, copy=False) if SCHEMA >= 10 else adv + a["value"]
    device = next(net.parameters()).device
    gpu_batch = SCHEMA >= 10 and device.type == "cuda"

    def norm(x):
        if SCHEMA >= 10:
            return standardize(x, a["combat"])
        return (x - x.mean()) / (x.std() + 1e-8)

    def tensor(x):
        return torch.as_tensor(x, device=device)

    if SCHEMA >= 10:
        from schema10_credit import entropy_weights, standardize

        combat = tensor(a["combat"])
        macro_target = tensor(a["macro_target"])
        assert ema is not None
    actions = tensor(a["action"]).long()
    old = tensor(a["logp"]).float()
    advantage = tensor(norm(adv)).float()
    returns = tensor(target).float()
    critic_weight = 0.5
    aux_rows = ()
    expert = None
    if expert_pairs:
        if SCHEMA != 13:
            raise ValueError("PIMC feedback requires Schema 13")
        from expert_learning import PairBatch
        expert = PairBatch(expert_pairs, device)
        # A separate small forward preserves the exact order, grouping and
        # tensor shapes of all PPO, episode backfill and pre-fight rows.
        expert_inputs = GenerationBatch10(expert.rows, device).select(np.arange(len(expert.rows)))
    if SCHEMA >= 12:
        from schema12_aux import AUX_WEIGHTS
        from schema12_model import VALUE_SIGMA

        # A Gaussian cross-entropy has local curvature 1/sigma^2 at
        # warm-start, but broadens over the 59 bins during training.
        # Scale 3x so live critic grad norms stay near S11's ~20-25% of policy.
        critic_weight = 3.0 * VALUE_SIGMA**2

        hp_weight, incoming_weight, floor_weight, boss_weight, win_weight = AUX_WEIGHTS.values()
        aux_weights = tensor(np.array([hp_weight, incoming_weight / 2, incoming_weight / 2, floor_weight,
                                       boss_weight, win_weight], np.float32))
        aux_target, aux_mask = tensor(a["aux_target"]), tensor(a["aux_mask"])
        if episode_aux := a.pop("episode_aux", None):
            aux_rows, targets, masks = zip(*episode_aux, strict=True)
            aux_target = torch.cat((aux_target, tensor(np.stack(targets))))
            aux_mask = torch.cat((aux_mask, tensor(np.stack(masks))))
        fight_labels = a.pop("fight_aux", [])
        fight_start = len(rows) + len(aux_rows)
        if fight_labels:
            fight_rows, ids, deaths, hp = zip(*fight_labels, strict=True)
            aux_rows = (*aux_rows, *fight_rows)
            fight_ids = tensor(np.asarray(ids, np.int64))
            fight_deaths, fight_hp = tensor(np.asarray(deaths)), tensor(np.asarray(hp))
            padding = aux_target.new_zeros((len(fight_rows), aux_target.shape[1]))
            aux_target = torch.cat((aux_target, padding))
            aux_mask = torch.cat((aux_mask, padding.bool()))

    collate = DeviceCollator()
    if SCHEMA >= 10:
        packed_attention = (
            gpu_batch and torch.version.hip is not None and torch.backends.cuda.mem_efficient_sdp_enabled()
            and not bf16 and net.width // net.heads == 32
            and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx1201"
        )
        batch = GenerationBatch10([*rows, *aux_rows], device, packed_attention=packed_attention)
        entropy_weight = tensor(entropy_weights(a["combat"], batch.map_select_mask()[:len(rows)]))
    else:
        batch = GenerationBatch(rows) if SCHEMA >= 8 else None

    refresh_stats = None
    if os.getenv("PUBLIC_CRITIC_REFRESH", "behavior") != "behavior":
        from critic_local import refresh, training_mode

        if SCHEMA != 13 or bf16 or expert_pairs or rollout is None or rollout.behavior_version != gen - 1:
            raise ValueError("Local critic refresh requires Schema 13 FP32 overlap without expert feedback")
        target, continuation, refresh_stats = refresh(
            training_mode(), a, target, net, batch, MINIBATCH, GAMMA, LAMBDA)
        returns = tensor(target)
        macro_target = tensor(continuation)

    if SCHEMA >= 12:
        return_labels = net.gauss_labels(returns)
        continuation_labels = net.gauss_labels(macro_target)
        schema12_metrics = []

    decoded = perf_counter()

    def probe(ix, ix_gpu=None, *, model=net, mixed=False, inputs=None, training_heads=False, context_stats=None):
        if ix_gpu is None:
            ix_gpu = tensor(ix) if SCHEMA >= 9 else ix
        if inputs is None:
            inputs = batch.select(ix) if batch else collate([rows[i] for i in ix])
        if training_heads:
            logits, value, macro_value, distributions, aux_prediction, *state_context = model(
                *inputs, all_values=True, bf16=mixed, training_heads="prefight" if fight_labels else True,
                **({"context_stats": context_stats} if context_stats is not None else {}),
            )
            # Auxiliary observations share the forward pass. Only live rows enter PPO.
            n = len(ix)
            logits, value, macro_value, distributions = logits[:n], value[:n], macro_value[:n], distributions[:n]
        elif SCHEMA >= 10:
            logits, value, macro_value = model(*inputs, all_values=True, bf16=mixed)
        else:
            logits, value = net(*inputs, segment_offsets=True) if SCHEMA == 9 else net(*inputs)
        lp = logits.log_softmax(-1)
        result = lp.gather(1, actions[ix_gpu, None]).squeeze(1), value, -(lp.exp() * lp).sum(-1)
        if training_heads:
            return *result, macro_value, distributions, aux_prediction, *state_context
        return (*result, macro_value) if SCHEMA >= 10 else result

    def inspect(model=net, *, paired=False, choices=False):
        outputs = (0, 1, 3) if SCHEMA >= 10 else (0, 1)
        with torch.no_grad():
            partitions = np.array_split(np.arange(len(rows)), max(1, len(rows) // DEFAULT_MINIBATCH) if gpu_batch else 24)
            if gpu_batch:
                out = []
                with batch.prefetch(partitions) as staged:
                    for ix, inputs in zip(partitions, staged, strict=True):
                        selected = actions[int(ix[0]):int(ix[-1]) + 1]
                        out.append(inspect_partition(model, inputs, selected, current=net if paired else None,
                                                     choices=choices))
            elif choices:
                out = [inspect_partition(model, batch.select(ix), actions[tensor(ix)], choices=True)
                       for ix in partitions if len(ix)]
            else:
                probes = [probe(ix, model=model) for ix in partitions]
                out = [tuple(probe_result[k] for k in outputs) for probe_result in probes]
            return [torch.cat(seq).cpu().numpy() for seq in zip(*out)]

    lagged = rollout is not None and rollout.behavior_version != gen
    before_v = None
    if not lagged or diagnostics:
        if lagged and behavior_net is None:
            raise ValueError("Lagged behavior parity requires frozen weights")
        behavior = behavior_net if lagged else net
        paired = lagged and gpu_batch
        behavior_lp, behavior_v, *behavior_macro = inspect(behavior, paired=paired)
        if paired:
            before_v = behavior_macro.pop()
        parity = behavior_parity(
            behavior, a, rows, actions, behavior_lp, behavior_v, behavior_macro,
            behavior_sha=rollout.behavior_sha if rollout else None, compact=SCHEMA == 13 and batch.needs_expansion,
        )
        if not paired:
            before_v = inspect()[1] if lagged else behavior_v
    else:
        parity = {}
    extra = reward_diagnostics(net, probe, norm, tensor, adv, no_reward) if diagnostics else {}
    if diagnostics and SCHEMA < 10:
        extra["policy_grad_norm"] = extra.pop("reward_ablation_policy_grad_norm")
    entropy = []
    minibatch_metrics = []
    order_hash = hashlib.sha256()
    updates = 0
    parameters = tuple(net.parameters())
    term_norms = None
    final_update = 2 * (len(rows) // MINIBATCH) - 1
    # On Windows HIP, device timestamp subtraction across an idle stream
    # can be negative. Measure host submission and the existing scalar wait
    # separately without inserting any new device synchronizations.
    timings = np.zeros(5, np.float64) if gpu_batch and SCHEMA == 13 else None
    training = perf_counter()
    for epoch in range(2):
        order = rng.permutation(len(rows))
        assert np.array_equal(np.sort(order), np.arange(len(rows)))
        order_hash.update(order.astype("<i4", copy=False).tobytes())
        minibatches = order.reshape(-1, MINIBATCH)
        if SCHEMA >= 9:
            training_batches, device_batches = epoch_indices(minibatches, len(aux_rows), tensor)
        else:
            training_batches = device_batches = minibatches
        context = batch.prefetch(training_batches) if gpu_batch else nullcontext([None] * len(minibatches))
        with context as staged:
            for ix, aux_ix, training_ix, inputs in zip(minibatches, device_batches, training_batches, staged, strict=True):
                ix_gpu = aux_ix[:len(ix)] if len(aux_ix) != len(ix) else aux_ix
                if aux_rows and inputs is None:
                    inputs = batch.select(training_ix)
                sample_terms = SCHEMA >= 10 and updates == final_update
                timing = timings is not None and not sample_terms
                if timing:
                    t0 = perf_counter()
                context_stats = {} if SCHEMA == 13 and diagnostics and sample_terms else None
                result = probe(ix, ix_gpu, mixed=bf16, inputs=inputs, training_heads=SCHEMA >= 12,
                               context_stats=context_stats)
                if timing:
                    t1 = perf_counter()
                logp, value, ent = result[:3]
                ratio = (logp - old[ix_gpu]).exp()
                ad = advantage[ix_gpu]
                obj = torch.minimum(ratio * ad, ratio.clamp(0.8, 1.2) * ad)
                if SCHEMA >= 10:
                    is_combat = combat[ix_gpu]
                    auxiliary = ((result[3] - macro_target[ix_gpu]).square() * is_combat).mean()
                    surrogate = -obj.mean()
                    value_mse = (value - returns[ix_gpu]).square().mean()
                    entropy_bonus = (entropy_weight[ix_gpu] * ent).mean()
                    if SCHEMA >= 12:
                        value_term, continuation_term = schema12_critic_losses(
                            result[4], is_combat, return_labels[ix_gpu], continuation_labels[ix_gpu]
                        )
                        aux_loss = schema12_aux_loss(result[5], aux_target[aux_ix], aux_mask[aux_ix], aux_weights)
                        if fight_labels:
                            from online_prefight import head_loss
                            if spans := fight_slices(training_ix, len(ix), fight_start):
                                positions, fi = spans
                                aux_loss = aux_loss + head_loss(opt.prefight, result[6][positions],
                                    net.identity[fight_ids[fi]], fight_deaths[fi], fight_hp[fi])
                        schema12_metrics.append(torch.stack((value_term.detach(), continuation_term.detach(),
                                                             aux_loss.detach())))
                        loss = surrogate + critic_weight * (value_term + continuation_term) - entropy_bonus + aux_loss
                        if expert is not None and updates == epoch * len(minibatches):
                            scores = net(*expert_inputs, all_values=True, bf16=bf16)[0]
                            penalty = expert.loss(scores, len(ix))
                            if penalty.detach().item() != 0:
                                loss = loss + penalty
                            del scores, penalty
                    else:
                        value_term, continuation_term = value_mse, auxiliary
                        loss = surrogate + 0.5 * (value_term + continuation_term) - entropy_bonus
                else:
                    loss = -obj.mean() + 0.5 * (value - returns[ix_gpu]).square().mean() - 0.01 * ent.mean()
                if not gpu_batch and not torch.isfinite(loss):
                    raise ValueError("nonfinite loss")
                opt.zero_grad(set_to_none=True)
                if hasattr(opt, "prefight"):
                    opt.prefight_adam.zero_grad(set_to_none=True)
                if sample_terms:
                    value_gradients = loss_gradients(critic_weight * value_term, parameters)
                    continuation_gradients = loss_gradients(critic_weight * continuation_term, parameters)
                    aux_gradients = loss_gradients(aux_loss, parameters) if SCHEMA >= 12 else None
                if timing:
                    t2 = perf_counter()
                loss.backward()
                if timing:
                    t3 = perf_counter()
                if context_stats is not None:
                    context_stats["ctx_skip_grad_norm_by_channel"] = net.ctx_skip.grad.detach().norm(dim=0)
                    extra.update(zip(context_stats, torch.stack(tuple(context_stats.values())).tolist(), strict=True))
                if sample_terms:
                    term_norms = term_grad_norms(parameters, value_gradients, continuation_gradients,
                                                 aux_gradients=aux_gradients,
                                                 foreach=True if gpu_batch else None)
                grad = torch.nn.utils.clip_grad_norm_(parameters, 0.5, error_if_nonfinite=not gpu_batch,
                                                      foreach=True if gpu_batch else None)
                if gpu_batch:
                    # Check both scalars at once before mutating optimizer or EMA state.
                    loss_value, grad_value = torch.stack((loss.detach(), grad)).cpu().numpy()
                    if not np.isfinite(loss_value):
                        raise ValueError("nonfinite loss")
                    if not np.isfinite(grad_value):
                        raise RuntimeError("nonfinite gradient norm")
                if timing:
                    t4 = perf_counter()
                opt.step()
                if hasattr(opt, "prefight"):
                    opt.prefight_adam.step()
                if SCHEMA >= 10:
                    ema.update()
                    minibatch_metrics.append(torch.stack((
                        loss.detach(), grad.detach(), auxiliary.detach(), (ent.detach() * is_combat).sum(),
                        (ent.detach() * ~is_combat).sum(),
                    )))
                mean_entropy = ent.detach().mean()
                if timing:
                    timings += (t1 - t0, t2 - t1, t3 - t2, t4 - t3, perf_counter() - t4)
                entropy.append(mean_entropy if SCHEMA >= 9 else mean_entropy.item())
                updates += 1
    if SCHEMA >= 9:
        entropy = torch.stack(entropy).cpu().numpy().astype(np.float64)
    trained = perf_counter()
    if diagnostics:
        report_choices = SCHEMA == 13 and rollout is not None
        after_lp, after_v, *details = inspect(choices=report_choices)
        if report_choices:
            extra.update(choice_diagnostics(details[-1], a["combat"]))
        delta = (after_lp - a["logp"]).astype(np.float32)
        multi = np.asarray([len(r[1]) > 1 for r in rows])
        extra.update(
            value_mse_after=float(np.mean((after_v - target) ** 2)),
            clip_fraction=float(np.mean(abs(np.exp(delta) - 1) > 0.2)),
            approximate_kl=float(np.mean(np.expm1(delta) - delta)),
            policy_logp_change_rms=float(np.mean(delta**2) ** 0.5),
            advantage_logp_covariance=float(np.mean((adv[multi] - adv[multi].mean()) * delta[multi])),
        )
        if SCHEMA >= 10 and rollout:
            extra.update(domain_diagnostics(delta, a["combat"], multi))
    result = dict(
        version=gen,
        unique=len(rows),
        optimizer_steps=updates,
        gamma=GAMMA,
        gae_lambda=LAMBDA,
        epochs=2,
        reward=float(a["reward"].sum()),
        components=a["parts"].sum(0).tolist(),
        **({"act1_elite_bonus_triggers": int(a["act1_elite_clear"].sum())} if act1_elite_bonus else {}),
        terminal=int((a["done"] & ~a["step_limit"]).sum()),
        step_limits=int(a["step_limit"].sum()),
        nonterminal_cuts=int((a["cut"] & ~a["done"]).sum()),
        bootstrap_nonzero=int((a["cut"] & ~a["done"] & (a["next_v"] != 0)).sum()),
        minibatch_order_sha256=order_hash.hexdigest(),
        entropy=float(np.mean(entropy)),
        **parity,
        **extra,
    )
    if refresh_stats is not None:
        result["critic_refresh"] = refresh_stats
    if before_v is not None:
        result["value_mse_before"] = float(np.mean((before_v - target) ** 2))
    if rollout:
        result.update(rollout_id=gen, behavior_version=rollout.behavior_version, behavior_sha=rollout.behavior_sha)
    if SCHEMA >= 10:
        combat_count = int(a["combat"].sum())
        macro_count = len(rows) - combat_count
        measured = torch.stack(minibatch_metrics).cpu().numpy()
        summary = batch.token_counts(len(rows))
        policy_grad, value_grad, continuation_grad, *aux_norm = term_norms.tolist()
        if SCHEMA >= 12:
            if hasattr(opt, "prefight"):
                result.update(prefight_rows=len(fight_labels), prefight_deaths=sum(int(row[2]) for row in fight_labels))
            distribution_loss, continuation_loss, auxiliary_loss = torch.stack(schema12_metrics).mean(0).tolist()
            result.update(hl_gauss_loss=distribution_loss + continuation_loss,
                          aux_loss=auxiliary_loss, aux_grad_norm=aux_norm[0], aux_backfill_rows=fight_start - len(rows))
            if expert is not None:
                result.update(expert.metrics())
        result.update(
            combat_decisions=combat_count, macro_decisions=macro_count,
            combat_entropy=float(measured[:, 3].sum() / (2 * combat_count)) if combat_count else None,
            macro_entropy=float(measured[:, 4].sum() / (2 * macro_count)) if macro_count else None,
            loss_mean=float(measured[:, 0].mean()), gradient_norm_max=float(measured[:, 1].max()),
            policy_grad_norm=policy_grad, value_grad_norm=value_grad,
            macro_continuation_grad_norm=continuation_grad,
            macro_continuation_mse=float(measured[:, 2].mean()),
            mean_board_tokens=float(summary[:, 0].mean()), mean_history_tokens=float(summary[:, 1].mean()),
            max_history_tokens=int(summary[:, 1].max()),
            ema_steps=ema.steps, ema_raw_l2=ema.distance(),
        )
        if "origin" in a:
            macro = ~a["combat"]
            fresh_macro = macro & (a["origin"] == "fresh")
            result["fresh_macro_value_minus_return"] = (
                float((a["macro_v"][fresh_macro] - target[fresh_macro]).mean()) if fresh_macro.any() else None
            )
            for origin in ("fresh", "encounter", "seed", "practice"):
                take = a["origin"] == origin
                result[f"{origin}_decision_fraction"] = float(take.mean())
                result[f"{origin}_macro_decision_fraction"] = float(take[macro].mean()) if macro_count else None
        if SCHEMA == 13:
            result["learner_fast_packed"] = batch.fast_packed
            result["learner_gather_plans"] = batch.gather_plans
        if os.getenv("PUBLIC_PPO_BENCHMARK") == "1":
            result.update(
                board_token_histogram=np.bincount(summary[:, 0]).tolist(),
                attention_backend=("aten::_efficient_attention_forward (packed ROCm FP32)"
                                   if packed_attention else "scaled_dot_product_attention"),
            )
    if timings is not None:
        names = ("forward", "loss", "backward", "clip_and_wait", "adam_ema")
        result.update(
            learner_timing_seconds=dict(prepare=prepared - started, decode=decoded - prepared,
                                        before=training - decoded, epochs=trained - training,
                                        after=perf_counter() - trained, stage=batch.staging_seconds,
                                        stage_wait=batch.staging_wait),
            staged_bytes=batch.staging_bytes, timed_minibatches=final_update,
            learner_submission_seconds=dict(zip(names, timings.tolist(), strict=True)),
        )
    seen.last = next_seen.last
    return result


def behavior_parity(net, a, rows, actions, before_lp, before_v, before_macro, *, behavior_sha=None, compact=False):
    logp_delta = before_lp - a["logp"]
    logp_errors = np.abs(logp_delta)
    value_errors = np.abs(before_v - a["value"])
    logp_error = float(np.max(logp_errors))
    value_error = float(np.max(value_errors))
    max_errors = (logp_error, value_error)
    if SCHEMA >= 10:
        macro_errors = np.abs(before_macro[0] - a["macro_v"])
        macro_error = float(np.max(macro_errors))
        max_errors += (macro_error,)
    if not np.isfinite(max_errors).all():
        raise ValueError(("Non-finite behavior parity max errors", max_errors))

    verified_cpu = 0
    overnight = bool(os.getenv("SILENT_NIGHT_TARGET"))
    limit = 1e-3 if overnight else 2e-4
    off_policy = logp_errors > 1e-4
    off_value = value_errors > 1e-4
    flagged = off_policy | (off_value if overnight else False)
    if (
        SCHEMA < 10
        and flagged.any()
        and logp_error <= limit
        and value_error <= (limit if overnight else 1e-4)
        and os.getenv("SILENT_MATCH_C")
    ):
        from numeric import infer_np

        frozen = weights(net)
        for i in np.flatnonzero(flagged):
            row = rows[i]
            if SCHEMA == 9:
                row = (row[0].raw(), *row[1:])
            logits, value = infer_np(frozen, [row], with_value=True)
            logits = logits[0].astype(np.float64)
            logits -= logits.max()
            logp = logits[actions[i].item()] - np.log(np.exp(logits).sum())
            errors = np.abs((logp - a["logp"][i], float(value[0]) - a["value"][i]))
            if not np.isfinite(errors).all() or (errors > 1e-5).any():
                raise ValueError(("CPU behavior mismatch", i, logp, value[0]))
        verified_cpu = int(flagged.sum())
    if SCHEMA >= 10:
        if max(max_errors) >= 1e-4:
            if SCHEMA < 11:
                raise ValueError(max_errors)

            recorded = np.column_stack((a["logp"], a["value"], a["macro_v"]))
            tolerances = (5e-3, 5e-4, 5e-4) + np.abs(recorded) * (1e-3, 1e-4, 1e-4)
            gpu_errors = np.column_stack((logp_errors, value_errors, macro_errors))
            if (gpu_errors > tolerances).any():
                raise ValueError(max_errors)

            infer_numpy = import_module(f"schema{SCHEMA}_model").infer_numpy

            # Recheck flagged rows against the independent FP32 reference.
            frozen = weights(net)
            for i in np.flatnonzero((gpu_errors >= 1e-4).any(axis=1)):
                row = expand_row(rows[i]) if compact else rows[i]
                logits, value, macro = infer_numpy(frozen, [row], with_value=True, all_values=True)
                scores = logits[0].astype(np.float64)
                with np.errstate(invalid="ignore"):
                    logp = scores[a["action"][i]] - np.logaddexp.reduce(scores)
                delta = np.array([logp, value[0], macro[0]]) - recorded[i]
                errors = np.abs(delta)
                LOGGER.warning(
                    "Schema %d borderline behavior row=%d behavior_sha=%s valid_choices=%d "
                    "logp gpu_delta=%+.8g numpy_delta=%+.8g gpu_critic_errors=%s numpy_critic_errors=%s",
                    SCHEMA, i, behavior_sha, len(scores), logp_delta[i], delta[0],
                    gpu_errors[i, 1:].tolist(), errors[1:].tolist(),
                )
                if not np.isfinite(errors).all() or (errors > tolerances[i]).any():
                    raise ValueError((f"Schema {SCHEMA} CPU behavior mismatch", int(i), errors.tolist()))
                verified_cpu += 1
    elif (logp_error > 1e-4 or value_error > 1e-4) and not verified_cpu:
        raise ValueError((logp_error, value_error))
    result = dict(
        behavior_logp_max_error=logp_error,
        behavior_cpu_rechecked=verified_cpu,
        behavior_value_max_error=value_error,
    )
    if SCHEMA >= 10:
        result["behavior_macro_value_max_error"] = macro_error
    return result


def checkpoint_weights(net, ema):
    if ema is None:
        return weights(net), {}
    if SCHEMA >= 10 and next(net.parameters()).is_cuda:
        model = import_module(f"schema{SCHEMA}_model")
        raw, shadow = ema.export_pair(net)
        return dict(schema=np.array(SCHEMA), **raw, **model.metadata(net.width, net.heads, net.layers)), shadow
    return weights(net), ema.export()


def save_behavior(net, folder, gen, *, ema, prior_scales=None):
    from behavior_weights import publish

    raw, shadow = checkpoint_weights(net, ema)
    if prior_scales is not None:
        from prior_withdrawal import KEY
        raw[KEY] = np.asarray(prior_scales, dtype=np.float32)
    return publish(folder / f"v{gen:03d}.npz", raw, shadow)


def save(net, folder, gen, *, ema=None):
    path = folder / f"v{gen:03d}.npz"
    if ema is None:
        np.savez(path, **weights(net))
    else:
        temp = path.with_suffix(".tmp.npz")
        raw, shadow = checkpoint_weights(net, ema)
        np.savez(temp, **raw, **shadow)
        temp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()

