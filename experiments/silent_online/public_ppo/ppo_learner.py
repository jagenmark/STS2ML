"""One PPO update per rollout, with optional one-generation behavior lag."""

import hashlib
import os
import numpy as np
import torch
from service import weights
from numeric import chunk_layout, positions, unpack, SCHEMA
from pipeline_state import ACTORS, HORIZON

GAMMA = 0.995
LAMBDA = 0.95


def advantages(rewards, values, next_values, terminal, cuts):
    gae = 0.0
    result = np.zeros(len(rewards), np.float32)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + GAMMA * (1 - int(terminal[t])) * next_values[t] - values[t]
        gae = delta + (0.0 if cuts[t] else GAMMA * LAMBDA * gae)
        result[t] = gae
    return result


def prepare(prefetched, gen, seen, *, diagnostics=True, rollout=None):
    rows = []
    arrays = []
    advs = []
    ablated = []
    macro_targets = []
    if set(prefetched) != set(range(ACTORS)):
        raise ValueError(f"Incomplete or unexpected actor set for rollout {gen}")
    for actor in range(ACTORS):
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
        if SCHEMA == 10:
            keys += ("combat", "macro_v", "next_combat", "next_macro_v")
        arr = {k: data[k] for k in keys}
        off = data["offsets"]
        count = 2 * HORIZON
        if rollout:
            rollout.validate(data, actor)
        if (int(data["schema"]) != SCHEMA or data["version"] != gen
                or any(len(values) != count for values in arr.values())
                or len(off) != count + 1
                or not np.array_equal(arr["lane"], np.repeat([2 * actor, 2 * actor + 1], HORIZON))
                or not arr["cut"][HORIZON - 1] or not arr["cut"][-1]):
            raise ValueError(f"Invalid shard schema, lane or horizon for rollout {gen}, actor {actor}")
        from entity import unpack_board_blocks, unpack_states

        decode = unpack_board_blocks if SCHEMA == 9 else unpack_states if SCHEMA == 8 else unpack
        x = decode(data["x"], data["xo"])
        a = unpack(data["a"], data["ao"])
        p = data["p"]
        if len(x) != count or off[0] != 0 or off[-1] != len(a) or len(p) != len(a):
            raise ValueError(f"Invalid shard offsets for rollout {gen}, actor {actor}")
        assert np.all(arr["next_v"][arr["done"]] == 0) and np.all(arr["cut"][arr["done"]])
        assert np.allclose(arr["reward"], arr["parts"] @ np.array([0.1, 1.0, 5.0, -1.0]))
        for j in range(count):
            seen.record(int(arr["lane"][j]), str(arr["seed"][j]), int(arr["episode_step"][j]))
            assert 0 <= arr["action"][j] < off[j + 1] - off[j]
            rows.append((x[j], a[off[j] : off[j + 1]], p[off[j] : off[j + 1]]))
            if not arr["cut"][j]:
                assert arr["lane"][j] == arr["lane"][j + 1] and arr["seed"][j] == arr["seed"][j + 1]
                assert arr["episode_step"][j + 1] == arr["episode_step"][j] + 1
                assert abs(arr["next_v"][j] - arr["value"][j + 1]) < 1e-6
                if SCHEMA == 10:
                    assert arr["next_combat"][j] == arr["combat"][j + 1]
                    assert abs(arr["next_macro_v"][j] - arr["macro_v"][j + 1]) < 1e-6
        for i in range(0, count, HORIZON):
            sl = slice(i, i + HORIZON)
            params = [arr[k][sl] for k in ("value", "next_v", "done", "cut")]
            if SCHEMA == 10:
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
    if SCHEMA == 10:
        arr["macro_target"] = np.asarray(macro_targets)
    return rows, arr, np.asarray(advs), np.asarray(ablated) if diagnostics else None


class DeviceCollator:
    def __init__(self):
        self.phase_table = None

    def __call__(self, rows):
        def tensor(x):
            return torch.as_tensor(x, device="cuda")

        if SCHEMA == 10:
            from schema10_features import collate

            return tuple(map(tensor, collate(rows)))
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


class GenerationBatch10:
    """Decode each shard once and collate only the records selected for a minibatch."""

    def __init__(self, rows, device="cuda"):
        from schema10_features import decoded_rows

        self.rows = list(decoded_rows(rows))
        self.device = device

    def select(self, ix):
        from schema10_features import collate

        return tuple(torch.as_tensor(a, device=self.device)
                     for a in collate([self.rows[i] for i in ix], decoded=True))


def reward_diagnostics(net, probe, norm, tensor, adv, no_reward):
    # Compare policy-head gradients at fixed states, actions and old values.
    ix = np.arange(0, len(adv), 12)
    lp = probe(ix)[0]

    def gradient(ad):
        return torch.autograd.grad(
            -(lp * tensor(norm(ad)[ix])).mean(),
            net.policy_in if SCHEMA == 10 else net.action, retain_graph=True,
        )[0]

    g = gradient(adv)
    g0 = gradient(no_reward)
    return dict(
        reward_ablation_gradient_l2=float((g - g0).norm().item()),
        policy_grad_norm=float(g.norm().item()),
        advantage_return_rms_difference=float(np.mean((adv - no_reward) ** 2) ** 0.5),
    )


def update(prefetched, gen, net, opt, seen, rng, *, ema=None, diagnostics=True,
           rollout=None, behavior_net=None, bf16=False):
    from copy import copy

    next_seen = copy(seen)
    next_seen.last = seen.last.copy()
    rows, a, adv, no_reward = prepare(prefetched, gen, next_seen, diagnostics=diagnostics, rollout=rollout)
    target = adv + a["value"].astype(np.float32, copy=False) if SCHEMA == 10 else adv + a["value"]
    device = next(net.parameters()).device

    def norm(x):
        if SCHEMA == 10:
            return standardize(x, a["combat"])
        return (x - x.mean()) / (x.std() + 1e-8)

    def tensor(x):
        return torch.as_tensor(x, device=device)

    if SCHEMA == 10:
        from schema10_credit import entropy_weights, standardize

        combat = tensor(a["combat"])
        entropy_weight = tensor(entropy_weights(a["combat"]))
        macro_target = tensor(a["macro_target"])
        assert ema is not None
    actions = tensor(a["action"]).long()
    old = tensor(a["logp"]).float()
    advantage = tensor(norm(adv)).float()
    returns = tensor(target).float()

    collate = DeviceCollator()
    batch = GenerationBatch10(rows, device) if SCHEMA == 10 else GenerationBatch(rows) if SCHEMA >= 8 else None

    def probe(ix, ix_gpu=None, *, model=net, mixed=False):
        if ix_gpu is None:
            ix_gpu = tensor(ix) if SCHEMA >= 9 else ix
        inputs = batch.select(ix) if batch else collate([rows[i] for i in ix])
        if SCHEMA == 10:
            logits, value, macro_value = model(*inputs, all_values=True, bf16=mixed)
        else:
            logits, value = net(*inputs, segment_offsets=True) if SCHEMA == 9 else net(*inputs)
        lp = logits.log_softmax(-1)
        result = lp.gather(1, actions[ix_gpu, None]).squeeze(1), value, -(lp.exp() * lp).sum(-1)
        return (*result, macro_value) if SCHEMA == 10 else result

    def inspect(model=net):
        outputs = (0, 1, 3) if SCHEMA == 10 else (0, 1)
        with torch.no_grad():
            probes = [probe(ix, model=model) for ix in np.array_split(np.arange(len(rows)), 24)]
            out = [tuple(probe_result[k] for k in outputs) for probe_result in probes]
            return [torch.cat(seq).cpu().numpy() for seq in zip(*out)]

    lagged = rollout is not None and rollout.behavior_version != gen
    before_v = None
    if not lagged or diagnostics:
        if lagged and behavior_net is None:
            raise ValueError("Lagged behavior parity requires frozen weights")
        behavior_lp, behavior_v, *behavior_macro = inspect(behavior_net if lagged else net)
        before_v = inspect()[1] if lagged else behavior_v
        parity = behavior_parity(net, a, rows, actions, behavior_lp, behavior_v, behavior_macro)
    else:
        parity = {}
    extra = reward_diagnostics(net, probe, norm, tensor, adv, no_reward) if diagnostics else {}
    entropy = []
    minibatch_metrics = []
    order_hash = hashlib.sha256()
    updates = 0
    for epoch in range(2):
        order = rng.permutation(len(rows))
        assert np.array_equal(np.sort(order), np.arange(len(rows)))
        order_hash.update(order.astype("<i4", copy=False).tobytes())
        minibatches = order.reshape(-1, 256)
        device_batches = tensor(order).view(-1, 256) if SCHEMA >= 9 else minibatches
        for ix, ix_gpu in zip(minibatches, device_batches):
            result = probe(ix, ix_gpu, mixed=bf16)
            logp, value, ent = result[:3]
            ratio = (logp - old[ix_gpu]).exp()
            ad = advantage[ix_gpu]
            obj = torch.minimum(ratio * ad, ratio.clamp(0.8, 1.2) * ad)
            if SCHEMA == 10:
                is_combat = combat[ix_gpu]
                auxiliary = ((result[3] - macro_target[ix_gpu]).square() * is_combat).mean()
                loss = (
                    -obj.mean() + 0.5 * ((value - returns[ix_gpu]).square().mean() + auxiliary)
                    - (entropy_weight[ix_gpu] * ent).mean()
                )
            else:
                loss = -obj.mean() + 0.5 * (value - returns[ix_gpu]).square().mean() - 0.01 * ent.mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            if SCHEMA == 10:
                ema.update()
                minibatch_metrics.append(torch.stack((
                    loss.detach(), grad.detach(), auxiliary.detach(), (ent.detach() * is_combat).sum(),
                    (ent.detach() * ~is_combat).sum(),
                )))
            mean_entropy = ent.detach().mean()
            entropy.append(mean_entropy if SCHEMA >= 9 else mean_entropy.item())
            updates += 1
    if SCHEMA >= 9:
        entropy = torch.stack(entropy).cpu().numpy().astype(np.float64)
    if diagnostics:
        after_lp, after_v, *_ = inspect()
        delta = (after_lp - a["logp"]).astype(np.float32)
        multi = np.asarray([len(r[1]) > 1 for r in rows])
        extra.update(
            value_mse_after=float(np.mean((after_v - target) ** 2)),
            clip_fraction=float(np.mean(abs(np.exp(delta) - 1) > 0.2)),
            approximate_kl=float(np.mean(np.expm1(delta) - delta)),
            policy_logp_change_rms=float(np.mean(delta**2) ** 0.5),
            advantage_logp_covariance=float(np.mean((adv[multi] - adv[multi].mean()) * delta[multi])),
        )
        if SCHEMA == 10 and rollout:
            for name, mask in (("combat", a["combat"]), ("macro", ~a["combat"])):
                change = delta[mask]
                extra[f"{name}_approximate_kl"] = float(np.mean(np.expm1(change) - change)) if len(change) else None
                extra[f"{name}_clip_fraction"] = float(np.mean(abs(np.expm1(change)) > 0.2)) if len(change) else None
    result = dict(
        version=gen,
        unique=len(rows),
        optimizer_steps=updates,
        epochs=2,
        reward=float(a["reward"].sum()),
        components=a["parts"].sum(0).tolist(),
        terminal=int(a["done"].sum()),
        nonterminal_cuts=int((a["cut"] & ~a["done"]).sum()),
        bootstrap_nonzero=int((a["cut"] & ~a["done"] & (a["next_v"] != 0)).sum()),
        minibatch_order_sha256=order_hash.hexdigest(),
        entropy=float(np.mean(entropy)),
        **parity,
        **extra,
    )
    if before_v is not None:
        result["value_mse_before"] = float(np.mean((before_v - target) ** 2))
    if rollout:
        result.update(rollout_id=gen, behavior_version=rollout.behavior_version, behavior_sha=rollout.behavior_sha)
    if SCHEMA == 10:
        combat_count = int(a["combat"].sum())
        macro_count = len(rows) - combat_count
        measured = torch.stack(minibatch_metrics).cpu().numpy()
        summary = np.asarray([(len(r[1]), len(r[2])) for r in batch.rows])
        result.update(
            combat_decisions=combat_count, macro_decisions=macro_count,
            combat_entropy=float(measured[:, 3].sum() / (2 * combat_count)) if combat_count else None,
            macro_entropy=float(measured[:, 4].sum() / (2 * macro_count)) if macro_count else None,
            loss_mean=float(measured[:, 0].mean()), gradient_norm_max=float(measured[:, 1].max()),
            macro_continuation_mse=float(measured[:, 2].mean()),
            mean_board_tokens=float(summary[:, 0].mean()), mean_history_tokens=float(summary[:, 1].mean()),
            max_history_tokens=int(summary[:, 1].max()),
            ema_steps=ema.steps, ema_raw_l2=ema.distance(),
        )
    seen.last = next_seen.last
    return result


def behavior_parity(net, a, rows, actions, before_lp, before_v, before_macro):
    logp_error = float(np.max(np.abs(before_lp - a["logp"])))
    value_error = float(np.max(np.abs(before_v - a["value"])))
    verified_cpu = 0
    overnight = bool(os.getenv("SILENT_NIGHT_TARGET"))
    limit = 1e-3 if overnight else 2e-4
    off_policy = np.abs(before_lp - a["logp"]) > 1e-4
    off_value = np.abs(before_v - a["value"]) > 1e-4
    flagged = off_policy | (off_value if overnight else False)
    if (
        SCHEMA != 10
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
            if abs(logp - a["logp"][i]) > 1e-5 or abs(float(value[0]) - a["value"][i]) > 1e-5:
                raise ValueError(("CPU behavior mismatch", i, logp, value[0]))
        verified_cpu = int(flagged.sum())
    if SCHEMA == 10:
        macro_error = float(np.max(np.abs(before_macro[0] - a["macro_v"])))
        if max(logp_error, value_error, macro_error) >= 1e-4:
            raise ValueError((logp_error, value_error, macro_error))
    if (logp_error > 1e-4 or value_error > 1e-4) and not verified_cpu:
        raise ValueError((logp_error, value_error))
    result = dict(
        behavior_logp_max_error=logp_error,
        behavior_cpu_rechecked=verified_cpu,
        behavior_value_max_error=value_error,
    )
    if SCHEMA == 10:
        result["behavior_macro_value_max_error"] = macro_error
    return result


def save(net, folder, gen, *, ema=None):
    path = folder / f"v{gen:03d}.npz"
    if ema is None:
        np.savez(path, **weights(net))
    else:
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp, **weights(net), **ema.export())
        temp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()

