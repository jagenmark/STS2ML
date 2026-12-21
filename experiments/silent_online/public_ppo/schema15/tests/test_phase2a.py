"""Phase 2a CPU gates. The frozen replay is read only, no game host is started."""

import hashlib
import json
import os
import shutil
import random
import subprocess
import sys
import weakref
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ..coverage_gate import panel
from ..export import export_actor, load_actor
from ..gpu_benchmark import boundary
from ..manifest import LAYOUTS
from ..model import SHAPES, Model, OperandLinear
from ..packed_batch import Spans, SparseSlice, collate
from ..packed_forest import PublicForest
from ..packed_learner import FixedPanel, Learner, Reservoir, aux_scale, ppo_loss, targets
from ..packed_model import PackedSchema15Model, packed_attention
from ..projection import project
from ..staging import Sparse, flags, scatter, stage
from .fixtures import event, fight, macro_states, selector, view


@pytest.fixture(scope="module", autouse=True)
def cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def mixed():
    rows = [
        project(r["state"], r["actions"], selection_source=r["source"], calculate=True)
        for r in panel()
    ]
    rows.extend(view(state, calculate=True) for state in macro_states())
    for i in range(84):
        state = fight()
        state["player"].update(hp=1 + i % 70, block=i * 4)
        state["enemies"][0]["hp"] = 1 + i % 12
        rows.append(replace(view(state, calculate=True), mode=i % 2))
    rows.append(replace(view(event()), event_bias=(0.125, -0.25)))
    assert len(rows) == 500
    return rows


@pytest.mark.parametrize("shape", SHAPES)
@torch.no_grad()
def test_menu_gate(shape, mixed):
    check_menus(shape, mixed, "cpu")


@pytest.mark.skipif(os.environ.get("STS2_S15_EXCLUSIVE_ROCM") != "1", reason="Exclusive ROCm only")
@pytest.mark.parametrize("shape", SHAPES)
@torch.no_grad()
def test_rocm_forest_gate(shape, mixed):
    assert torch.version.hip and torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    check_menus(shape, mixed, "cuda")


def check_menus(shape, mixed, device):
    torch.manual_seed(515)
    original = Model(shape)
    packed = PackedSchema15Model(shape)
    reduced = PackedSchema15Model(shape, bf16=True)
    packed.load_state_dict(original.state_dict())
    reduced.load_state_dict(original.state_dict())
    packed.to(device)
    reduced.to(device)
    forest = PublicForest(mixed) if device == "cuda" else None
    # Freeze reference outputs once per distinct input. Repack in 20 different
    # permutations to vary neighbors, padding, local offsets and reduction sizes.
    refs = [original.actor(row).logits for row in mixed]
    rng = random.Random(15)
    order = list(range(len(mixed)))
    count = matches = 0
    kl = error = 0.0
    for _ in range(20):
        rng.shuffle(order)
        for start in range(0, len(order), 32):
            idx = order[start : start + 32]
            if forest is not None:
                b = forest.slice(idx).to(device).public
            else:
                b = collate([mixed[i] for i in idx]).public
            expected = torch.nn.utils.rnn.pad_sequence(
                [refs[i] for i in idx], batch_first=True, padding_value=-torch.inf
            )
            exact = packed.policy(b).logits.cpu()
            approx = reduced.policy(b).logits.cpu()
            legal = b.legal.cpu()
            for z in (expected, exact, approx):
                assert torch.equal(z.isfinite(), legal)
                assert z[~legal].isneginf().all()
            error = max(error, (expected.softmax(1) - exact.softmax(1)).abs().max().item())
            p = expected.double().log_softmax(1)
            q = approx.double().log_softmax(1)
            kl += (p.exp() * (p - q).masked_fill(~legal, 0)).sum().item()
            matches += (p.argmax(1) == q.argmax(1)).sum().item()
            count += len(idx)
    print("gate", shape, count, error, kl / count, matches, flush=True)
    assert count >= 10000 and error <= 2e-5 and kl / count <= 0.001 and matches / count >= 0.99


def test_csr_and_isolation(mixed):
    probes = []
    for layout in LAYOUTS:
        for value in (None, 0, -200, 999, 1.00000007):
            present = {} if value is None else dict.fromkeys(layout.fields, value)
            probes.append(
                Sparse(layout.layout_id, tuple(enumerate(present.values())), flags(layout, present))
            )
    complete = stage(probes)
    torch.testing.assert_close(
        SparseSlice.from_csr(complete).scatter(),
        torch.tensor(scatter(complete)),
        atol=1e-7,
        rtol=1e-6,
    )
    rows = [
        mixed[0],
        mixed[-1],
        mixed[-2],
        view(dict(decision="combat_play", hand=[], enemies=[], player={})),
    ]
    csr = stage(r.live for d in rows for root in (*d.board, *d.menu) for r in root.walk())
    batch = collate(rows)
    torch.testing.assert_close(
        batch.public.sparse.scatter(), torch.tensor(scatter(csr)), atol=1e-7, rtol=1e-6
    )
    assert batch.public.sparse.layout_id.dtype == torch.uint16
    assert batch.public.sparse.flags.dtype == torch.uint8
    assert sum(len(level.target_link) for level in batch.public.levels) > 0
    csr.masks[0] = 255
    with pytest.raises(ValueError):
        SparseSlice.from_csr(csr)
    with pytest.raises(ValueError):
        collate(rows, choices=[0, 0, 0, 1])
    model = PackedSchema15Model()
    with torch.no_grad():
        p = model(batch)[0]
        changed = replace(batch, private=(torch.ones(4, 3, dtype=torch.long),) * 2)
        assert torch.equal(p.logits, model(changed)[0].logits)
        assert p.probabilities[-1, 0] == 1
        other = collate([rows[0], rows[1], replace(rows[2], mode=1 - rows[2].mode), rows[3]])
        model.actor.mode.weight[0].add_(0.25)
        assert torch.equal(model(batch)[0].logits[:2], model(other)[0].logits[:2])


@pytest.mark.parametrize("shape", SHAPES)
def test_gradients_step_export(shape, mixed):
    torch.manual_seed(715)
    raw = Model(shape)
    net = PackedSchema15Model(shape)
    net.load_state_dict(raw.state_dict())
    rows = [mixed[0], mixed[-1], mixed[-2], view(selector()), view(fight(), calculate=True)]
    private = (torch.randint(1, 168, (5, 7)), torch.randint(0, 1152, (5, 7)))
    choices = torch.tensor([0, 1, 1, 2, 3])
    aux = torch.ones(5, 12)
    aux[1:3, 2] = 0
    y = torch.tensor(
        [
            [-1.0, 2.0, 0.4, 1.0],
            [-0.8, -1.0, -0.7, 0.0],
            [-2.0, -3.0, 3.0, 1.0],
            [-1.6, 1.0, 2.0, 0.0],
            [-2.0, 4.0, 8.0, 5.0],
        ]
    )
    batch = collate(rows, choices=choices, private=private, aux=aux, targets=y)
    ref, values = raw(rows, private=private)
    p, v = net(batch)
    for expected, actual in zip(values, v, strict=True):
        torch.testing.assert_close(expected, actual, atol=2e-6, rtol=1e-5)
    logits = torch.nn.utils.rnn.pad_sequence(
        [r.logits for r in ref], batch_first=True, padding_value=-torch.inf
    )
    reference, _ = ppo_loss(raw.critic, logits, values, batch.public.macro, choices, y)
    tasks = raw.auxiliary(ref, choices, aux, aux_scale(aux))
    optimizer = torch.optim.Adam(raw.parameters(), lr=1e-5, eps=1e-5)
    (reference + sum(tasks) * (0.01 / 64)).mean().backward()
    ref_norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), 0.5)
    optimizer.step()
    learner = Learner(net)
    learner.begin_update()
    norm = learner.step([batch])
    learner.end_update()
    assert ref_norm > 0.5 and net.critic.fut_out.weight.grad.count_nonzero()
    torch.testing.assert_close(norm, ref_norm, rtol=2e-5, atol=1e-6)
    gmax = wmax = 0.0
    for name, param in net.named_parameters():
        r = raw.get_parameter(name)
        assert (r.grad is None) == (param.grad is None)
        if r.grad is not None:
            torch.testing.assert_close(param.grad, r.grad, atol=2e-6, rtol=2e-4, msg=name)
            gmax = max(gmax, (param.grad - r.grad).abs().max().item())
        torch.testing.assert_close(param, r, atol=1e-7, rtol=0, msg=name)
        wmax = max(wmax, (param.detach() - r.detach()).abs().max().item())
    print("step", shape, norm.item(), gmax, wmax)
    for reduced in (False, True):
        data = export_actor(net.actor, bf16=reduced)
        actor = load_actor(data)
        assert export_actor(actor, bf16=reduced) == data
        for name, module in net.actor.named_modules():
            if isinstance(module, OperandLinear):
                module.bf16 = reduced
        with torch.no_grad():
            assert torch.equal(actor(rows[2]).logits, net.actor(rows[2]).logits)
        corrupt = bytearray(data)
        corrupt[-64] ^= 1
        with pytest.raises(ValueError, match="checksum"):
            load_actor(corrupt)
        corrupt[180] ^= 1
        corrupt[-32:] = hashlib.sha256(corrupt[:-32]).digest()
        with pytest.raises(ValueError, match="directory"):
            load_actor(corrupt)


class Scratch(TorchDispatchMode):
    """Count distinct live tensor storage, including outputs, excluding original inputs."""

    def __init__(self, *inputs):
        super().__init__()
        self.seen = {x.untyped_storage()._cdata for x in inputs}
        self.peak = self.live = self.tile = 0

    def release(self, key, n):
        self.live -= n
        self.seen.remove(key)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (list, tuple)) else [out]:
            if isinstance(t, torch.Tensor):
                s = t.untyped_storage()
                key = s._cdata
                if key not in self.seen:
                    self.seen.add(key)
                    self.live += s.nbytes()
                    self.peak = max(self.peak, self.live)
                    weakref.finalize(s, self.release, key, s.nbytes())
                if func == torch.ops.aten.bmm.default:
                    self.tile = max(self.tile, *t.shape[-2:])
        return out


@pytest.mark.parametrize("shape", SHAPES)
def test_sibling_boundary(shape):
    torch.manual_seed(91)
    model = PackedSchema15Model(shape)
    peaks = []
    for m in (256, 512, 1024):
        row = boundary(m)
        batch = collate([row])
        actor = model.actor
        ref = actor(row)
        params = tuple(actor.sibling.parameters())
        grads = torch.autograd.grad(ref.logits.square().mean(), params)
        p = model.policy(batch.public)
        actual = torch.autograd.grad(p.logits.square().mean(), params)
        error = (p.probabilities[0] - ref.probabilities).detach().abs().max().item()
        assert p.logits.shape == (1, m) and error <= 2e-5
        for g, h in zip(grads, actual, strict=True):
            assert h.isfinite().all()
            torch.testing.assert_close(g, h, rtol=2e-4, atol=2e-6)
        qkv = torch.randn(m, 768, requires_grad=True)
        spans = Spans.build([m])
        start = perf_counter()
        packed_attention(qkv, spans, siblings=True).sum().backward()
        elapsed = perf_counter() - start
        qkv.grad = None
        with Scratch(qkv, spans.offsets) as scratch:
            packed_attention(qkv, spans, siblings=True).sum().backward()
        assert qkv.grad.isfinite().all() and scratch.tile == 64
        peaks.append(scratch.peak)
        print("stress", shape, m, error, elapsed, scratch.peak)
    assert all(b <= 2.1 * a for a, b in zip(peaks, peaks[1:]))


def test_credit_and_panel():
    predicted = torch.tensor([[0.0, 2.0, 2.0], [0.0, 3.0, 1.0], [0.0, 4.0, 2.0]])
    t = targets(
        predicted,
        torch.zeros(2),
        [1.0, 2.0],
        [False, False],
        [False, True],
        [True, False, False],
        [1, 2],
    )
    torch.testing.assert_close(t[:, 2:4], torch.tensor([[5.0, 0.0], [6.0, 4.0]]))
    torch.testing.assert_close(t[:, 4:], torch.tensor([[0.0, 2.0], [0.0, 3.0]]))
    with pytest.raises(ValueError):
        targets(
            predicted,
            torch.zeros(2),
            [1.0, 2.0],
            [False, False],
            [False, True],
            [True, False, False],
            [1, 1],
        )
    sampler = Reservoir(5)
    for i in range(600):
        sampler.offer(i, i >= 500, 1 if i == 0 else 2)
    assert sampler.counts == [499, 100] and len(set(sampler.indices)) == 228
    rows = [view(fight()), view(event())]
    model = PackedSchema15Model()
    b = collate(rows).public
    policy = model.policy(b)
    behavior = policy.logits.detach().log_softmax(1)
    frozen = FixedPanel.freeze(b, [r.bindings for r in rows], (2, 3), (1, 1), behavior, model)
    assert frozen.score(model)["start"]["combined"] == 0
    with torch.no_grad():
        model.actor.macro[2].weight.mul_(3)
    after = frozen.score(model)["start"]
    assert after["combined"] == after["macro"] / 2 > 0


def test_cpu_smoke():
    script = Path(__file__).resolve().parents[1] / "gpu_benchmark.py"
    result = subprocess.run(
        [sys.executable, str(script), "--cpu-smoke"],
        check=True,
        capture_output=True,
        text=True,
        timeout=150,
    )
    report = json.loads(result.stdout)
    assert len(report["runs"]) == 8
    for run in report["runs"]:
        assert run["steps"] == 2 and len(run["panel"]) == 3
        assert run["timings"]["backward"] > 0
        assert run["probes"] >= 1 and run["panel_bytes"] > 0
        assert run["panel"][0]["start"]["combined"] == 0


@pytest.mark.skipif(sys.platform != "win32" or not shutil.which("g++"), reason="Native packer")
def test_forest_owner_links_and_gradients():
    torch.manual_seed(515)
    first = view(fight())
    other = fight()
    other["enemies"][0]["hp"] += 1
    second = view(other)
    rows = [first, second, view(event()), replace(first, mode=0), view(selector())]
    forest = PublicForest(rows)
    model = PackedSchema15Model()
    for order in ([1, 0, 3, 0, 2], [4], [2, 1]):
        plain = collate([rows[i] for i in order])
        compact = forest.slice(order)
        assert torch.equal(plain.public.legal, compact.public.legal)
        if len(order) == 5:
            assert (
                len(compact.public.tags) < len(compact.public.sparse.flags) < len(plain.public.tags)
            )
        expected = model(plain)[0]
        actual = model(compact)[0]
        torch.testing.assert_close(actual.features, expected.features, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(actual.probabilities, expected.probabilities, atol=2e-5, rtol=0)
        params = tuple(model.actor.parameters())

        def gradients(policy):
            loss = policy.logits.log_softmax(1)[:, 0].mean() + policy.context.square().mean()
            return torch.autograd.grad(loss, params, allow_unused=True)

        for a, b in zip(gradients(actual), gradients(expected), strict=True):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-4)

    # Duplicate public referents share the pre-bias score. Distinct biases,
    # legal slots, action identities and owner boundaries all survive.
    biased = replace(first, event_bias=tuple(0.125 * i for i in range(len(first.menu))))
    pair = PublicForest([first, biased]).slice([0, 1])
    sources = pair.public.score_source.view(2, -1)
    assert sources[0].unique().numel() < len(first.menu)
    assert torch.equal(sources[0] + len(first.menu), sources[1])
    logits = model(pair)[0].logits
    torch.testing.assert_close(logits[1] - logits[0], torch.tensor(biased.event_bias))

    broken = replace(first.board[0], live=replace(first.board[0].live, mask=255))
    with pytest.raises(ValueError):
        PublicForest([first, replace(first, board=(broken, *first.board[1:]))])
    with pytest.raises(ValueError):
        PublicForest([first, replace(first, refs=())])
