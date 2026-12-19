"""Private, single-use synchronized ROCm wall-clock probes. Never imported by the production learner."""
from collections import defaultdict
from contextlib import contextmanager
import threading
import time


def install(run):
    import torch
    import torch.nn.functional as F
    from schema14_packed import GpuGeneration
    from schema14_aux_training import AuxUpdate

    main_thread = threading.get_ident()
    events = defaultdict(list)
    index = 0
    active = False
    detailed = False
    target = False
    base = run.version

    def stamp():
        torch.cuda.synchronize()
        return time.perf_counter()

    @contextmanager
    def timed(key):
        start = stamp()
        yield
        events[key].append((start, stamp()))

    def wrap(obj, name, key, *, sample=False):
        original = getattr(obj, name)

        def call(*args, **kwargs):
            if active and threading.get_ident() == main_thread and (not sample or detailed):
                with timed(key):
                    return original(*args, **kwargs)
            return original(*args, **kwargs)

        setattr(obj, name, call)

    def attach(node, key):
        starts = []

        def begin(grads):
            starts.append(stamp())

        def finish(inputs, outputs):
            events[key].append((starts.pop(), stamp()))

        node.register_prehook(begin)
        node.register_hook(finish)

    def graph(loss):
        todo, seen = [loss.grad_fn], set()
        while todo:
            node = todo.pop()
            if node is None or node in seen:
                continue
            seen.add(node)
            name = node.name()
            for part in ('EmbeddingBagBackward', 'PackedAttentionBackward', 'AddmmBackward',
                         'NativeLayerNormBackward', 'IndexSelectBackward', 'GeluBackward',
                         'ToCopyBackward', 'MmBackward', 'BmmBackward', 'EmbeddingBackward'):
                if part in name:
                    attach(node, part)
                    break
            todo.extend(x for x, _ in node.next_functions)

    model = run.learner
    old_targets = model.targets
    old_loss = AuxUpdate.loss
    old_to = torch.Tensor.to
    old_update = run.update

    def targets(*args, **kwargs):
        nonlocal target
        target = True
        try:
            return old_targets(*args, **kwargs)
        finally:
            target = False

    def loss(*args, **kwargs):
        nonlocal index, detailed
        if not active:
            return old_loss(*args, **kwargs)
        detailed = (index % 16 == (index // 16 + run.version - base) % 16)
        index += 1
        with timed('forward_with_probes'):
            out = old_loss(*args, **kwargs)
        if detailed:
            graph(out[0])
        detailed = False
        return out

    def cast(x, *args, **kwargs):
        if detailed and threading.get_ident() == main_thread and x.is_cuda and args and args[0] is torch.bfloat16:
            with timed('parameter_cast' if isinstance(x, torch.nn.Parameter) else 'input_cast'):
                return old_to(x, *args, **kwargs)
        return old_to(x, *args, **kwargs)

    totals = defaultdict(lambda: [0, 0.0])

    def drain():
        for key, items in events.items():
            totals[key][0] += len(items)
            totals[key][1] += sum(1000*(b-a) for a, b in items)
        events.clear()

    step = run.optimizer.step

    def bounded_step(*args, **kwargs):
        if active:
            # The finite-norm check immediately before Adam synchronized this stream.
            drain()
            if index % 96 == 0:
                print('partial', index, dict(totals), flush=True)
            with timed('adam'):
                return step(*args, **kwargs)
        return step(*args, **kwargs)

    def update(*args, **kwargs):
        nonlocal active, index
        index = 0
        active = run.version - base in (1, 2)
        if not active:
            return old_update(*args, **kwargs)
        events.clear()
        totals.clear()
        start = time.perf_counter()
        with timed('update'):
            result = old_update(*args, **kwargs)
        active = False
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        drain()
        result['hip_profile'] = dict(wall=wall, micro=index, events=dict(totals))
        print('profile', result['hip_profile'], flush=True)
        return result

    run.update = update
    model.targets = targets
    AuxUpdate.loss = loss
    torch.Tensor.to = cast
    wrap(model, 'targets', 'targets')
    wrap(GpuGeneration, '__init__', 'upload')
    old_slice = GpuGeneration.slice

    def sliced(*args, **kwargs):
        if not active:
            return old_slice(*args, **kwargs)
        with timed('target_slice' if target else 'train_slice'):
            return old_slice(*args, **kwargs)

    GpuGeneration.slice = sliced
    wrap(torch.autograd, 'backward', 'backward')
    wrap(torch.autograd, 'grad', 'probe_grad')
    run.optimizer.step = bounded_step
    wrap(torch.nn.utils, 'clip_grad_norm_', 'clip')
    wrap(run, '_smooth', 'ema')
    wrap(model.actor.trunk, 'forward', 'trunk', sample=True)
    wrap(model.critic, 'forward', 'critic', sample=True)
    wrap(model.aux_heads, 'forward', 'aux', sample=True)
    wrap(F, 'embedding_bag', 'embedding_bag', sample=True)
    wrap(F, 'linear', 'linear', sample=True)
    wrap(torch.ops.aten, '_efficient_attention_forward', 'attention', sample=True)
