"""PERF-04 instrumentation for a disposable source snapshot only."""

import textwrap

import clip_reference_trial


def edit(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"PERF-04 needs a fresh review of {anchor!r}")
    return source.replace(anchor, replacement)


def learner_source(source, objective, *, smoke=False):
    if objective == "learner":
        source = clip_reference_trial.instrument(source)
    elif objective != "actor" or clip_reference_trial.source_sha(source) != clip_reference_trial.REVIEWED:
        raise ValueError("Unknown objective or unreviewed learner")
    if not smoke:
        return source

    # Reuse the selected loss verbatim, including auxiliary terms. No step, RNG
    # advance, new minibatch or concurrent training in the reference probe.
    first = "                result = probe(ix, ix_gpu, mixed=bf16,"
    last = "                if not gpu_batch and not torch.isfinite(loss):"
    block = source[source.index(first):source.index(last, source.index(first))]
    probe = """                if updates == 0:
                    from perf04_probe import compare_gradient
                    def evaluate(inputs):
                        schema12_metrics = []
""" + textwrap.indent(block, "        ") + """                        return result, loss
                    extra["perf04_gradient"] = compare_gradient(
                        evaluate, inputs, (*parameters, *opt.prefight.parameters()))
"""
    return edit(source, first, probe + first)


def compare_gradient(evaluate, inputs, parameters):
    """Same staged minibatch, parameters, losses and FP32 precision, before clipping."""
    import torch

    gather = len(inputs) == 30
    if len(inputs) not in (29, 30) or (gather and inputs[23].shape[0] != 2):
        raise ValueError("Missing Schema 13 inverse plan")

    def snapshot(batch):
        heads, loss = evaluate(batch)
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        if any(g.dtype != torch.float32 for g in gradients if g is not None):
            raise ValueError("Expected FP32 gradients")
        vector = torch.cat([g.flatten() for g in gradients if g is not None]).cpu().double()
        return [v.detach().cpu() for v in (*heads, loss)], [g is None for g in gradients], vector

    ordinary = (*inputs[:23], *inputs[24:]) if gather else inputs
    outputs, unused, baseline = snapshot(ordinary)
    result = {}
    for key, batch in (("repeat", ordinary), ("gather" if gather else "ordinary", inputs)):
        heads, missing, gradient = snapshot(batch)
        if missing != unused or not all(torch.equal(x, y) for x, y in zip(outputs, heads, strict=True)):
            raise ValueError("First forward or gradient coverage changed")
        relative = float((gradient - baseline).norm() / baseline.norm())
        if not 0 <= relative <= GRAD_LIMIT:
            raise ValueError(f"FP32 {key} gradient drift {relative}")
        result[key] = relative
    return dict(result, exact_forward=True, elements=baseline.numel())


GRAD_LIMIT = 3e-6


def verify_loaded(net, ema, opt, saved, checkpoint):
    """Compare restored tensors with both pinned archives before the first update."""
    import torch

    def equal(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        if torch.is_tensor(a):
            b = torch.as_tensor(b)
            return a.dtype == b.dtype and torch.equal(a.detach().cpu(), b.cpu())
        return a == b

    if (not opt.state or not opt.prefight_adam.state
            or not equal(opt.state_dict(), saved["adam"])
            or not equal(opt.prefight.state_dict(), saved["prefight"])
            or not equal(opt.prefight_adam.state_dict(), saved["prefight_adam"])
            or not equal(torch.get_rng_state(), saved["cpu"])
            or not equal(torch.cuda.get_rng_state(), saved["gpu"])
            or any(not equal(value, checkpoint[name]) or not equal(ema.shadow[name], checkpoint["ema__" + name])
                   for name, value in net.named_parameters())):
        raise ValueError("Private resume changed model, EMA, optimizer, RNG or pre-fight state")
    return dict(generation=saved["generation"], decisions=saved["decisions"], ema_steps=ema.steps,
                critic_refresh=saved.get("critic_refresh", "behavior"),
                adam=len(opt.state), prefight_adam=len(opt.prefight_adam.state), shadow=len(ema.shadow))


def actor_stats(actor):
    import os
    from pathlib import Path
    import schema13_native

    dll = schema13_native.library()
    if not Path(dll._name).samefile(os.environ["PUBLIC_SCHEMA13_DLL"]):
        raise ValueError("Unexpected actor DLL")
    readers = []
    for game in actor.games:
        session = game._game
        if not getattr(session, "_row_request", None):
            raise ValueError("Missing row references")
        readers.append(type(session.process.stdout).__name__)
    from hashlib import sha256
    replay = sha256(b"".join(d.digest() for d in actor.perf04_digest))
    return dict(readers=readers, dll=str(dll._name), pid=os.getpid(),
                restores=sum(actor.perf04_restores), replay_sha=replay.hexdigest())


def transform(name, data, objective, *, smoke=False):
    if name not in ("ppo_timed.py", "ppo_actor.py", "ppo_learner.py", "bench_schema13_actors.py"):
        return data
    source = data.decode("utf-8").replace("\r\n", "\n")
    if name == "ppo_learner.py":
        source = learner_source(source, objective, smoke=smoke)
        if objective == "actor" and not smoke:
            return data
    elif name == "ppo_actor.py":
        source = edit(source, "        self.i = actor", """        self.i = actor
        import hashlib
        self.perf04_digest = [hashlib.sha256() for _ in range(self.lanes)]
        self.perf04_restores = [0] * self.lanes""")
        source = edit(source, "            restore_game(self.games[j], saved)", """            restore_game(self.games[j], saved)
            # restore_game checks the public digest against the recorded one.
            self.perf04_digest[j].update(saved["expected_digest"].encode())
            self.perf04_restores[j] += 1""")
        source = edit(source, '                self.seed_pool.invalidate(target["source"])\n                return False',
                      """                raise RuntimeError(f"Seed replay digest mismatch {target['source']}")""")
        source = edit(source, "        except (native.NativeError, TimeoutError):\n            self.replace(j)\n            return False",
                      '        except (native.NativeError, TimeoutError) as error:\n            raise RuntimeError("Seed replay failed") from error')
    elif name == "ppo_timed.py":
        source = edit(source, "        del saved, checkpoint", """        from perf04_probe import verify_loaded
        write(folder / f"perf04-loaded-{resume}.json", verify_loaded(net, ema, opt, saved, checkpoint))
        del saved, checkpoint""")
        source = edit(source, '                            result["panel_status"] = panel_status()',
                      """                            from perf04_probe import actor_stats
                            result["panel_status"] = panel_status()
                            result["perf04"] = actor_stats(actor)""")
        source = edit(source, "                    actor_panel_status=[", """                    perf04=[receipt["perf04"] for receipt in receipts],
                    actor_panel_status=[""")
    else:
        source = edit(source, 'FIELDS = ("digest",', 'FIELDS = ("command", "seed", "digest",')
        source = edit(source, "    runtime, native, codec = variant",
                      """    runtime, native, codec = variant
    if name == "B":
        os.environ["PUBLIC_SCHEMA13_DIRECT_PIPE"] = "1"
    else:
        os.environ.pop("PUBLIC_SCHEMA13_DIRECT_PIPE", None)""")
        source = edit(source, "                    hashes = []", """                    from perf04_probe import actor_stats
                    stats = actor_stats(actor)
                    stats["menus"] = {k: hashlib.sha256(shard[k].tobytes()).hexdigest()
                                      for k in ("a", "p", "offsets")}
                    hashes = []""")
        source = edit(source, "                                        hashes=hashes,",
                      "                                        perf04=stats, hashes=hashes,")
        source = edit(source, "    if psutil.virtual_memory().available", """    if (args.output.parent / "STOP").exists():
        raise InterruptedError("PERF-04 stop")
    if psutil.virtual_memory().available""")
    compile(source, name, "exec")
    return source.encode()
