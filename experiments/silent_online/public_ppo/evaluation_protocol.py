"""Reproducible TIME1129 evaluation metadata, shared by CLI, dashboard and paired probes."""

import os
from pathlib import Path

from pipeline_state import sha


def describe(checkpoint, schema, weights, act_list, seeds, cap, *, runtime=None, dll=None,
             greedy=False, seed_start=0, search_gamma=None):
    from policy_options import experiment_protocol
    from prior_withdrawal import options
    from settings import runtime_host

    checkpoint = Path(checkpoint).resolve(strict=True)
    if not dll:
        dll = os.environ.get(f"PUBLIC_SCHEMA{schema}_DLL")
    host = Path(runtime).resolve(strict=True) if runtime else None
    return dict(
        checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
        schema=schema, weights=weights, act_list=act_list, panel="TIME1129_EVAL",
        seed_start=seed_start, seeds=seeds, rng_entropy=[21129, 2, "index"],
        max_episode=cap, action_selection="greedy" if greedy else "sample",
        search_gamma=search_gamma, runtime=str(host) if host else None,
        policy_options=options(checkpoint, experiment_protocol()) if schema == 13 else {},
        host_sha256=sha(runtime_host(host)) if host else None,
        actor_dll_sha256=sha(Path(dll)) if dll and Path(dll).is_file() else None,
    )
