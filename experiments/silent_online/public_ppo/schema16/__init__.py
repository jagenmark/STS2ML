"""Isolated S16 macro observations, inference and scratch qualification.

This package exposes individual collection, update and recovery operations.
It has no live launcher. The standalone S15 worker imports require
public_ppo on PYTHONPATH. From the
repository root in PowerShell, during a permitted CPU window, use

    $env:PYTHONPATH = 'experiments/silent_online/public_ppo'
    $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
    $python = '.venv/cpu/Scripts/python.exe'
    & $python -B -m schema16.host_reference
    & $python -B -m pytest -p no:cacheprovider -q "$env:PYTHONPATH/schema16"

Public interface
----------------
Use one observation.Lane per game. Use Lane.new_game() only at a known
fresh start. Lane() starts with unknown history. Supply Frame(state,
actions, source, layout, offers) in order, including combat, nested
selectors and the terminal. Use only published student views, original
commands, audited selector sources and optional public get_map responses.
After a real command succeeds call lane.advance(decision, index, after)
with the resulting public state before observing that state. An existing
calculated student decision can be supplied as observe(..., prepared=d).
Use Frame(owner_facts=True, facts=...) when the S15 owner has explicitly
supplied the route facts, including an intentional absence on practice.

Decision.base is the original S15 projection. S16 adds a context mapping
and one mapping per legal action on macro frames. Absent fields have an
unset presence bit. Counts describe physical cards with possible triggers.
deck.known.* counts resolved copies, deck.unresolved.* counts unreviewed
copies and delta.* contains signed changes. Sequential include/omit rows
give the incremental change. Random transforms expose only proven pool
facts. path.* covers feasible continuations on the public topology. Visible
hallways and elites count as fights, with a separate fight_including_boss.
Resource estimates ending in if_now use the current inventory and HP.
fight.next.* is conditional on the corresponding next encounter type.
fight.p.* and event.p.* include the immediate public destination chance.
All rules assume the pinned v114 unlocked solo game without custom modes.
The host may privately skip events. Newly eligible or uncertain identities
therefore need not have an individual probability.

Integration
-----------
For an already isolated host use bridge.make_lane(host, fresh=True,
reader=reader, audit=True) before the original reset. Restore with the
original S15 snapshot plus public_proof() via restore_verified. For a
practice save at the current decision use practice_prefix() and pass that
bound prefix to a separate lane. A save without such a prefix starts
partial. Keep ordinary games, practice copies and replays separate. Use
bridge.Paired after the original Dual.start for paired distillation.
Use bridge.bank_practice() in place of the original practice factory when
driving an S16 lane. The original owner chooses the boss reward skips and
map edge. Every accepted intermediate command advances public history and
has a replay receipt on audited lanes. These commands create no PPO rows.
offline.replay, offline.recorded and offline.distill_replay support decoded
fixtures. Only teacher bindings and post-bias labels cross the alignment
boundary. No private teacher state belongs in a Frame.

reward_capture.patched_source returns source text for a separate, already
patched v114 simulator build. It never writes to the host. A caller of
isolated_trace() passes its environment delta to that isolated child alone
and its Reader to make_lane. Each synchronous record represents one
generated public combat reward set before collection, including zero offers.
Version 2 also records the public White Beast Statue status at generation
because a wax statue can melt at combat end. Version 1 remains readable.
An unobserved roll invalidates the running odds. Declines and a full belt
cannot establish a miss. Building and qualifying this host remain separate
gates.

Use model.collate or model.Forest with exactly the same ordered S15 owners.
inference.Frozen(actor).choose preserves the returned command objects.
For native=True, pass library=native.Library(path, sha256) to select the
isolated ABI 2 scorer. Without that argument ABI 1 still handles zero
adapters and unchanged combat, with a packed fallback for nonzero macro
adapters. Grouped greedy is opt-in
via grouped=True in offline evaluation only. Its receipts use a separate
exclusive JSONL file with the ordered legal logits and a public decision
digest. Use offline.verify_receipt with independently supplied scores to
replay the comparison and its deterministic representative.

Offline migration
-----------------
Use existing, non-overlapping directories outside the artifact tree and a
trusted lowercase receipt SHA-256. The input copy contains latest.json,
vN.json, vN.pt and any original practice protocols. Example commands are

    & $python -B -m schema16.migration convert $copy $out --receipt $s15Digest
    & $python -B -m schema16.migration verify $archive --receipt $s16Digest

The output contains an exclusive vN.s16.pt and vN.s16.json, with no latest
pointer. Only the pinned format-1 scratch configuration is supported. The
old runner checks the source before conversion. Loading verifies component
hashes, reverse projection, clocks, streams, bank and protocols. RNG is
returned as data. The caller's CPU generator is restored on exit.

    from schema16 import inference, migration, qualification
    archive = migration.restore(path, expected_receipt=receipt)
    report = qualification.step_zero(archive, copy_dir, decisions, native=True)
    policy = inference.Frozen(archive.actor("ema5m"), native=True)

Pass verified nonterminal decisions to the gate. It compares all three
tracks to the separate source on each implementation independently.
The step-zero native check requires the existing matching S15 library.
Migration v2 preserves every inherited Adam and NorMuon clock. Only the
two new Adam slots begin with zero steps and zero moments. It cannot load
a trained S16 checkpoint. Source changes invalidate the execution digest.
Always reconvert to a new directory and preserve the original receipt.

Native qualification
--------------------
Use an existing, empty directory outside the repository. The builder reads
the pinned S15 source and generates the specialized unit only in that
directory. It refuses to overwrite a DLL. Use the printed digest.

    & $python -B -m schema16.native_build $isolated

The collector also requires an existing matching S15 encoder. ABI 2
validates its own envelope, inner ABI 1 actor and sparse macro columns.
For the optional S16 collector accelerator, build the separate CPython
extension in another empty directory outside this checkout with

    & $python -B -m schema16.public_codec $codecDirectory

In the isolated process only, set S16_PUBLIC_CODEC and S16_PUBLIC_CODEC_SHA256
to the resulting absolute path and verified digest. The Python reference
remains available when both settings are absent. Keep these settings fixed
throughout publication and recovery. See QUALIFICATION.md for coverage.

native_qualification.audit compares the queue, zero and combat paths and
both FP32 and BF16 scores with individual and packed references. Supply
real public decisions, a nonzero CPU actor and a headroom guard. Pin its
report with streams.digest and check native_qualification.verify. The gate
also checks the original S15 report. Report the distinct inputs, repeated
passes and weight provenance. A synthetic adapter probe cannot qualify a
trained policy. native_qualification.benchmark times one-thread staging,
scores, checked inference and the collector queue separately from host RPC.

Scratch boundary
----------------
checkpoint.cursors yields a verified bank and one torch-free cursor per
lane. Keep the approved S15 scratch curriculum configured in each isolated
worker for the entire collection, including restore. Use the original
human-pool report for reserved groups and the original shared save cache.
The caller supplies separately verified hosts and reward readers. Call
collector.make_student, Student.resume(cursor), then collector.worker for
each three-lane group. Drain all eight ready replies via learner.Groups.receive
before collect. Pass learner.snapshot(learner) at a closed update boundary.
The original barrier checks the shared-memory receipts. A single owner
permutation binds the public forest and sparse features, with labels and
private critic inputs kept separate. learner.update consumes a full scratch
rollout with the S15 optimizer, targets, shuffle, rows, rates and EMA rules.
The caller owns closing rollouts and worker resources, including on failure.

Use checkpoint.materialize(archive, device=...) for an independent migration
handoff. checkpoint.publish writes exclusive trained-vN.s16.pt and receipt
files and then switches latest.s16.json in a separate offline directory.
Keep the returned receipt for expected_previous and for checkpoint.restore
with expected_receipt. Supply checkpoint.Runtime(library, staged_host) for
both operations. Restore verifies both clocks, original protocol bytes,
all streams and bank entries. Call checkpoint.install_rng only when ready
to continue. Verifying a file does not install its CPU RNG or advance lanes.

For opt-in CPU tests set S16_ABI2, S16_ABI2_SHA256, S16_HOST and, for the
copied v6144 historical tests, S16_HISTORICAL_ARCHIVE and
S16_HISTORICAL_RECEIPT. The scratch fixture uses reduced CPU geometry.
Full-size ROCm, memory, throughput, continuation and live operational gates
remain separate. No test here authorizes a launch or a change to S15.
"""
