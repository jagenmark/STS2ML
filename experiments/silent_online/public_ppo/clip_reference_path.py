"""Re-score private timing snapshots on the existing REG-02 menus.

The scoring step uses the native CPU actor. Summaries and digest checks can
also run from an archived set of scores without any model or engine.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from clip_reference_cost import ORDER, START, UPDATES, read, summarize_path
from critic_stability import decode


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_receipts(receipts):
    if (receipts["start"] != START or receipts["updates"] != UPDATES
            or set(receipts["blocks"]) != set(ORDER)):
        raise ValueError("Unexpected trial blocks")
    first = receipts["frozen"]["source"]
    for tag in ORDER:
        h = receipts["blocks"][tag]["chain"]
        if (len(h) != UPDATES + 2 or h[:2] != [first[f"v{i}.npz"] for i in (START - 1, START)]
                or any(len(d) != 64 or len(bytes.fromhex(d)) != 32 for d in h)):
            raise ValueError("Publication chain does not match the initial conditions")


def inventory(base, receipts):
    """Check all private publication hashes and fingerprints before scoring."""
    verify_receipts(receipts)
    base = base.resolve(strict=True)
    by_tag = {}
    endpoints = {START - 1, START, START + UPDATES - 1, START + UPDATES}
    for tag in ORDER:
        held = read(base / (tag + "-holds.json"))
        if not set(held).issubset({str(i) for i in range(START+1, START+UPDATES-1)}):
            raise ValueError("Unexpected temporary snapshot")
        files = {}
        by_tag[tag] = files
        for offset, expected in enumerate(receipts["blocks"][tag]["chain"]):
            version = offset + START - 1
            if version in endpoints:
                src = base / tag / "train"
            elif str(version) in held:
                src = base / ("hold-" + tag)
            else:
                continue
            path = src / f"v{version}.npz"
            if path.resolve(strict=True) != path or not path.is_file() or digest(path) != expected:
                raise ValueError(f"Bad private snapshot {tag} {version}")
            if version not in endpoints:
                st = path.stat()
                signature = dict(ino=st.st_ino, dev=st.st_dev, size=st.st_size, modified=st.st_mtime_ns)
                if signature != held[str(version)] or st.st_nlink != 1:
                    raise ValueError("Unverified temporary file identity")
            files[version] = path
    return by_tag


def capture(paths, receipts, expected):
    import rollout  # noqa: F401  Configure the public encoder before reading archived menus.
    from critic_stability import held_out, predict
    from ppo_actor import evaluation_weights

    observations, fixture = held_out()
    if any(fixture[k] != expected[k] for k in ("actor", "combat", "macro", "ema")):
        raise ValueError("Changed historical probe inputs")
    evaluated = {}
    for tag, files in paths.items():
        for version, path in files.items():
            sha = receipts["blocks"][tag]["chain"][version - START + 1]
            if sha not in evaluated:
                if digest(path) != sha:
                    raise ValueError("Changed weights during scoring")
                evaluated[sha] = {mode: predict(evaluation_weights(path, mode), observations)
                                  for mode in ("raw", "ema")}
        print("Scored", tag, len(files), "private snapshots", file=sys.stderr, flush=True)
    return dict(fixture=fixture, scores=evaluated, versions={k: list(v) for k, v in paths.items()})


def analyze(archive, receipts):
    verify_receipts(receipts)
    fixture = archive["fixture"]
    lengths = np.asarray(fixture["lengths"])
    if (len(lengths) != 256 or fixture["domains"] != [False]*128 + [True]*128
            or (int(sum(lengths[:128] > 1)), int(sum(lengths[128:] > 1))) != (102, 118)):
        raise ValueError("Changed REG-02 menus")
    scores = archive["scores"]
    expected = list(range(START - 1, START + UPDATES + 1))
    endpoints = [*expected[:2], *expected[-2:]]
    full = all(archive["versions"][tag] == expected for tag in ORDER)
    by_tag = {}
    used = set()
    for tag in ORDER:
        chain = receipts["blocks"][tag]["chain"]
        present = archive["versions"][tag]
        if (present != sorted(set(present)) or not set(endpoints).issubset(present)
                or not set(present).issubset(expected)):
            raise ValueError("Unmatched versions")
        offered = [chain[v - START + 1] for v in present]
        if not set(offered).issubset(scores):
            raise ValueError("Missing scored snapshot")
        used.update(offered)
        states = [scores[h] for h in offered]
        block = {}
        for mode in ("raw", "ema"):
            domains, values, policies = decode(states, fixture, mode)
            block[mode] = {}
            for name, take in (("combat", domains), ("macro", ~domains)):
                choice = take & (lengths > 1)
                v = values[:, take, 0]
                p = policies[:, choice]
                pair_tv = .5 * np.abs(p[[1, -1]] - p[[0, -2]]).sum(axis=-1).mean(axis=-1)
                pair_rms = np.mean((v[[1, -1]] - v[[0, -2]])**2, axis=-1)**.5
                d = dict(pair_tv=pair_tv.tolist(), pair_value_rms=pair_rms.tolist(),
                         net_tv=float(.5 * np.abs(p[-1] - p[1]).sum(axis=1).mean()))
                if full:
                    d.update(summarize_path(v, p))
                block[mode][name] = d
        by_tag[tag] = block
    if used != set(scores):
        raise ValueError("Unexpected scored snapshot")
    return dict(full=full, versions=archive["versions"], snapshots=len(used),
                fixture={k: v for k, v in fixture.items() if k not in ("lengths", "domains")},
                blocks=by_tag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cost", type=Path, help="Audited cost report from clip_reference_cost.py")
    parser.add_argument("archive", type=Path, help="Local gzip JSON with per-state scores")
    parser.add_argument("--capture", type=Path, help="Timing directory, only when creating a fresh score archive")
    args = parser.parse_args()
    receipts = read(args.cost)
    if args.capture:
        base = args.capture.resolve(strict=True)
        dst = args.archive.resolve()
        if (dst.parent != base or dst.name != "policy-paths.json.gz" or args.archive.is_symlink()
                or dst.exists() or base.parent.name != "clip-reference-v21618"
                or not base.name.startswith("clipcost") or not base.name.isalnum()):
            raise ValueError("Expected new private score archive")
        ref = Path(__file__).resolve().parents[3] / "docs/evidence/ppo-reference-v21293.json"
        archive = capture(inventory(base, receipts), receipts, read(ref)["probe_inputs"])
        before = analyze(archive, receipts)
        with dst.open("xb") as f:
            f.write(gzip.compress(json.dumps(archive, allow_nan=False).encode(), compresslevel=3, mtime=0))
    result = analyze(json.loads(gzip.decompress(args.archive.read_bytes())), receipts)
    if args.capture and before != result:
        raise ValueError("Re-reading the archive changed the result")
    result.update(scores_sha=digest(args.archive), cost_sha=digest(args.cost))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
