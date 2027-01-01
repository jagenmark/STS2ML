"""PERF-19 native actor selection and same-weight checks on live-shaped samples."""

from pathlib import Path

from common import ROOT, digest, fidelity, np
from schema15.native_actor import NativeActor, Prepared, _library

LIB = ROOT / "artifacts/perf18-20261227/native/int8.dll"
PIN = "634e8182b9629b8664c7e4f2c7d3b45ff3ae020ee0183854598c914b8caab9d0"


def check_lib():
    if digest(LIB) != PIN:
        raise ValueError("PERF-18 VNNI build changed")


def selective(data):
    # This selector is local to the loading thread and is consumed at load time.
    if _library(LIB).probe_config(3, 1) != 1:
        raise RuntimeError("AVX512 VNNI unavailable")
    return NativeActor(data, path=LIB)


def actor_worker(conn, cancel, folder, group, *args, **kwargs):
    """The eight spawned processes in each arm have their own actor factory."""
    from schema15 import overlap_collect

    if Path(folder).name == "ffn":
        check_lib()
        overlap_collect.NativeActor = selective
    elif Path(folder).name != "bf16":
        raise ValueError("Unknown precision")
    overlap_collect.worker(conn, cancel, folder, group, *args, **kwargs)


def compare(batch, data, arm):
    """Rescore each stratum on identical states and weights outside the timer."""
    items = sorted(batch.samples.items())
    panel = Prepared(pair[0] for _, pair in items)
    macro = np.array([bool(r.input.macro) for r in panel.rows])
    ref = NativeActor(data).bind(panel).run()
    test = selective(data).bind(panel).run()
    sizes = np.array([len(pair[1]) for _, pair in items])
    legal = np.arange(panel.width)[None, :] < sizes[:, None]
    for result in (ref, test):
        if not np.array_equal(result.legal, legal) or not np.isfinite(result.logits[legal]).all():
            raise ValueError("Invalid actor support or nonfinite legal score")
    x, y = [np.where(legal, r.logits, -np.inf) for r in (ref, test)]
    if np.array_equal(x, y):
        raise ValueError("Inactive quantization")
    result = fidelity(x, y, macro)
    # Check that workers really used the selected precision, with the original
    # queue log probabilities as an independent record of behavior.
    actual = np.concatenate([pair[1] for _, pair in items])
    errors = {}
    for name, scores in (("bf16", x), ("ffn", y)):
        z = scores.astype(np.float64)
        norm = z - np.logaddexp.reduce(z, axis=1, keepdims=True)
        errors[name] = float(np.max(np.abs(actual - norm[legal])))
    if not np.isfinite(actual).all() or errors[arm] > 1e-4:
        raise ValueError(f"Worker behavior mismatch for {arm}: {errors}")
    return dict(
        strata=result,
        counts=batch.counts,
        queue_max_logp_error=errors,
        mean_board=float(np.mean([r.input.board for r in panel.rows])),
    )
