"""CPU unit tests for the Collection15 observer non-interference qualification suite.

Mirrors every check in collection15/fixture15.py (synthetic 3-update chain, blind PRED lanes,
zero control records, deliberate state-mutation rejection across all checked categories, tamper
detection, RMS/p99/max math, v11520 A/A ratio math, and equivalence='unresolved' abstention)
plus parameterized start_version verification.
"""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

PUBLIC_PPO = Path(__file__).resolve().parents[1]
if str(PUBLIC_PPO) not in sys.path:
    sys.path.insert(0, str(PUBLIC_PPO))

from s16_live.observer_qual import audit as a  # noqa: E402
from s16_live.observer_qual import compare as cmp  # noqa: E402
from s16_live.observer_qual import wire as w  # noqa: E402


class _Vec:
    def __init__(self, data, dtype):
        self.data, self.dtype, self.shape = data, dtype, (len(data),)

    def __getitem__(self, key):
        return _Vec(self.data[key], self.dtype)

    def nonzero(self):
        return (_Vec([i for i, x in enumerate(self.data) if x], "int64"),)

    def tolist(self):
        return list(self.data)


def _sample(v: int, i: int):
    lanes = {j: dict(practice=2000, replay=100) for j in range(6)}
    ver = v + max(i - 1, 0)
    for j in range(6, 24):
        ends = (1023, 2047, 3071, 4095)
        episodes = [
            dict(
                lane=j,
                offset=end,
                steps=1024,
                trajectory=i * 4 + k,
                win=bool(j % 2),
                step_limit=False,
                status="terminal",
            )
            for k, end in enumerate(ends)
        ]
        base = dict(lane=j, seed=j + 141, trajectory=i * 4 + 4, step=0, last_version=ver)
        lanes[j] = dict(
            practice=0,
            replay=0,
            stream=dict(base=base),
            episodes=episodes,
            terminal=_Vec([k in ends for k in range(4096)], "bool"),
            logp=_Vec([-1.0] * 4096, "float32"),
            macro=_Vec([False] * 4096, "bool"),
        )
    return NS(
        generation=v + i,
        version=ver,
        count=4096,
        lanes=lanes,
        metrics=dict(gap_seed_rows=600),
    )


def _cursor(v: int, j: int):
    return NS(
        generation=v,
        unpack=lambda _i: dict(base=dict(lane=j, seed=141 + j, trajectory=0, step=0)),
    )


@pytest.mark.parametrize("v", [11584, 12608])
def test_collection15_fixture_parity(tmp_path: Path, v: int) -> None:
    roots = [(tmp_path / "first").resolve(), (tmp_path / "second").resolve()]
    for sub in roots:
        sub.mkdir()
    pin = w.digest(b"fixture")
    cursors = {i: _cursor(v, i) for i in range(24)}
    arms = [a.Audit(sub, bool(i), v, cursors, pin) for i, sub in enumerate(roots)]

    docs = [dict(labels=[pin] * 6)] * 2
    for i in range(3):
        g = v + i
        for arm in arms:
            batch = _sample(v, i)
            values = _Vec([-1.0] * 98304, "float32")
            actor = arm.bind(batch, str(batch.version).encode(), time.perf_counter_ns())

            def snap():
                return dict(selected=pin, state=values.data[0])

            def call():
                return arm.capture(batch, values) if arm.on else {}

            rec = a.checked(snap, call)
            w.put(
                arm.root / f"audit{g}.json",
                dict(rec, g=g, enabled=arm.on, selected=pin, actor=actor),
                16384,
            )
        assert cmp.audit(roots, g, docs, v)["unchanged"] is True
        pred = json.loads((roots[1] / f"p{g}.json").read_bytes())
        assert pred["forecast"] == 0 and len(pred["lanes"]) == 9
        assert [x[0] for x in pred["lanes"]] == list(w.PRED)

    # Control arm must contain only its 3 audit files (zero observer records).
    assert len(list(roots[0].iterdir())) == 3

    # Wrong arm ordering and wrong selected label must be rejected.
    with pytest.raises(ValueError, match="state mutation"):
        cmp.audit(roots[::-1], v + 2, docs, v)
    with pytest.raises(ValueError, match="wrong label"):
        cmp.audit(roots, v + 2, [dict(labels=[w.ZERO] * 6)] * 2, v)

    # Every checked state category must reject mutation inside the callback.
    for k in (
        "model",
        "optimizer",
        "win",
        "numpy",
        "rng",
        "batch",
        "selected",
        "labels",
        "ema",
        "python",
    ):
        state = {k: pin}
        with pytest.raises(ValueError, match="observer changed"):
            a.checked(state.copy, lambda k=k: state.update({k: w.ZERO}))

    # Unaligned first inputs must be rejected; historical ratios & abstention must match spec.
    with pytest.raises(ValueError, match="unmatched first"):
        cmp.historical({}, v, v)
    x = struct.pack("<fff", 0, 1, 2)
    delta = cmp.numeric(x + x, struct.pack("<fff", 1, 1, 2) + x)
    assert abs(delta[0]["rms"] - 2**-0.5) < 1e-12
    assert delta[1]["changed"] == 0
    ref = [dict(zip(("rms", "p99", "maximum"), row)) for row in cmp.REFERENCE]
    out = cmp.historical(dict(delta=ref), v, v)
    assert all(val == 1 for col in out["relative_to_AA"] for val in col.values())
    assert out["equivalence"] == "unresolved"
    assert "relative_to_AA" not in cmp.historical(dict(delta=ref), v + 1, v)

    # Tampering with a sealed observer record must be rejected.
    with (roots[1] / f"h{v + 2}.json").open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="changed observer"):
        cmp.audit(roots, v + 2, docs, v)
