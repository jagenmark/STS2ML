import numpy as np
import pytest

from pre_fight_model import paired_intervals


def _unbatched(rows, baseline, prediction, draws):
    seeds = sorted({row["seed"] for row in rows})
    totals = np.zeros((len(seeds), 4))
    for row, (bd, bh), (pd, ph) in zip(rows, baseline.T.tolist(), prediction.T.tolist()):
        dead = int(row["dead"])
        hp = row["hp_out"]
        totals[seeds.index(row["seed"])] += (
            (pd - dead)**2 - (bd - dead)**2, 1,
            (abs(ph - hp) - abs(bh - hp)) * (1 - dead), 1 - dead)
    sums = totals[draws].sum(axis=1)

    def interval(column):
        valid = sums[:, column + 1] > 0
        if valid.any():
            return np.quantile(sums[valid, column] / sums[valid, column + 1], [.025, .975]).tolist()

    return dict(brier_delta=interval(0), survivor_hp_mae_delta=interval(2))


@pytest.mark.parametrize("n, survivors", [
    (0, 0),
    (1, 1),
    (32, 0),
    (37, 1),  # Odd number of indices in the first batch and a partial last batch.
    (131, 131),  # Four full batches.
])
def test_paired_intervals_preserve_draws_and_results(monkeypatch, n, survivors):
    # Unequal clusters in a different order from the lexicographically sorted seeds.
    seed_ids = [*reversed(range(n)), *range(1, n, 2)]
    rows = [dict(seed=f"run_{seed}", dead=i >= survivors, hp_out=(i * 17) % 65)
            for i, seed in enumerate(seed_ids)]
    baseline, prediction = np.random.default_rng(515).random((2, 2, len(rows)))
    draws = np.random.default_rng(216).integers(n, size=(2000, n))
    expected = _unbatched(rows, baseline, prediction, draws)

    default_rng = np.random.default_rng
    batches = []

    class RecordingGenerator:
        def __init__(self, seed):
            self.rng = default_rng(seed)

        def integers(self, *args, **kwargs):
            batch = self.rng.integers(*args, **kwargs)
            assert batch.size <= 65_536
            batches.append(batch)
            return batch

    monkeypatch.setattr(np.random, "default_rng", RecordingGenerator)
    actual = paired_intervals(rows, baseline, prediction)
    np.testing.assert_array_equal(np.concatenate(batches), draws, strict=True)
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if value is None:
            assert actual[key] is None
        else:
            assert np.asarray(actual[key]).tobytes() == np.asarray(value).tobytes()
