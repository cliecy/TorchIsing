"""Public API checks on small independent data."""

import numpy as np
import pytest

from torchising.layout_search import LayoutPrior, fit_layout, optimize_layout, train_layout


def test_source_accounting():
    seen = []

    def f(x):
        seen.append(tuple(x))
        return x.sum()

    prior, cost = train_layout([f], 3, random_masks=12)
    assert cost == len(seen) == len(set(seen))
    assert prior.template == (1,) * 9


@pytest.mark.parametrize("beam", [False, True])
def test_budget_and_batch_blindness(beam):
    rng = np.random.default_rng(52)
    x = rng.integers(2, size=(40, 16))
    prior = fit_layout(x, rng.random((40, 3)))

    def trial(j):
        trace = {}

        def score(z):
            k = tuple(z)
            assert k not in trace
            trace[k] = float(z @ np.arange(16)) + (1.0e6 if len(trace) == j else 0)
            z[:] = 0
            return trace[k]

        out = optimize_layout(score, prior, beam=beam)
        assert trace[tuple(out["best"])] == out["value"] == max(trace.values())
        assert len(trace) == out["calls"] == 64
        return list(trace)

    expected = trial(None)
    assert trial(None) == expected
    for j in range(24, 64, 4):
        assert trial(j)[: j + 4] == expected[: j + 4]


@pytest.mark.parametrize("beam", [False, True])
def test_symmetry_duplicates_and_exhaustion(beam):
    prior = fit_layout([[0] * 4], [0])
    assert optimize_layout(sum, prior, initial=4, rounds=3, beam=beam)["value"] == 4
    with pytest.raises(ValueError):
        optimize_layout(sum, prior)
    with pytest.raises(ValueError):
        optimize_layout(lambda x: np.inf, prior, initial=1, rounds=1)
    with pytest.raises(ValueError):
        optimize_layout(sum, LayoutPrior((1,) * 9, ()), initial=4)
    for x, y in [
        ([[1] * 3], [0]),
        ([[2] * 4], [0]),
        ([[1] * 4], [float("nan")]),
        ([[0] * 4], [0, 1]),
    ]:
        with pytest.raises(ValueError):
            fit_layout(x, y)
