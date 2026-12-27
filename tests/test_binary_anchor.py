import numpy as np
import pytest

from torchising.binary_anchor import optimize_anchor


def test_seed_budget_and_best_measured():
    trace = []

    def objective(x):
        assert x.shape == (12,) and np.isin(x, [0, 1]).all()
        trace.append(tuple(x))
        x.fill(0)
        return sum(trace[-1])

    out = optimize_anchor(objective, 12, seed=4)
    assert len(trace) == len(set(trace)) == out["calls"] == 64
    assert tuple(out["best"]) == max(trace, key=sum)
    assert out["value"] == sum(out["best"])
    first = trace.copy()
    trace.clear()
    assert optimize_anchor(objective, 12, seed=4) == out
    assert trace == first
    rng = np.random.default_rng(np.random.SeedSequence(4).spawn(2)[0])
    draws = {}
    while len(draws) < 24:
        draws[tuple(rng.integers(2, size=12))] = None
    assert trace[:24] == list(draws)


def test_exact_capacity_and_ties():
    trace = []
    out = optimize_anchor(
        lambda x: trace.append(x.tolist()) or -3, 3, initial=4, rounds=1
    )
    assert len(set(map(tuple, trace))) == 8
    assert out == dict(best=trace[0], value=-3.0, calls=8)


def test_reject_bad_arguments():
    for n, kwargs in [(0, {}), (5, {}), (8, dict(initial=False)), (8, dict(rounds=-1))]:
        with pytest.raises(ValueError):
            optimize_anchor(sum, n, **kwargs)
    for y in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="nonfinite"):
            optimize_anchor(lambda x: y, 8)


def test_failed_callback_is_not_retried():
    calls = []

    def fail(x):
        calls.append(tuple(x))
        if len(calls) == 3:
            raise RuntimeError("callback failed")
        return 0

    with pytest.raises(RuntimeError, match="callback failed"):
        optimize_anchor(fail, 8)
    assert len(calls) == 3
    optimize_anchor(fail, 8)
    assert len(calls) == 67 and calls[:3] == calls[3:6]
