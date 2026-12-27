import numpy as np
import pytest

from torchising.binary_periodic import optimize_periodic


def test_measurement_and_determinism():
    trace = []

    def measure(x):
        assert x.shape == (32,) and np.isin(x, [0, 1]).all()
        trace.append(tuple(x))
        x.fill(0)
        return sum(trace[-1])

    out = optimize_periodic(measure, 32, seed=99)
    assert out["calls"] == len(trace) == len(set(trace)) == 64
    assert tuple(out["best"]) == max(trace, key=sum)
    assert out["value"] == sum(out["best"])
    for k in range(1, 7):
        a, b = trace[24 + 2 * (k - 1) : 24 + 2 * k]
        np.testing.assert_array_equal(a, (np.arange(32) // k) % 2)
        np.testing.assert_array_equal(b, 1 - np.array(a))
    reference = trace.copy()
    trace.clear()
    assert optimize_periodic(measure, 32, seed=99) == out
    assert trace == reference


def test_domain_exhaustion_and_earliest_tie():
    rows = []
    out = optimize_periodic(
        lambda z: rows.append(z.tolist()) or -4, 5, initial=4, rounds=7
    )
    assert out == dict(best=rows[0], value=-4.0, calls=32)
    assert len(set(map(tuple, rows))) == 32


def test_invalid_input():
    for n, opts in [(5, {}), (0, {}), (64, dict(initial=True)), (64, dict(rounds=0))]:
        with pytest.raises(ValueError):
            optimize_periodic(sum, n, **opts)
    for bad in (np.inf, -np.inf, np.nan):
        with pytest.raises(ValueError, match="nonfinite"):
            optimize_periodic(lambda _: bad, 16)


def test_failed_run_charges_callbacks_and_retry_starts_over():
    seen = []

    def reward(x):
        seen.append(tuple(x))
        if len(seen) == 3:
            raise RuntimeError("failed evaluation")
        return 1

    with pytest.raises(RuntimeError):
        optimize_periodic(reward, 3, initial=4, rounds=1)
    out = optimize_periodic(reward, 3, initial=4, rounds=1)
    assert out["calls"] == 8 and len(seen) == 11
    assert seen[:3] == seen[3:6]
    assert len(set(seen[3:])) == 8
