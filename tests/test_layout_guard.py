"""Exercise both branches with independent synthetic functions."""

from dataclasses import replace

import numpy as np
import pytest

from torchising.layout_guard import fit_guarded_layout, optimize_guarded_layout, train_guarded_layout


def task():
    xy = np.indices((4, 4)).reshape(2, -1).T
    kernel = np.exp(-((xy[:, None] - xy) ** 2).sum(2) / 2)

    def score(x):
        return (1 - np.exp(-x @ kernel)).sum() - x.sum() * 0.75

    masks = np.random.default_rng(52).integers(2, size=(384, 16))
    return fit_guarded_layout(masks, [score(row) for row in masks]), score


@pytest.mark.parametrize("sign", [1, -1])
def test_budget_batch_and_gate(sign):
    prior, fn = task()

    def trial(change=None):
        trace = {}

        def score(x):
            k = tuple(x)
            assert k not in trace
            trace[k] = sign * fn(x) + (100 if len(trace) == change else 0)
            x[:] = 0
            return trace[k]

        r = optimize_guarded_layout(score, prior, seed=3)
        assert r["transfer"] == (sign > 0)
        assert trace[tuple(r["best"])] == r["value"] == max(trace.values())
        assert len(trace) == r["calls"] == 64
        return list(trace)

    baseline = trial()
    assert baseline == trial()
    for i in range(24, 64, 4):
        assert trial(i)[: i + 4] == baseline[: i + 4]


def test_invalid_and_exhaustion():
    p = fit_guarded_layout([[0] * 4], [0])
    r = optimize_guarded_layout(lambda x: 0, p, initial=8, rounds=2)
    assert r["calls"] == 16 and not r["transfer"]
    with pytest.raises(ValueError):
        optimize_guarded_layout(sum, p)
    with pytest.raises(ValueError):
        optimize_guarded_layout(sum, replace(p, shape=(0.0,)), initial=7, rounds=1)
    with pytest.raises(ValueError):
        optimize_guarded_layout(lambda x: np.nan, p, initial=6, rounds=2)
    with pytest.raises(ValueError):
        fit_guarded_layout([[1] * 5], [2])


def test_source_calls_and_constant():
    seen = []

    def f(x):
        seen.append(tuple(x))
        return x.sum()

    p, n = train_guarded_layout([f, f], 3, random_masks=4)
    assert n == len(seen) == 2 * len(set(seen))
    result = optimize_guarded_layout(lambda z: 1.0, p)
    assert not result["transfer"]
