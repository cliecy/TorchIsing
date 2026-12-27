from dataclasses import replace

import numpy as np
import pytest

from torchising.layout_compact import (
    fit_compact_layout,
    optimize_compact_layout,
    source_designs,
)


def fixture():
    x = source_designs(4, 128)
    pos = np.indices((4, 4)).reshape(2, -1).T
    w = np.exp(-((pos[:, None] - pos) ** 2).sum(2) / 2)

    def reward(z):
        return (1 - np.exp(-z @ w)).sum() - 0.5 * z.sum()

    return fit_compact_layout(x, [reward(z) for z in x]), reward


@pytest.mark.parametrize(
    "sign,aligned,transfer", [(1, False, True), (-1, False, False), (-1, True, True)]
)
def test_gate_history_and_blind_batch(sign, aligned, transfer):
    p, f = fixture()

    def run(change):
        seen = {}

        def fn(x):
            key = tuple(x)
            assert key not in seen
            seen[key] = sign * f(x) + (10 if len(seen) == change else 0)
            x[:] = 0
            return seen[key]

        r = optimize_compact_layout(fn, p, aligned=aligned)
        assert r["transfer"] == transfer
        assert r["calls"] == len(seen) == 64
        assert seen[tuple(r["best"])] == max(seen.values()) == r["value"]
        return list(seen)

    baseline = run(None)
    assert baseline == run(None)
    for k in (24, 32, 56, 60):
        assert run(k)[: k + 4] == baseline[: k + 4]


def test_source_and_limits():
    designs = source_designs(3, 120)
    assert len(set(map(tuple, designs))) == 120
    assert np.array_equal(source_designs(3, 40), designs[:40])
    p = fit_compact_layout(designs, np.zeros((120, 2)))
    assert not optimize_compact_layout(sum, p)["transfer"]
    with pytest.raises(ValueError):
        source_designs(3, 513)
    with pytest.raises(ValueError):
        fit_compact_layout(designs, np.zeros((120, 0)))
    with pytest.raises(ValueError):
        optimize_compact_layout(sum, replace(p, coefficients=(1.0,)))
    with pytest.raises(ValueError):
        optimize_compact_layout(sum, p, initial=512)
    with pytest.raises(ValueError):
        optimize_compact_layout(lambda x: np.inf, p)
