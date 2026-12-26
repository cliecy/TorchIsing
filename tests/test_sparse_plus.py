"""Conditioned optimality and public anytime contract."""

from importlib.util import find_spec
from itertools import product

import numpy as np
import pytest

from torchising.sparse_elite import SparseElite
from torchising.sparse_plus import SparsePlus, _forest

pytestmark = pytest.mark.skipif(
    not find_spec("torchising._breakout") or not find_spec("torchising._native"),
    reason="requires native CPU builds",
)


@pytest.mark.parametrize("maximize", [True, False])
def test_conditional_forest(maximize):
    i = np.array([0, 1, 2, 3, 3, 4, 5])
    j = np.array([1, 2, 0, 1, 4, 5, 0])
    w = np.array([-4, 1, 3, 7, -2, -6, 1.5])
    b = np.array([-2, 0.5, 1, -2, 3, -4])
    bits = np.array(list(product([0, 1], repeat=6)), np.uint8)
    values = (bits @ b + (bits[:, i] * bits[:, j]) @ w) * (1 if maximize else -1)
    with SparseElite((i, j), w, linear=b, maximize=maximize) as graph:
        for seed, mask in enumerate(bits):
            for x in bits:
                y = x.copy()
                selected = mask.copy()
                count, flips = _forest(graph, y, seed, 1, selected)
                assert count == selected.sum() and flips == np.sum(y != x)
                assert (selected <= mask).all()
                frozen = selected == 0
                assert (x[frozen] == y[frozen]).all()
                feasible = (bits[:, frozen] == x[frozen]).all(axis=1)
                assert values[(bits == y).all(axis=1)][0] == max(values[feasible])


@pytest.mark.parametrize("maximize", [True, False])
def test_steps(maximize):
    g = np.random.default_rng(26)
    i, j = np.triu_indices(27, 1)
    w = g.normal(size=len(i))
    b = g.normal(size=27)
    saved = b.copy()
    with SparsePlus((i, j), w, linear=b, maximize=maximize, offset=1.25) as solver:
        b[:] = 0
        scores = []
        routes = set()
        for seed in range(45):
            result = solver.step(seed)
            x = result.best_solution.numpy()
            y = saved @ x + w @ (x[i] * x[j]) + 1.25
            assert y == pytest.approx(result.best_energy.item(), abs=1e-10, rel=0)
            scores.append(y)
            routes.add(result.solver_metadata["route"])
            x[:] = 0
        assert (np.diff(scores) * (1 if maximize else -1) >= 0).all()
        assert routes == {"quick", "elite", "hybrid"}
    with pytest.raises(RuntimeError):
        solver.step(42)


def test_checked_input():
    with pytest.raises(ValueError):
        SparsePlus(([0, 1], [1, 0]), [1, 2], linear=[0, 0])
    with pytest.raises(ValueError):
        SparsePlus(([0], [2]), [1], linear=[0, 0])
    with pytest.raises(ValueError):
        SparsePlus(([], []), [], linear=[np.nan])
    with SparsePlus(([], []), [], linear=[-1]) as g:
        assert all(g.step(k).best_energy.item() == -1 for k in range(5))
