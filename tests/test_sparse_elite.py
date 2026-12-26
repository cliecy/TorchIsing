"""Audit exact component maximization separately from stochastic exploration."""

import ctypes as C
from copy import copy
from importlib.util import find_spec
from itertools import product

import numpy as np
import pytest

from torchising.sparse_elite import SparseElite, _lib

pytestmark = pytest.mark.skipif(
    not find_spec("torchising._breakout"), reason="requires C++ extension"
)


@pytest.mark.parametrize("fields", [False, True])
def test_all_parent_pairs(fields):
    # A signed 5-cycle with disconnected disagreements. Enumerate every
    # possible inherited component independently for every pair of parents.
    i = np.arange(5)
    j = (i + 1) % 5
    w = np.asarray([-2.0, 4.0, -8.0, 6.0, 2.0])
    b = -0.5 * (w + np.roll(w, 1))
    if fields:
        b[0] += 0.25

    def value(x):
        return float(x @ b + w @ (x[i] * x[j]))

    bits = np.array(list(product([0, 1], repeat=5)), dtype=np.uint8)
    scores = bits @ b + (bits[:, i] * bits[:, j]) @ w
    audit = _lib().elite_audit
    audit.argtypes = [C.c_void_p] * 6
    with SparseElite((i, j), w, linear=b, maximize=True) as graph:
        for a, other in product(bits, repeat=2):
            child = np.empty(5, np.uint8)
            gain = np.empty(5, float)
            y = C.c_double()
            assert (
                audit(
                    graph._ptr,
                    a.ctypes.data,
                    other.ctypes.data,
                    child.ctypes.data,
                    gain.ctypes.data,
                    C.byref(y),
                )
                == 0
            )
            d = a != other
            if not fields and d.sum() > 2:
                d = ~d
            shared = np.all(bits[:, ~d] == a[~d], axis=1)
            internal = d[i] & d[j]
            changed = bits != a
            consistent = np.all(
                changed[:, i[internal]] == changed[:, j[internal]], axis=1
            )
            feasible = consistent & shared
            assert ((bits[feasible] == child).all(axis=1)).any()
            assert y.value == value(child) == scores[feasible].max()
            assert y.value >= max(value(a), value(other))
            for k in range(5):
                child[k] ^= 1
                assert gain[k] == value(child) - y.value
                child[k] ^= 1


@pytest.mark.parametrize("maximize", [True, False])
@pytest.mark.parametrize("mode", ["restart", "merge", "elite"])
def test_persistent_graph(maximize, mode):
    rng = np.random.default_rng(29)
    n = 90
    i, j = np.triu_indices(n, 1)
    keep = rng.random(len(i)) < 0.08
    i, j = i[keep], j[keep]
    v, b = rng.normal(size=len(i)), rng.normal(size=n)

    def run():
        result = []
        with SparseElite((i, j), v, linear=b, offset=-0.125, maximize=maximize) as g:
            for seed in range(12):
                out = g.step(seed, mode=mode, sweeps=12)
                x = out.best_solution.numpy()
                assert ((x == 0) | (x == 1)).all()
                score = x @ b + v @ (x[i] * x[j]) - 0.125
                assert out.best_energy.item() == pytest.approx(score, abs=1e-10, rel=0)
                assert 1 <= out.solver_metadata["pool"] <= 4
                assert out.preprocessing_time == 0
                result.append(out.best_energy.item())
                x[:] = 0  # returned storage cannot change pool contents
        assert np.all(np.diff(result) * (1 if maximize else -1) >= 0)
        return result

    assert run() == run()


def test_lifetime_and_boundaries():
    linear = np.array([1.0, -3.0, 4.0])
    with SparseElite(([], []), [], linear=linear) as g:
        linear[:] = 0
        assert g.step(-1).best_energy.item() == -3
        with pytest.raises(TypeError):
            copy(g)
        with pytest.raises(ValueError):
            g.step(1, sweeps=0)
        with pytest.raises(ValueError):
            g.step(1, mode="unknown")
    g.close()
    with pytest.raises(RuntimeError):
        g.step(4)
    with SparseElite(([], []), [], linear=[0]) as g:
        assert g.step(2**65).best_energy.item() == 0


@pytest.mark.parametrize(
    "ij,w,b",
    [
        (([0, 1], [1, 0]), [2, 2], [1, 1]),
        (([1, 1], [0, 0]), [1, -1], [0, 1]),
        (([0], [0]), [1], [1]),
        (([0], [2]), [1], [1, 0]),
        (([0.1], [1]), [1], [1, 0]),
        (([0], [1]), [1j], [1, 1]),
        (([0], [1]), [np.inf], [1, 1]),
        (([], []), [], [np.nan]),
        (([], []), [], []),
    ],
)
def test_rejected(ij, w, b):
    with pytest.raises(ValueError):
        SparseElite(ij, w, linear=b)
