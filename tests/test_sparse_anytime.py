from math import fsum

import numpy as np
import pytest
import torch

from torchising.sparse_anytime import SparseAnytime


@pytest.mark.parametrize("maximize", [True, False])
def test_empty(maximize):
    for b in [[], [1e16, 1.0, -1.0]]:
        off = -1e16 if maximize else 7
        with SparseAnytime(([], []), [], linear=b, maximize=maximize, offset=off) as p:
            r = p.step(0)
            assert r.best_solution.shape == (len(b),)
            assert r.best_energy.item() == fsum(
                [off, *[v for v in b if (v > 0) == maximize]]
            )
            assert r.solver_metadata["route"] == "linear"
            for s in (-1, True, 2**63):
                with pytest.raises(ValueError):
                    p.step(s)
        with pytest.raises(RuntimeError):
            p.step(0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"indices": ([0], [0])},
        {"indices": ([2], [0])},
        {"indices": ([0.0], [1])},
        {"linear": [1, 2**53 + 1]},
        {"values": [np.inf]},
        {"offset": np.nan},
        {"values": [1j]},
        {"linear": [[0, 0]]},
        {"maximize": 1},
        {"offset": [1]},
        {"values": []},
    ],
)
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        SparseAnytime(
            **({"indices": ([0], [1]), "linear": [0, 0], "values": [1]} | kwargs)
        )


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("defer", [False, True])
def test_repeated_and_shift(maximize, defer):
    pytest.importorskip("torchising._breakout")
    pytest.importorskip("torchising._native")
    if defer:
        pytest.importorskip("torchising._opening")
    sign = 1 if maximize else -1
    b = np.array([1e16, 1.0, 0.5]) * sign
    w = np.array([1e16, 1.0, -1e16, 0.25]) * sign
    i, j = np.array([0, 1, 0, 2]), np.array([1, 0, 1, 0])
    with SparseAnytime(
        (i, j), w, linear=b, offset=-1e16 * sign, maximize=maximize
    ) as p:
        p._defer = defer
        w[:] = 0
        b[:] = 0
        prev = -np.inf
        for seed in range(7):
            r = p.step(seed)
            x = r.best_solution.tolist()
            y = fsum(
                [-1e16, x[0] * 1e16, x[1], x[2] * 0.5, x[0] * x[1], 0.25 * x[2] * x[0]]
            )
            assert r.best_energy.item() == sign * y and y >= prev
            prev = y
            r.best_solution.zero_()
        assert prev == 2.75


@pytest.mark.parametrize("sorted_edges", [True, False])
def test_large(sorted_edges):
    for name in ["_native", "_opening", "_breakout"]:
        pytest.importorskip("torchising." + name)
    rng = np.random.default_rng(681)
    i, j = np.triu_indices(450, 1)
    w = rng.integers(-9, 10, len(i))
    b = rng.integers(-20, 21, 450)
    if not sorted_edges:
        i, j = j, i
    sequence = []
    for _ in range(2):
        with SparseAnytime((i, j), w, linear=b, maximize=True) as p:
            a = p.step(15)
            assert p._plus is None
            assert 4 * a.best_energy.item() >= 2 * b.sum() + w.sum()
            q = p.step(19)
            ptr = p._plus._graph._ptr
            r = p.step(25)
            assert ptr is p._plus._graph._ptr
            assert a.best_energy <= q.best_energy <= r.best_energy
            for t in (a, q, r):
                x = t.best_solution.numpy()
                assert t.best_energy.item() == b @ x + w @ (x[i] * x[j])
            sequence.append([z.best_solution for z in (a, q, r)])
    assert all(torch.equal(a, z) for a, z in zip(*sequence))
