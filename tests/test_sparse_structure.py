import itertools

import numpy as np
import pytest

from torchising.sparse_structure import (
    SparseStructure,
    verify_structure,
)
from torchising.sparse_structure import solve_sparse_structure as solve

pytest.importorskip("torchising._structure")


@pytest.mark.parametrize("maximize", [True, False])
def test_oracle(maximize):
    rng = np.random.default_rng(937)
    for n in range(1, 11):
        for trial in range(8):
            i, j = np.where(np.triu(rng.random((n, n)) < trial / 8, 1))
            b = rng.integers(-12, 13, n)
            w = rng.integers(-10, 11, len(i))
            args = {
                "indices": (j, i),
                "values": w,
                "linear": b,
                "offset": -13,
                "maximize": maximize,
            }
            x = np.array(list(itertools.product([0, 1], repeat=n)))
            scores = x @ b + (x[:, i] * x[:, j]) @ w - 13
            best = int(scores.max() if maximize else scores.min())
            r = solve(**args)
            assert verify_structure(r, **args) == best
            h = solve(**args, width=-1)
            y = h.best_solution.numpy()
            assert h.best_energy.item() == int(y @ b + (y[i] * y[j]) @ w) - 13
            assert h.solver_metadata["lower"] <= best <= h.solver_metadata["upper"]
            assert not h.solver_metadata["optimal"]
            assert (y == solve(**args, width=-1).best_solution.numpy()).all()


def test_limits():
    a = {"indices": ([0], [1]), "values": [-8], "linear": [0, 0, 0]}
    for opt in [{"width": 0}, {"time_limit": 0}]:
        r = solve(**a, **opt)
        assert not r.solver_metadata["optimal"]
        with pytest.raises(ValueError):
            verify_structure(r, **a)
    assert solve(**a, time_limit=0).solver_metadata["timed_out"]
    r = solve(**a)
    r.best_solution[0] = 0
    with pytest.raises(ValueError):
        verify_structure(r, **a)
    r.solver_metadata["order"] = [1] * 3
    with pytest.raises(ValueError):
        verify_structure(r, **a)
    with SparseStructure(**a) as p:
        a["values"][0] = 99
        p.step(1).best_solution.zero_()
        assert p.step(2, time_limit=0).best_energy == -8
    with pytest.raises(RuntimeError):
        p.step(3)
    for n in [1, 200, 2049]:
        r = solve(([], []), [], linear=[0] * n)
        assert r.solver_metadata["optimal"] == (n <= 2048)
        assert not r.best_energy


@pytest.mark.parametrize(
    "change",
    [
        {"indices": ([0], [0])},
        {"indices": ([1], [2])},
        {"indices": ([1.0], [0])},
        {"indices": ([-1], [0])},
        {"indices": ([0, 1], [1, 0]), "values": [1, 1]},
        {"values": [2**48]},
        {"values": [float("nan")]},
        {"values": [1j]},
        {"linear": []},
        {"linear": [0] * 200001},
        {"linear": [np.iinfo(np.int64).min, 0]},
        {"linear": [[1], [2]]},
        {"values": [0.01]},
        {"offset": float("inf")},
        {"width": 15},
        {"sweeps": 0},
        {"seed": -1},
        {"time_limit": float("nan")},
        {"sweeps": 2**31},
    ],
)
def test_invalid(change):
    with pytest.raises((ValueError, TypeError)):
        solve(**({"indices": ([0], [1]), "values": [1], "linear": [0, 1]} | change))


def test_components():
    i, j = np.triu_indices(14, 1)
    r = solve((i, j), [1] * len(i), linear=[-3] * 14, width=14)
    assert r.solver_metadata["optimal"]
    a = {
        "indices": (np.r_[i, i + 14], np.r_[j, j + 14]),
        "values": [1] * (len(i) * 2),
        "linear": [-3] * 28,
        "width": 14,
    }
    assert not solve(**a).solver_metadata["optimal"]
    a = {
        "indices": ([0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3]),
        "values": [-5, 1, 2, 1, 3, -8],
        "linear": [0] * 7,
    }
    assert verify_structure(solve(**a), **a) == -13


@pytest.mark.parametrize("sign", [-1, 1])
def test_replay_integrity(sign):
    from copy import deepcopy

    args = dict(
        indices=([0], [1]),
        values=[sign],
        linear=[sign * (2**46), 0, 0],
        offset=-sign * (2**46),
        maximize=sign > 0,
    )
    out = solve(**args)
    assert verify_structure(out, **args) == sign
    for key in ("width", "entries", "lower", "upper"):
        bad = deepcopy(out)
        bad.solver_metadata[key] += 1
        with pytest.raises(ValueError):
            verify_structure(bad, **args)
    bad = deepcopy(out)
    bad.energies = bad.energies + 1
    with pytest.raises(ValueError):
        verify_structure(bad, **args)
    for change in (dict(offset=np.uint64(2**64 - 1)), dict(linear=[2**47, 2**47, 0])):
        with pytest.raises(ValueError):
            solve(**(args | change))
