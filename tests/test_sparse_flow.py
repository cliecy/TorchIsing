import copy
import json

import numpy as np
import pytest

from torchising.sparse_flow import FlowLimit
from torchising.sparse_flow import solve_sparse_flow as solve
from torchising.sparse_flow import verify_sparse_flow as verify

pytest.importorskip("torchising._flow")


@pytest.mark.parametrize("maximize", [False, True])
def test_brute(maximize):
    rng = np.random.default_rng(718)
    for n in range(1, 11):
        x = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
        for _ in range(15):
            i, j = np.where(np.triu(rng.random((n, n)) < 0.45, 1))
            b = rng.integers(-9, 10, n)
            w = rng.integers(-6, 7, len(i))
            args = {
                "indices": (j, i),
                "values": w,
                "linear": b,
                "offset": -12,
                "maximize": maximize,
            }
            scores = x @ b + (x[:, j] * x[:, i]) @ w - 12
            r = solve(**args)
            r.solver_metadata = json.loads(json.dumps(r.solver_metadata))
            assert verify(r, **args) == (scores.max() if maximize else scores.min())


def test_deep():
    n = 30000
    i = np.arange(n - 1)
    b = np.full(n, -1)
    b[0] = 0
    args = {
        "indices": (i, i + 1),
        "values": np.ones(n - 1),
        "linear": b,
        "maximize": True,
    }
    assert verify(solve(**args), **args) == 0
    with pytest.raises(FlowLimit):
        solve(**args, work=2)


def test_bad_flow(monkeypatch):
    args = {"indices": ([0], [1]), "values": [4], "linear": [-1, -2], "maximize": True}
    r = solve(**args)
    import torchising.sparse_flow as f

    monkeypatch.setattr(f, "_cut", None)
    assert verify(r, **args) == 1
    for row in [[3, 2, 2], [2, 2, 3], [1, 1, 1], [2, 2, 2**65], [2, 2, 2.0], None, []]:
        q = copy.deepcopy(r)
        q.solver_metadata["flows"][0][0] = row
        with pytest.raises(ValueError):
            verify(q, **args)
    for change in [
        {"maximize": False},
        {"offset": 1},
        {"linear": [-2, -1]},
        {"values": [-4]},
        {"indices": ([1], [0])},
    ]:
        with pytest.raises(ValueError):
            verify(r, **(args | change))
    r.best_solution[0] = 0
    with pytest.raises(ValueError):
        verify(r, **args)


def test_branches():
    args = {
        "indices": ([0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3]),
        "values": [-2] * 6,
        "linear": [1] * 7,
        "maximize": True,
    }
    r = solve(**args, max_fixed=1)
    assert verify(r, **args) == 3
    assert list(map(len, r.solver_metadata["flows"])) == [2, 2]
    for opt in [{"max_fixed": 0}, {"time_limit": 0}]:
        with pytest.raises(FlowLimit):
            solve(**args, **opt)
    r.solver_metadata["flows"][1].pop()
    with pytest.raises(ValueError):
        verify(r, **args)
    args = {"indices": ([], []), "values": [], "linear": [0, 3, -7]}
    assert verify(solve(**args), **args) == -7


@pytest.mark.parametrize(
    "change",
    [
        {"indices": ([1], [1])},
        {"indices": ([0, 1], [1, 0]), "values": [1, 2]},
        {"linear": []},
        {"offset": 2**48},
        {"linear": [2**63, 1]},
        {"values": [0.25]},
        {"max_fixed": 16},
        {"time_limit": -1},
        {"linear": [1] * 100001},
    ],
)
def test_invalid(change):
    with pytest.raises(ValueError):
        solve(**({"indices": ([0], [1]), "values": [1], "linear": [0, 1]} | change))


def test_large_field_grid():
    from torchising import solve_sparse
    from torchising.sparse_structure import solve_sparse_structure

    pytest.importorskip("torchising._structure")
    pytest.importorskip("torchising._native")
    x = np.arange(46**2).reshape(46, 46)
    i = np.r_[x[:-1].ravel(), x[:, :-1].ravel()]
    j = np.r_[x[1:].ravel(), x[:, 1:].ravel()]
    args = {
        "indices": (i, j),
        "values": np.full(len(i), -4),
        "linear": np.full(x.size, 3),
    }
    assert not solve_sparse(**args, num_replicas=1, sweeps=1).solver_metadata[
        "parity_certificate"
    ]
    assert not solve_sparse_structure(**args, sweeps=1).solver_metadata["optimal"]
    assert verify(solve(**args), **args) < 0
