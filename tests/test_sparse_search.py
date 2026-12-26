from importlib.util import find_spec

import numpy as np
import pytest

from torchising.sparse_search import solve_sparse_search as solve

pytestmark = pytest.mark.skipif(
    not find_spec("torchising._breakout"), reason="requires C++ extension"
)


@pytest.mark.parametrize("maximize", [True, False])
@pytest.mark.parametrize("scale", [1.0, 0.13, 1000.0])
@pytest.mark.parametrize("tenure", [0, 4])
def test_trace(maximize, scale, tenure):
    g = np.random.default_rng(892)
    i, j = np.triu_indices(14, 1)
    w = g.integers(-4, 5, len(i)) * scale
    b = g.integers(-8, 8, 14) * scale
    r = solve(
        (i, j),
        w,
        linear=b,
        maximize=maximize,
        offset=11,
        moves=2000,
        trace=True,
        tenure=tenure,
    )
    sign = 1 if maximize else -1

    def direct(x):
        return sign * (x @ b + w @ (x[i] * x[j]))

    x = r.solver_metadata["initial"].astype(int)
    best = direct(x)
    for k, gain, pre in r.solver_metadata["trace"]:
        assert pre == pytest.approx(direct(x), abs=1e-9)
        x[int(k)] ^= 1
        assert gain == pytest.approx(direct(x) - pre, abs=1e-9)
        best = max(best, direct(x))
    assert direct(r.best_solution.numpy()) == pytest.approx(best)
    assert r.best_energy.item() == pytest.approx(11 + sign * best)


@pytest.mark.parametrize(
    "ij,w",
    [
        (([0], [0]), [1]),
        (([0, 1], [1, 0]), [1, 1]),
        (([-1], [0]), [1]),
        (([0], [2]), [1]),
        (([0], [1]), [np.nan]),
        (([0.5], [1]), [1]),
        (([1], []), []),
    ],
)
def test_invalid(ij, w):
    with pytest.raises(ValueError):
        solve(ij, w, linear=[0, 0])


def test_single():
    assert solve(([], []), [], linear=[-1.5]).best_energy.item() == -1.5
    for kw in ({"time_limit": 0}, {"tenure": 1}, {"moves": -1}, {"offset": np.inf}):
        with pytest.raises(ValueError):
            solve(([], []), [], linear=[1], **kw)


def test_all_signed_cuts():
    # Direct XOR scoring, including complementary solutions and frustration.
    from itertools import product

    i, j = np.triu_indices(4, 1)
    for weights in product((-1, 1), repeat=len(i)):
        w = np.asarray(weights)
        b = np.bincount(i, w, minlength=4) + np.bincount(j, w, minlength=4)

        def cut(x, w=w):
            return w[x[i] != x[j]].sum()

        out = solve(
            (i, j),
            -2 * w,
            linear=b,
            maximize=True,
            warm_sweeps=16,
            moves=120,
            trace=True,
            linear_cooling=True,
        )
        meta = out.solver_metadata
        assert len(meta["trace"]) == out.accepted_moves
        x = meta["initial"].astype(int)
        for k, gain, before in meta["trace"]:
            assert before == cut(x)
            x[int(k)] ^= 1
            assert cut(x) == before + gain
        assert out.best_energy.item() == cut(out.best_solution.numpy())
        assert out.best_energy.item() == max(
            cut(np.asarray(x)) for x in product((0, 1), repeat=4)
        )


def test_tabu_and_relink():
    i = np.arange(48)
    j = (i + 1) % len(i)
    w = np.where(i % 3, 2, -1)
    b = np.where(i % 4, -2, 1)
    flags = {"moves": 3000, "warm_sweeps": 0, "seed": 97, "trace": True}
    out = solve((i, j), w, linear=b, **flags)
    meta = out.solver_metadata
    for key in ("path_moves", "clusters", "kicks", "restarts"):
        assert meta[key] > 0
    r = solve((i, j), w, linear=b, **flags)
    np.testing.assert_array_equal(r.solver_metadata["trace"], meta["trace"])
    # Neutral moves cannot trigger aspiration.
    zeros = solve(
        ([], []),
        [],
        linear=np.zeros(16),
        warm_sweeps=0,
        moves=100,
        trace=True,
        tenure=7,
        perturb="off",
        clusters=False,
        restarts=False,
        relink=False,
    )
    flips = zeros.solver_metadata["trace"][:, 0]
    for k in range(len(flips) - 7):
        assert len(set(flips[k : k + 8])) == 8


def test_timeout():
    r = solve(([], []), [], linear=np.ones(128), moves=10000000, time_limit=1e-10)
    assert r.accepted_moves == 0
    assert r.best_energy.item() == r.best_solution.sum().item()


@pytest.mark.parametrize(
    "args",
    [
        {"warm_sweeps": -1},
        {"perturb": "wrong"},
        {"tenure": -1},
        {"time_limit": np.nan},
        {"moves": 2**31},
        {"warm_sweeps": 2**31},
    ],
)
def test_invalid_options(args):
    with pytest.raises(ValueError):
        solve(([], []), [], linear=[-1], **args)


@pytest.mark.parametrize("maximize", [True, False])
def test_initial_and_guard(maximize):
    from torchising.sparse import solve_sparse
    from torchising.sparse_search import solve_sparse_guarded

    i = np.arange(99)
    j = (i + 1) % 99
    v = np.full(99, -2.0)
    linear = np.full(99, 2.0)
    init = (i % 2).astype(np.uint8)
    kw = {"linear": linear, "seed": 10, "maximize": maximize, "offset": 0.25}
    out = solve((i, j), v, initial=init, trace=True, warm_sweeps=0, **kw)
    np.testing.assert_array_equal(out.solver_metadata["initial"], init)
    for bad in ([-1] * 99, [1] * 98, [2] * 99):
        with pytest.raises(ValueError):
            solve((i, j), v, initial=bad, **kw)
    res = solve_sparse_guarded((i, j), v, time_limit=1.0, **kw)
    old = solve_sparse((i, j), v, num_replicas=8, sweeps=40, **kw)
    assert (res.best_energy.item() - old.best_energy.item()) * (
        1 if maximize else -1
    ) >= 0
    assert res.solver_metadata["policy"] == "hybrid"
    x = res.best_solution.numpy()
    assert res.best_energy.item() == np.count_nonzero(x[i] != x[j]) + 0.25
    ii, jj = np.triu_indices(10, 1)
    res = solve_sparse_guarded(
        (ii, jj), np.ones(len(ii)), time_limit=1.0, linear=np.zeros(10)
    )
    assert res.solver_metadata["policy"] == "search"
    assert res.best_energy.item() == 0
