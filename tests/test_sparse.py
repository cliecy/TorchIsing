import itertools
from importlib.util import find_spec
import numpy as np
import torch
import pytest
import torchising as ti

pytestmark = pytest.mark.skipif(
    not find_spec("torchising._native"), reason="requires C extension"
)


@pytest.mark.parametrize("mode", ["single", "pairs", "shuffle"])
@pytest.mark.parametrize("maximize", [True, False])
def test_sparse_reference(mode, maximize):
    g = np.random.default_rng(94)
    for n in (1, 3, 6, 10):
        b = g.integers(-6, 7, n).astype(float)
        i, j = np.triu_indices(n, 1)
        v = g.integers(-5, 6, len(i)).astype(float)

        def score(x):
            return x @ b + (x[:, i] * x[:, j]) @ v + 0.25

        exact = score(np.array(list(itertools.product([0.0, 1.0], repeat=n))))

        def solve():
            return ti.solve_sparse(
                (i, j),
                v,
                linear=b,
                offset=0.25,
                num_replicas=64,
                seed=13,
                mode=mode,
                maximize=maximize,
            )

        out = solve()
        assert out.best_energy.item() == (max(exact) if maximize else min(exact))
        np.testing.assert_array_equal(
            out.energies.numpy(), score(out.solutions.numpy().astype(float))
        )
        assert torch.equal(out.solutions, solve().solutions)
        assert out.accepted_moves <= out.attempted_moves
        assert out.attempted_moves == 64 * (
            80 * n + (0 if mode == "single" else 3 * len(i))
        )


def test_sparse_pair_escape():
    # States 00 and 11 are local maxima, with 11 strictly better.
    r = ti.solve_sparse(
        ([0], [1]),
        [5],
        linear=[-2, -2],
        maximize=True,
        seed=8,
        num_replicas=256,
        sweeps=3,
    )
    assert r.solver_metadata["pair_moves"] > 0
    assert (r.energies == 1).all()


@pytest.mark.parametrize(
    "edges,v",
    [
        (([0], [0]), [1]),
        (([-1], [0]), [1]),
        (([0], [2]), [2]),
        (([0, 1], [1, 0]), [1, 2]),
        (([0.1], [1]), [1]),
        (([0], [1]), [float("nan")]),
        (([0], [1]), [1, 2]),
        (([0], [2**40]), [1]),
    ],
)
def test_reject_invalid_edges(edges, v):
    with pytest.raises(ValueError):
        ti.solve_sparse(edges, v, linear=[1, 2])


def test_sparse_graph():
    # One million variables, one edge, no dense allocation.
    n = 1_000_000
    r = ti.solve_sparse(
        ([1], [n - 1]),
        [5.0],
        linear=np.full(n, -1.0),
        sweeps=3,
        num_replicas=1,
        maximize=True,
    )
    assert r.best_energy.item() == 3


@pytest.mark.parametrize(
    "dev",
    ["cpu"]
    + (["mps"] if torch.backends.mps.is_available() else [])
    + (["cuda"] if torch.cuda.is_available() else []),
)
@pytest.mark.parametrize("maximize", [False, True])
def test_colored(dev, maximize):
    n = 15
    i = np.arange(n)
    j = (i + 1) % n
    v = np.arange(n) % 5 - 2
    b = np.arange(n) % 3 - 1

    def run(device):
        return ti.solve_sparse(
            (i, j),
            v,
            linear=b,
            seed=7,
            device=device,
            mode="colored",
            maximize=maximize,
            offset=4,
            sweeps=15,
        )

    out = run(dev)
    x = out.solutions.cpu().double().numpy()
    np.testing.assert_array_equal(
        out.energies.cpu().numpy(), x @ b + (x[:, i] * x[:, j]) @ v + 4
    )
    assert out.solver_metadata["colors"] == 3
    assert out.attempted_moves == 15 * 8 * n
    assert out.best_energy.item() == run("cpu").best_energy.item()


@pytest.mark.parametrize("maximize", [True, False])
def test_parity_certificate(maximize):
    # Two independent paths, one signed. A cycle of incompatible bonds must fail.
    for triangle in (False, True):
        i = [0, 1, 3] + ([0] if triangle else [])
        j = [1, 2, 4] + ([2] if triangle else [])
        w = np.array([1, 1, -2] + ([1] if triangle else []))
        b = np.bincount(i, w, minlength=5) + np.bincount(j, w, minlength=5)
        r = ti.solve_sparse((i, j), -2 * w, linear=b, mode="hybrid", maximize=maximize)
        assert r.solver_metadata["parity_certificate"] == (not (triangle and maximize))
        states = np.array(list(itertools.product([0, 1], repeat=5)))
        e = (states[:, i] != states[:, j]) @ w
        assert r.best_energy.item() == (e.max() if maximize else e.min())
        if r.solver_metadata["parity_certificate"]:
            assert r.attempted_moves == 0


def test_tabu_keeps_incumbent():
    g = np.random.default_rng(46)
    i, j = np.triu_indices(48, 1)
    b = g.normal(size=48)
    w = g.normal(size=len(i))
    a, r = [
        ti.solve_sparse((i, j), w, linear=b, seed=42, mode=m, sweeps=80)
        for m in ("shuffle", "hybrid")
    ]
    assert r.best_energy <= a.best_energy
    assert r.solver_metadata["tabu_moves"] == 48
    x = r.solutions.numpy().astype(float)
    np.testing.assert_allclose(x @ b + (x[:, i] * x[:, j]) @ w, r.energies)
