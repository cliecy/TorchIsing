"""Independent checks against single-count pair interactions."""

import itertools
from math import fsum

import pytest
import torch

from torchising import recommend as rec
from torchising.low_rank_search import solve_low_rank_search
from torchising.verification import rerank_candidates, verify_candidates


def test_cross_term_and_large_bias():
    kw = dict(V=[[1e9], [1e-9]], linear=[-0.3, -0.3])
    assert verify_candidates([[1, 1]], **kw).item() == pytest.approx(0.4)
    assert rec.solve(**kw).best_energy.item() == -0.3
    for maximize in (False, True):
        q = [[1.0 if maximize else -1.0]]
        result = rec.solve(q, offset=1e17, maximize=maximize)
        assert result.best_solution.item() == 1
        assert result.best_energy.item() == 1e17
    r = rerank_candidates([[0], [1]], Q=[[-1]], mask=[True, True], offset=1e17)
    assert r.indices.tolist() == [1, 0]


@pytest.mark.parametrize("seed", [7, 19])
def test_extreme_scale_enumeration(seed):
    rng = torch.Generator().manual_seed(seed)
    n = 7
    x = torch.tensor(list(itertools.product((0, 1), repeat=n)))
    for power in (0, 9, 40, 120):
        v = torch.randn(n, 3, generator=rng, dtype=torch.double)
        v[0] *= 10.0**power
        v[1:] *= 10.0 ** (-power)
        w = torch.randn(n, generator=rng, dtype=torch.double) * 1e-10
        w[:2] = torch.tensor([-0.3, -0.3 + 1e-13], dtype=torch.double)
        scores = []
        for bits in x:
            ids = bits.nonzero().flatten().tolist()
            scores.append(
                fsum(
                    [float(w[i]) for i in ids]
                    + [float(v[i] @ v[j]) for i, j in itertools.combinations(ids, 2)]
                )
            )
        actual = verify_candidates(x, V=v, linear=w, block=1, chunk=7)
        torch.testing.assert_close(
            actual, torch.tensor(scores, dtype=torch.double), atol=1e-13, rtol=1e-13
        )
        for maximize in (False, True):
            ans = rec.solve(V=v, linear=w, maximize=maximize, offset=-1.25, seed=seed)
            assert (
                abs(
                    ans.best_energy.item() - ((max if maximize else min)(scores) - 1.25)
                )
                < 1e-13
            )


def test_integer_endpoints_and_domain():
    edges = torch.tensor([[0], [255]], dtype=torch.uint8)
    kw = dict(indices=edges, values=[-1.0], linear=[-1.0] * 256)
    assert verify_candidates(torch.ones(1, 256), **kw).item() == -257
    assert rec.solve(**kw).best_energy.item() == -257
    for x in ([[1.00000001]], [[-1e-100]]):
        with pytest.raises(ValueError):
            rec.solve([[1]], strategy=lambda **kwargs: x)
        with pytest.raises(ValueError):
            verify_candidates(x, Q=[[1]])


@pytest.mark.parametrize("n", [10, 512])
def test_no_extensions(monkeypatch, n):
    def unavailable(*args, **kwargs):
        raise ImportError

    monkeypatch.setattr(rec, "SparseElite", unavailable)
    monkeypatch.setattr(rec, "solve_sparse", unavailable)
    i = torch.arange(n)
    args = dict(indices=(i, i.roll(1)), linear=-torch.ones(n), values=-torch.ones(n))
    for budget in ("short", "long"):
        r = rec.solve(**args, budget=budget)
        assert r.best_energy == -2 * n
        assert r.solver_metadata["backend"] == "numpy"


@pytest.mark.parametrize("budget", ["short", "long"])
def test_max_identical(budget):
    n = 512
    w = torch.stack(
        (torch.ones(n), -torch.ones(n), torch.linspace(-900, 1, n))
    ).double()
    for val in (0.0, 1.0, -1.0):
        v = torch.full((3, n, 1), val)
        r = rec.solve(V=v, linear=w, maximize=True, budget=budget)
        assert r.best_solution[0].sum() == n
        t = torch.arange(1, n + 1).double()
        expected = (
            (w.sort(descending=True).values.cumsum(-1) + val**2 * t * (t - 1) / 2)
            .amax(-1)
            .clamp_min(0)
        )
        torch.testing.assert_close(r.best_energy, expected)


def test_original_precision_and_max_effort(monkeypatch):
    opts = dict(
        V=[[1.0], [1.0]], linear=[1.0, -1.00000001], maximize=True, seed=1, device="cpu"
    )
    calls = []
    real = rec.solve_low_rank_active

    def record(*args, **kwargs):
        result = real(*args, **kwargs)
        calls.append(result.solver_metadata["rounds"])
        return result

    monkeypatch.setattr(rec, "solve_low_rank_active", record)
    for budget in ("short", "long"):
        assert (
            rec.solve(**opts, strategy="active", budget=budget).best_energy.item()
            == 1.0
        )
    assert calls[0] < calls[1]
    for strategy in ("auto", "guided"):
        r = solve_low_rank_search(
            [[0.0], [0.0]],
            [-1.00000004, -2.0],
            offset=1e-8,
            device="cpu",
            strategy=strategy,
        )
        assert abs(r.best_energy.item() + 3.00000003) < 1e-14


def test_no_native_large_factor(monkeypatch):
    monkeypatch.setattr(rec, "find_spec", lambda _: None)
    a = torch.randn(8192, 8, generator=torch.Generator().manual_seed(19))
    answer = rec.solve(V=a, linear=torch.zeros(len(a)), device="cpu")
    assert answer.solver_metadata["strategy"] == "active"
    assert answer.solver_metadata["device"] == "cpu"


def test_generated_factor_scores():
    # Exercise the original batch shape without relying on archived GPU runs.
    import numpy as np

    for trial in range(35):
        rng = np.random.default_rng(97040 + trial)
        v = rng.standard_normal((8, 1024, 8)) / np.sqrt(8)
        w = 0.5 * ((v * v).sum(2) - (v * v.sum(1, keepdims=True)).sum(2))
        x = rng.integers(0, 2, (8, 1024), dtype=np.uint8)
        bias = np.arange(8) + 0.25
        v, w = v.astype("f"), w.astype("f")
        a = x[..., None] * v.astype("d")
        expected = bias + (x * w.astype("d")).sum(1) + (
            (a.sum(1) ** 2).sum(1) - (a ** 2).sum((1, 2))
        ) / 2
        actual = verify_candidates(x[:, None], V=v, linear=w, offset=bias)
        np.testing.assert_allclose(actual.numpy().ravel(), expected, atol=1e-8, rtol=0)


@pytest.mark.parametrize("strategy", ["active", "prefix"])
def test_sliced_selector_keeps_every_row(strategy):
    g = torch.Generator().manual_seed(19)
    v = torch.randn(5, 3, 47, dtype=torch.double, generator=g).mT
    w = torch.randn(5, 47, dtype=torch.double, generator=g)
    offset = torch.arange(5, dtype=torch.double) - 3.125
    r = rec.solve(V=v, linear=w, strategy=strategy, offset=offset, device="cpu")
    assert r.solver_metadata["memory_rows"] == 2
    x = r.best_solution.double()
    assert x.shape == w.shape
    q = (v @ v.mT).triu(1)
    actual = torch.einsum("bi,bij,bj->b", x, q, x) + (w * x).sum(-1) + offset
    torch.testing.assert_close(r.best_energy, actual, atol=1e-12, rtol=1e-13)
