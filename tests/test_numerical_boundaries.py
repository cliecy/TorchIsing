"""Regression checks using independent, directly enumerated objectives."""

from fractions import Fraction
from itertools import combinations, product, permutations

import pytest
import torch

from torchising.low_rank_active import solve_low_rank_active
from torchising.low_rank_search import solve_low_rank_search
from torchising.recommend import solve
from torchising.verification import verify_candidates, rerank_candidates

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fn", [solve_low_rank_active, solve_low_rank_search])
@pytest.mark.parametrize("bad", [1.00000001, -1e-100, float("nan"), float("inf"), 1j])
def test_invalid_before_cast(fn, bad, device):
    for start in (
        [bad, 0.0],
        torch.tensor(
            [bad, 0.0],
            dtype=torch.cdouble if isinstance(bad, complex) else torch.double,
        ),
    ):
        with pytest.raises(ValueError):
            fn([[0.0], [0.0]], [1.0, 1.0], device=device, warm_start=start)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("maximize", [False, True])
def test_permutation(device, maximize):
    w = [-0.3, -0.3]
    x = torch.tensor(list(product((0, 1), repeat=2)), device=device)
    for row in permutations((1e16, 1.0, -1e16)):
        v = [row, [1.0] * 3]
        r = rerank_candidates(x, V=v, linear=w, maximize=maximize, block=1)
        assert r.best_energy.item() == (0.4 if maximize else -0.3)
        a = solve(V=v, linear=w, maximize=maximize)
        assert a.best_energy.item() == r.best_energy.item()
        assert a.best_solution.sum() == (2 if maximize else 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("maximize", [True, False])
def test_trace(device, maximize):
    h = [1.0 if maximize else -1.0]
    for strategy in ("auto", "baseline"):
        a = solve(
            J=[[1e17]], linear=h, maximize=maximize, strategy=strategy, device=device
        )
        assert a.best_solution.item() == 1 and a.best_energy.item() == 1e17
    x = torch.tensor([[-1], [1]], device=device)
    assert (
        rerank_candidates(
            x, J=[[1e17]], linear=h, maximize=maximize
        ).best_solution.item()
        == 1
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("distribution", ["uniform", "normal", "signed"])
def test_independent_extreme_oracle(device, distribution):
    g = torch.Generator().manual_seed(942)
    n = 5
    bits = list(product((0, 1), repeat=n))
    x = torch.tensor(bits, device=device)
    for exponent in (26, 53, 150, 450):
        a = torch.randn(n, 2, generator=g, dtype=torch.double)
        if distribution == "uniform":
            a.uniform_(-1, 1, generator=g)
        elif distribution == "signed":
            a = a.sign()
        # Products in columns zero and two cancel exactly for pairs with row zero.
        a[0, 0] *= 2.0**exponent
        v = torch.stack([a[:, 0], a[:, 1], a[:, 0]], 1)
        v[0, 2].neg_()
        w = torch.randn(n, generator=g, dtype=torch.double)
        oracle = []
        for b in bits:
            ids = [i for i, t in enumerate(b) if t]
            value = sum(Fraction(float(w[i])) for i in ids)
            for i, j in combinations(ids, 2):
                value += sum(
                    Fraction(float(v[i, k])) * Fraction(float(v[j, k]))
                    for k in range(3)
                )
            oracle.append(float(value))
        assert verify_candidates(x, V=v, linear=w).tolist() == oracle
        j = torch.randn(n, n, generator=g, dtype=torch.double)
        j.diagonal().fill_(2.0**exponent)
        s = 2 * x - 1
        reference = [
            sum(
                float(j[i, k]) * z[i] * z[k]
                for i in range(n)
                for k in range(n)
                if k != i
            )
            + sum(float(w[i]) * z[i] for i in range(n))
            for z in s.tolist()
        ]
        for maximize in (False, True):
            rank = rerank_candidates(s, J=j, linear=w, maximize=maximize)
            assert rank.indices[0].item() == reference.index(
                (max if maximize else min)(reference)
            )


def test_unrepresentable_energy_fails():
    for scale in (1e200, 1e-200):
        with pytest.raises(ValueError):
            verify_candidates([[1, 1]], V=[[scale], [scale]])
