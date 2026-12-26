import pytest
import torch

from torchising.verification import verify_candidates


@pytest.mark.parametrize(
    "dtype",
    [
        torch.bool,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.float64,
    ],
)
def test_integer_domain_and_workspace(dtype):
    bits = torch.ones(1001, 100, dtype=torch.uint8)
    v = torch.ones(100, 80, dtype=dtype)
    assert (verify_candidates(bits, V=v) == 396000).all()


@pytest.mark.parametrize(
    "dtype", [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8]
)
def test_integer_extrema(dtype):
    lo, hi = torch.iinfo(dtype).min, torch.iinfo(dtype).max
    v = torch.tensor([[lo, hi], [hi, hi]], dtype=dtype)
    assert verify_candidates([[1, 1]], V=v).item() == float((lo + hi) * hi)


@pytest.mark.parametrize("maximize", [True, False])
def test_gap_and_direction(maximize):
    from torchising.recommend import solve
    from torchising.low_rank_active import _scores
    from torchising.verification import rerank_candidates
    from fractions import Fraction
    import random

    rng = random.Random(3498)
    bits = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.double)
    for power in [19] + [rng.randint(12, 21) for _ in range(20)]:
        a = 2.0**power
        d = 2.0 ** rng.randint(-31, -16)
        v = torch.tensor([[a, 1, -a], [a, 1 + d, a]], dtype=torch.double)
        v = v[:, rng.sample(range(3), 3)]
        w = torch.tensor(
            [-0.5, -0.5 - d / 2] if maximize else [-1 - d / 2] * 2, dtype=torch.double
        )
        ref = sum(Fraction(x) * Fraction(y) for x, y in zip(*v.tolist())) + sum(
            map(Fraction, w.tolist())
        )
        assert verify_candidates(bits[-1:], V=v, linear=w).item() == float(ref)
        assert _scores(v[None], w[None], bits[None])[0, -1].item() == float(ref)
        for x in (bits, bits.flip(0)):
            r = rerank_candidates(x, V=v, linear=w, maximize=maximize)
            assert r.best_solution.sum() == (2 if maximize else 1)
        assert solve(
            V=v, linear=w, maximize=maximize, device="cpu"
        ).best_solution.sum() == (2 if maximize else 1)


def test_unrepresentable_gap():
    with pytest.raises(ValueError, match="indistinguishable"):
        verify_candidates([[1, 0], [1, 1]], V=[[1.0], [2.0**-60]], linear=[1.0, 0.0])


@pytest.mark.parametrize("dtype", [torch.bool, torch.int8, torch.uint8, torch.int16])
def test_public_integer_paths(dtype):
    from torchising.low_rank_active import solve_low_rank_active
    from torchising.low_rank_search import solve_low_rank_search
    from torchising.recommend import solve

    v = torch.ones(5, 3, dtype=dtype)
    w = torch.ones(5, dtype=dtype)
    q = torch.ones(5, 5, dtype=dtype)
    for fn in (solve_low_rank_active, solve_low_rank_search):
        assert (
            fn(v, w, maximize=True, warm_start=w, device="cpu").best_energy.item() == 35
        )
    assert solve(V=v, linear=w, maximize=True, device="cpu").best_energy.item() == 35
    assert solve(Q=q, maximize=True, device="cpu").best_energy.item() == 25


def test_linear_extrema():
    v = torch.zeros(2, 1, dtype=torch.int64)
    i = torch.iinfo(torch.int64)
    w = torch.tensor([i.min, i.max])
    assert verify_candidates([[1, 1]], V=v, linear=w).item() == -1


@pytest.mark.parametrize("kind", ["numpy", "torch", "python"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_mixed_scalar_inexact_integer(kind, sign):
    import numpy as np
    from torchising.low_rank_active import solve_low_rank_active
    from torchising.low_rank_search import solve_low_rank_search
    from torchising.recommend import solve
    from torchising.verification import rerank_candidates

    a = sign * (2**53 + 1)
    bad = {"numpy": np.array(a), "torch": torch.tensor(a), "python": a}[kind]
    v = [[2**27], [2**27]]
    w = [bad, float(sign * 2**53)]
    bits = [[0, 1], [1, 0]]
    for fn in (verify_candidates, rerank_candidates):
        with pytest.raises(ValueError, match="representable"):
            fn(bits, V=v, linear=w)
        with pytest.raises(ValueError, match="representable"):
            fn(bits, Q=[[0.0, bad], [0.0, 0.0]])
    for fn in (solve_low_rank_active, solve_low_rank_search):
        with pytest.raises(ValueError, match="representable"):
            fn(v, w, warm_start=[0, 1], device="cpu")
    with pytest.raises(ValueError, match="representable"):
        solve(V=v, linear=w, device="cpu")


def test_mixed_exact_64bit_power():
    assert (
        verify_candidates(
            [[1, 1]], V=[[0.0], [0.0]], linear=[torch.tensor(2**60), -float(2**60)]
        ).item()
        == 0
    )


@pytest.mark.parametrize("maximize", [False, True])
def test_repeated_candidates(maximize):
    from itertools import permutations
    from torchising.recommend import solve
    from torchising.verification import rerank_candidates
    from torchising.low_rank_active import solve_low_rank_active
    from torchising.low_rank_search import solve_low_rank_search

    a = 400000.5
    v = [[a, 1, -a], [a, 1 + (3 if maximize else 1) * 2**-16, a]]
    w = [900000.0, -1 - (7 if maximize else 1) * 2**-17]
    pair = w[0] + (-1 if maximize else 1) * 2**-17
    for pool in set(permutations(((1, 0), (1, 1), (1, 1), (1, 0)))):
        expected = [pair if x[1] else w[0] for x in pool]
        assert verify_candidates(pool, V=v, linear=w, chunk=1).tolist() == expected
        r = rerank_candidates(pool, V=v, linear=w, maximize=maximize)
        assert r.indices.tolist() == sorted(range(4), key=lambda i: pool[i][1])
    if maximize:
        for warm in (None, [1, 0], [1, 1]):
            r = solve(V=v, linear=w, maximize=True, device="cpu", warm_start=warm)
            assert r.best_solution.tolist() == [1, 0] and r.best_energy.item() == w[0]
    for fn in (solve_low_rank_active, solve_low_rank_search):
        result = fn(
            v, w, dtype=torch.double, device="cpu", maximize=maximize, warm_start=[1, 0]
        )
        assert result.best_energy.item() == (w[0] if maximize else min(w))


@pytest.mark.parametrize("maximize", [False, True])
def test_nonwinning_collision_and_int64(maximize):
    from torchising.recommend import solve

    result = solve(
        V=[[0.0]] * 3, linear=[0.1, 0.4, 0.5], device="cpu", maximize=maximize
    )
    assert result.best_energy.item() == float(maximize)
    v = torch.tensor([[2**53 + 1, -(2**53)], [1, 1]])
    assert verify_candidates([[1, 1]], V=v, linear=[-0.3, -0.3]).item() == 0.4
    with pytest.raises(ValueError, match="representable"):
        solve(V=v, linear=[-0.3, -0.3], maximize=maximize, device="cpu")


def test_large_onehot_pool():
    assert (
        verify_candidates(torch.eye(1001, dtype=torch.uint8), V=torch.ones(1001, 8))
        .eq(0)
        .all()
    )
