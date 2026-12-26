from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest
import torch

from torchising.low_rank_bound import (
    bound_low_rank as bound,
    solve_low_rank_bound as solve,
    verify_low_rank_bound as verify,
)


def brute(v, w, bias=0):
    # Independent exact pair expansion. Only tiny test cases.
    rows = [[F(float(a)) for a in r] for r in v]
    terms = {
        (i, j): sum(a * b for a, b in zip(rows[i], rows[j]))
        for i in range(len(v))
        for j in range(i)
    }

    def rec(i, cost, on):
        if i == len(v):
            yield cost, on
            return
        yield from rec(i + 1, cost, on)
        yield from rec(
            i + 1, cost + F(float(w[i])) + sum(terms[i, j] for j in on), on + (i,)
        )

    return min(rec(0, F(bias), ()))[0]


@pytest.mark.parametrize("n", range(1, 17))
def test_proof_and_every_fixed_bit(n):
    rng = np.random.default_rng(811 + n)
    v = rng.integers(-4, 5, (n, 3)) / 4
    w = rng.integers(-7, 8, n) / 8
    x = np.array(list(product((0, 1), repeat=n)))
    q = np.triu(v @ v.T, 1) + np.diag(w)
    e = ((x @ q) * x).sum(1) - 0.75
    for r in [
        bound(v, w, x[-1], offset=-0.75, y=[1.0, 2.0, 0.25]),
        solve(v, w, offset=-0.75, block_size=3),
        solve(v, w, screen=False, offset=-0.75, rounds=0, joint=False),
    ]:
        assert verify(v, w, r, offset=-0.75, block_size=1)
        assert r.dual <= r.lower <= e.min() <= r.upper
        assert r.upper == np.array(r.bits) @ q @ r.bits - 0.75
        for i, t in enumerate(r.fixed):
            if t != -1:
                assert (x[e == e.min(), i] == t).all()
    assert r.optimal


@pytest.mark.parametrize(
    "v,w",
    [
        ([[1e9], [1e-9]], [-0.3, -0.3]),
        ([[1.0e308], [1.0e-308], [1.0e308]], [1.0, -1.0, 1.0]),
        ([[5.0e-324], [1e200], [-1e200]], [0.0, -0.1, 0.0]),
        ([[1.0], [1.0]], [-1.0, -1.0 - 1e-11]),
        ([[0.0], [0.0]], [0.0, 0.0]),
    ],
)
def test_extremes(v, w):
    r = solve(v, w, offset=1.0e100)
    assert verify(v, w, r, offset=1.0e100)
    assert r.optimal and r.upper == brute(v, w, 1.0e100)
    for x in product([0, 1], repeat=len(w)):
        a = bound(v, w, x, y=[1e100])
        assert a.lower <= r.upper - F(1.0e100) <= a.upper
        assert a.upper == sum(F(w[i]) for i in range(len(w)) if x[i]) + sum(
            F(v[i][0]) * F(v[j][0])
            for i in range(len(w))
            for j in range(i)
            if x[i] and x[j]
        )


def test_ties_limits_and_replay():
    assert bound([[0.0], [0.0]], [1.0, 0.0], [1, 0]).fixed == (-1, -1)
    v = [[2.0], [2.0], [-1.0]]
    w = [-1.0, -1.0, -1.0]
    r = solve(v, w, node_limit=1, rounds=0, polish=0, screen=False)
    assert r.nodes == 1 and not r.optimal and verify(v, w, r)
    assert not verify(v, w, r, node_limit=0)
    for field, t in dict(
        upper=r.upper + 1,
        lower=r.upper,
        dual=r.dual - 1,
        fixed=(1, 1, 1),
        bits=(0, 0, 1),
        y=(2.0,),
        nodes=-1,
        screen=1,
        root=(2, 0, 0),
    ).items():
        assert not verify(v, w, replace(r, **{field: t})), field
    assert not verify(v, w, r, offset=1)
    assert not verify(v, [1.0, 1.0, 1.0], r)
    assert not verify(v, w, object())


def test_batches_original_warm_and_shift():
    v = torch.tensor([[[2.0], [2.0]], [[0.0], [0.0]]], dtype=torch.float64)
    w = torch.tensor([[-1.0, -1.0 - 1.0e-10], [1.0, 0.0]], dtype=torch.float64)
    opts = dict(warm_start=[[0, 1], [0, 0]], offset=[1e25, -1], polish=0, node_limit=0)
    r = solve(v, w, **opts)
    assert verify(v, w, r, offset=opts["offset"]) and r[0].bits == (0, 1)
    assert r[1].fixed == (0, -1)
    assert not verify(v, w, r[::-1], offset=opts["offset"])
    assert r == solve(v, w, block_size=1, **opts)


@pytest.mark.parametrize(
    "opt",
    [
        dict(block_size=0),
        dict(rounds=-1),
        dict(polish=True),
        dict(node_limit=-1),
        dict(residual_limit=129),
        dict(screen=0),
        dict(y=[[0]]),
        dict(warm_start=[2]),
        dict(offset=np.inf),
    ],
)
def test_limits(opt):
    with pytest.raises(ValueError):
        solve([[1]], [-1], **opt)


@pytest.mark.parametrize(
    "v,w",
    [
        ([[np.nan]], [0]),
        ([[np.inf]], [0]),
        ([[1]], []),
        ([], []),
        ([[1]], [1j]),
        ([[1]], [2**53 + 1]),
        ([[1.0], [2.0]], [0.1, 2**53 + 1]),
    ],
)
def test_bad_coeff(v, w):
    with pytest.raises(ValueError):
        solve(v, w)


def test_random_dyadic_oracle_and_bad_dual():
    rng = np.random.default_rng(9211)
    for n in range(2, 10):
        v = rng.normal(size=(n, 4))
        w = rng.normal(size=n)
        exact = brute(v, w)
        for width in (0, 128):
            r = solve(
                v,
                w,
                y=rng.normal(size=4) * 10,
                rounds=0,
                residual_limit=width,
                block_size=2,
            )
            assert r.lower <= exact <= r.upper
            assert verify(v, w, r)
            if width:
                assert r.optimal


def test_forged_proof_beyond_budget():
    v = [[1.0], [1.0], [1.0], [1.0]]
    w = [-0.25] * 4
    r = solve(v, w, rounds=0)
    assert r.nodes > 1 and r.optimal
    assert not verify(v, w, replace(r, nodes=r.nodes - 1))
    assert not verify(v, w, replace(r, y=(float("nan"),)))
    assert not verify(v, w, replace(r, lower=float(r.lower)))


@pytest.mark.parametrize(
    "wrap", [np.array, np.int64, torch.tensor, lambda z: np.array(z, dtype=object)]
)
def test_reject_mixed_loss_before_any_type_promotion(wrap):
    v = [[2**27], [2**27]]
    w = [wrap(-(2**53) - 1), float(-(2**53))]
    kw = dict(warm_start=[0, 1], rounds=0, polish=0)
    rounded = solve(v, [float(-(2**53))] * 2, **kw)
    assert rounded.optimal
    for costs in (w, np.array(w, dtype=object)):
        with pytest.raises(ValueError):
            solve(v, costs, **kw)
        with pytest.raises(ValueError):
            verify(v, costs, rounded)
        with pytest.raises(ValueError):
            bound(v, costs, [0, 1])
    huge = wrap(2**53 + 1)
    for args in [dict(y=[huge]), dict(offset=huge), dict(warm_start=[huge, 0.0])]:
        with pytest.raises(ValueError):
            solve(v, [1.0, 1.0], **args)
    with pytest.raises(ValueError):
        solve([[huge], [0.0]], [-1.0, 1.0])


def test_nested_supported_scalars_keep_exact_values():
    obj = np.empty((2, 2), dtype=object)
    obj[0] = [np.array(-0.25), torch.tensor(0.125)]
    obj[1] = [np.uint64(2**53), np.array(-1)]
    v = [np.array([[0], [0]]), torch.tensor([[0.0], [0.0]])]
    offsets = (np.array(0.25), torch.tensor(1.0))
    a = solve(
        v, obj, offset=offsets, warm_start=[[np.uint8(1), 0], [0, torch.tensor(1)]]
    )
    assert verify(v, obj, a, offset=offsets)
    assert [r.upper for r in a] == [0, 0]
    assert [r.bits for r in a] == [(1, 0), (0, 1)]
