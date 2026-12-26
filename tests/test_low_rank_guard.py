"""Clustered factors, exact count representatives and retained candidates."""

import numpy as np
import pytest
import torch

from torchising.low_rank_balance import (
    _groups,
    _counts,
    _problem,
    solve_low_rank_balance as solve,
    balance_eligible,
)

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ),
]


def make(v):
    return 0.5 * ((v * v).sum(2) - np.einsum("bnk,bk->bn", v, v.sum(1)))


@pytest.mark.parametrize("device", DEVICES)
def test_shuffled_tied_integer_rows_even_zero_field(device):
    g = np.random.default_rng(9431)
    v = np.repeat(g.integers(-2, 3, (3, 50, 4)), 6, axis=1).astype("d")
    for a in v:
        g.shuffle(a)
    w = make(v)
    assert not balance_eligible(v, w)
    r = solve(v, w, device=device)
    s = 2 * r.best_solution.cpu().numpy() - 1
    assert not np.any(s[:, None] @ v)
    np.testing.assert_array_equal(
        r.best_energy.cpu().numpy(), -(v.sum(1) ** 2).sum(1) / 8
    )
    assert r.solver_metadata["compact_rows"] == [0, 1, 2]


def test_exact_group_prefix_oracle_and_odd_counts():
    v = np.repeat([[1.0, 2.0], [2.0, -1.0]], (4, 5), axis=0)[None]
    w = np.random.default_rng(9432).normal(size=(1, 9))
    v, w, r, _ = _problem(v, w, torch.device("cpu"))
    order, close = _groups(v)
    x = _counts(v, w, r, order, close, 64)[0].double()
    q = torch.triu(v[0] @ v[0].T, 1) + torch.diag(w[0])
    all_bits = ((torch.arange(512)[:, None] >> torch.arange(9)) & 1).double()
    torch.testing.assert_close(
        ((x @ q) * x).sum(1).min(), ((all_bits @ q) * all_bits).sum(1).min()
    )


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_near_singletons_and_chunk_boundaries(device):
    g = np.random.default_rng(9433)
    v = np.repeat(g.normal(size=(11, 16, 4)), 5, axis=1)
    v[-1] = g.normal(size=(80, 4))
    v[2] += 1.0e-6 * g.normal(size=(80, 4))
    v[0] = 1.0
    w = make(v) + 1.0e-4 * g.normal(size=(11, 80))
    opts = dict(warm_start=(w < 0), offset=np.arange(11), device=device, seed=135)
    base = solve(v, w, guard="off", **opts)
    result = solve(v, w, **opts)
    assert result.solver_metadata["clustered_rows"] == list(range(10))
    assert torch.equal(result.best_solution[-1], base.best_solution[-1])
    assert (result.best_energy <= base.best_energy + 1.0e-10).all()
    assert torch.equal(result.best_solution, solve(v, w, **opts).best_solution)
    x = result.best_solution.cpu().numpy()
    y = x[:, :, None] * v
    actual = (
        (w * x).sum(1)
        + np.einsum("bnk,bnk->b", y[:, 1:], y[:, :-1].cumsum(1))
        + np.arange(11)
    )
    np.testing.assert_allclose(result.best_energy.cpu().numpy(), actual, atol=1.0e-9)


def test_invalid_guard():
    with pytest.raises(ValueError):
        solve([[0.0]], [1.0], guard="unknown", device="cpu")
