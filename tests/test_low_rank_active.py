import itertools

import pytest
import torch

from torchising.low_rank_active import (
    _dual,
    _subproblem,
    solve_low_rank_active as solve,
)


def independent(v, w, x):
    q = torch.triu(v.double() @ v.double().mT, diagonal=1) + torch.diag_embed(
        w.double()
    )
    y = x.double()
    return ((y @ q) * y).sum(-1)


def problem(b=3, n=11, k=4):
    g = torch.Generator().manual_seed(48)
    return (
        torch.randn(b, k, n, dtype=torch.float64, generator=g).mT,
        torch.randn(b, n, dtype=torch.float64, generator=g),
    )


def test_subproblem_all_vertices_and_all_cross_terms():
    v, w = problem()
    x = (w < 0).double()
    ids = torch.tensor([[0, 3, 6], [9, 5, 7], [1, 8, 4]])
    rows, costs, start = _subproblem(v, w, x, ids)
    assert torch.equal(start, x.gather(1, ids))
    points = (
        torch.tensor(list(itertools.product([0.0, 1.0], repeat=3)))
        .double()
        .expand(3, -1, -1)
    )
    full = (
        x[:, None].expand(-1, 8, -1).scatter(2, ids[:, None].expand(-1, 8, -1), points)
    )
    e = independent(v, w, full)
    reduced = independent(rows, costs, points)
    torch.testing.assert_close(
        e - e[:, :1], reduced - reduced[:, :1], rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("rounds", [0, 1, 8, 20])
def test_dual_is_lower_bound(rounds):
    v, w = problem(n=7)
    diag = v.square().sum(2)
    margin, lower = _dual(
        v, w - 0.5 * diag, diag, (diag + w.abs()).mean(1, keepdim=True), rounds
    )
    bits = torch.tensor(list(itertools.product([0.0, 1.0], repeat=7))).expand(3, -1, -1)
    exact = independent(v, w, bits).amin(1)
    assert torch.isfinite(margin).all() and (lower <= exact + 1e-10).all()


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("allocation", ["all", "uniform", "adaptive"])
def test_return_and_warm_start(maximize, allocation):
    v, w = problem()
    start = (w < 0).double()
    bias = torch.tensor([-4.0, 2.5, 19.0])
    state = torch.get_rng_state()
    opts = dict(
        dtype=torch.float64,
        device="cpu",
        maximize=maximize,
        allocation=allocation,
        num_replicas=4,
        seed=173,
        active_size=5,
        refinements=2,
        rounds=13,
        warm_start=start,
    )
    out = solve(v, w, offset=bias, **opts)
    repeated = solve(2 * v, 4 * w, offset=4 * bias, **opts)
    assert torch.equal(out.solutions, repeated.solutions)
    torch.testing.assert_close(out.energies * 4, repeated.energies)
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(start, (w < 0).double())
    assert out.solutions.shape == (3, 1, 11) and out.energies.shape == (3, 1)
    assert out.best_solution.shape == (3, 11)
    original = independent(v, w, start[:, None])[:, 0] + bias
    actual = independent(v, w, out.solutions)[:, 0] + bias
    torch.testing.assert_close(actual, out.best_energy, rtol=1e-12, atol=1e-12)
    assert ((1 if maximize else -1) * (actual - original) >= -1e-10).all()
    assert out.runtime >= out.preprocessing_time > 0
    rows = out.solver_metadata["allocated_rows"]
    count = 3 if allocation == "all" else 2
    assert len(rows) == 2 and all(len(set(group)) == count for group in rows)
    assert out.attempted_moves == (0 if maximize else (3 + 2 * count) * 4 * 5 * 2)


def test_adaptive_reopens_largest_dual_gaps():
    v, w = problem(b=5, n=47, k=3)
    kw = dict(device="cpu", dtype=torch.float64, active_size=9, num_replicas=4, seed=5)
    a = solve(v, w, refinements=0, **kw)
    b = solve(v, w, refinements=1, **kw)
    diag = v.square().sum(2)
    scale = (diag + w.abs()).mean(1, keepdim=True)
    _, lb = _dual(v, w - 0.5 * diag, diag, scale, 8)
    expected = ((a.best_energy - lb) / scale[:, 0]).topk(3).indices.tolist()
    assert b.solver_metadata["allocated_rows"] == [expected]
    assert (b.best_energy <= a.best_energy + 1e-10).all()
    for i in set(range(5)) - set(expected):
        assert torch.equal(a.best_solution[i], b.best_solution[i])


def test_zero_sweep_zero_objective_singleton_and_linear():
    v = torch.zeros(7, 3)
    w = torch.zeros(7)
    z = solve(v, w, device="cpu", sweeps=0, refinements=2)
    assert z.best_energy.ndim == 0 and z.best_energy == z.attempted_moves == 0
    assert solve([[1e25]], [-1], device="cpu", offset=0.25).best_energy == -0.75
    assert solve(
        v[None], torch.ones(1, 7), device="cpu", maximize=True
    ).best_energy.tolist() == [7.0]


@pytest.mark.parametrize(
    "args",
    [
        dict(active_size=0),
        dict(allocation="wrong"),
        dict(dtype=torch.int32),
        dict(num_replicas=0),
        dict(sweeps=-1),
        dict(rounds=0, maximize=True),
        dict(warm_start=[0, 2]),
        dict(warm_start=[0]),
        dict(offset=float("nan")),
    ],
)
def test_invalid(args):
    with pytest.raises(ValueError):
        solve([[1], [2]], [0, 0], device="cpu", **args)


@pytest.mark.parametrize("maximize", [False, True])
def test_cuda_active(maximize):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    v, w = problem(n=1024, k=7)
    v, w = v.float(), w.float()
    with torch.autocast("cuda"):
        a = solve(v, w, device="cuda", maximize=maximize, refinements=1)
    b = solve(v, w, device="cuda", maximize=maximize, refinements=1)
    assert torch.equal(a.best_solution, b.best_solution)
    torch.testing.assert_close(
        a.best_energy.cpu().double(),
        independent(v, w, a.solutions.cpu())[:, 0],
        rtol=1e-6,
        atol=1e-5,
    )


def test_prefix_checks_every_cut_including_empty():
    from torchising.low_rank_active import _best_prefix

    v, w = problem(n=17)
    margin = w - 0.5 * v.square().sum(-1)
    order = margin.argsort(1)
    best = _best_prefix(v, w, margin)
    cuts = torch.arange(18)[None, :, None] > order.argsort(1)[:, None, :]
    exact = independent(v, w, cuts).min(1).values
    torch.testing.assert_close(independent(v, w, best[:, None])[:, 0], exact)
    assert not _best_prefix(v, w.abs() + 20, margin).any()


def test_prefix_handles_collinear_factors():
    v = torch.ones(512, 8)
    w = torch.full((512,), -10.0)
    result = solve(v, w, prefix=True, device="cpu")
    assert result.best_solution.sum() == 2 and result.best_energy == -12
    with pytest.raises(ValueError):
        solve(v, w, prefix=True, maximize=True, device="cpu")


def test_prefix_keeps_near_ties_after_large_common_shift():
    v = torch.ones(8192, 8)
    w = -0.25 + torch.linspace(-0.01, 0.01, len(v))
    margin, _ = _dual(
        v[None],
        w[None] - 4,
        torch.full_like(w[None], 8),
        torch.tensor([[8.25]]),
        8,
        precise_w=w[None],
    )
    assert (margin.diff() > 0).all()
    out = solve(v, w, device="cpu", prefix=True, sweeps=0)
    assert out.best_energy == w.min()
