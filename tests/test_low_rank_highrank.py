"""High-rank route envelope, projection updates and original-score protection."""

import pytest
import torch

from torchising.low_rank_highrank import highrank_routes, solve_low_rank_highrank
from torchising.recommend import solve


def panel(n=577, k=24):
    g = torch.Generator().manual_seed(7527)
    v = torch.randn((3, n, k), dtype=torch.double, generator=g) / k**0.5
    w = 0.5 * (v.square().sum(-1) - (v * v.sum(1, keepdim=True)).sum(-1))
    w += torch.tensor([0.0, 0.01, 0.001])[:, None] * torch.randn(w.shape, generator=g)
    return v, w


def cuda():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("needs CUDA SM80")
    pytest.importorskip("triton")


def test_gate():
    v, w = panel()
    assert highrank_routes(v, w) == ("walk", "active", "both")
    assert highrank_routes(4 * v, 16 * w) == ("walk", "active", "both")
    assert highrank_routes(v * 0, w) == ("auto",) * 3
    assert highrank_routes(v, w + 8) == ("auto",) * 3
    assert highrank_routes(v[:, :16], w[:, :16]) == ()
    assert (
        highrank_routes(v[:, :1].expand(3, 131072, 24), w[:, :1].expand(3, 131072))
        == ()
    )
    for sign in (1, -1):
        a = v.clone()
        a[:, 0] = sign * a[:, 1]
        b = 0.5 * (a.square().sum(-1) - (a * a.sum(1, keepdim=True)).sum(-1))
        assert highrank_routes(a, b) == ("auto",) * 3
    a = v[:, :, :1].expand_as(v)
    b = 0.5 * (a.square().sum(-1) - (a * a.sum(1, keepdim=True)).sum(-1))
    assert highrank_routes(a, b) == ("auto",) * 3


def test_original_for_small_cpu_and_invalid_inputs():
    v, w = panel()
    for a, b in ((v[:, :8], w[:, :8]), (v, w)):
        x = solve_low_rank_highrank(a, b, device="cpu", seed=42)
        y = solve(V=a, linear=b, device="cpu", seed=42)
        assert torch.equal(x.best_solution, y.best_solution)
        assert torch.equal(x.best_energy, y.best_energy)
    for options in (
        {"steps": 0},
        {"rounds": -1},
        {"seed": True},
        {"replicas": 513},
        {"tenure": 33},
    ):
        with pytest.raises(ValueError):
            solve_low_rank_highrank(v, w, **options)


def test_cuda_mixed_batch_offset_and_warm():
    cuda()
    v, w = panel()
    bias = torch.tensor([-0.125, 1.25, 4.0], dtype=torch.double)
    original = solve_low_rank_highrank(v, w, offset=bias, device="cuda")
    assert original.solver_metadata["routes"] == ["walk", "active", "both"]
    for seed in (0, 42):
        out = solve_low_rank_highrank(
            v,
            w,
            offset=bias,
            warm_start=original.best_solution,
            device="cuda",
            seed=seed,
        )
        assert (out.best_energy <= original.best_energy + 1e-11).all()
        x = out.best_solution.double()
        assert ((x == 0) | (x == 1)).all()
        a = x[:, :, None] * v
        score = (a[:, 1:] * a[:, :-1].cumsum(1)).sum((1, 2)) + (x * w).sum(1) + bias
        torch.testing.assert_close(out.best_energy, score, rtol=1e-12, atol=1e-12)
    repeat = solve_low_rank_highrank(v, w, offset=bias, device="cuda")
    assert torch.equal(original.best_solution, repeat.best_solution)
    warm = torch.zeros_like(w)
    warm[0, 0] = 0.125
    with pytest.raises(ValueError):
        solve_low_rank_highrank(v, w, warm_start=warm, device="cuda")
    with pytest.raises(ValueError):
        solve_low_rank_highrank(v, w, offset=float("inf"), device="cuda")
    w[2] += 10
    fallback = solve_low_rank_highrank(v, w, device="cuda")
    expected = solve(V=v, linear=w, device="cuda")
    assert torch.equal(fallback.best_solution, expected.best_solution)
    assert torch.equal(fallback.best_energy, expected.best_energy)


@pytest.mark.parametrize("tenure", [0, 4])
def test_cuda_walk_each_move(tenure):
    cuda()
    import triton

    from torchising._high_rank_walk import _move

    # Compare the kernel with enumeration of every next sign change and
    # its opposite, including ties and the release time boundary.
    g = torch.Generator().manual_seed(151)
    b, n, k, r = 2, 11, 5, 3
    v = torch.randint(-2, 3, (b, n, k), generator=g).float().cuda()
    f = torch.randint(-3, 4, (b, n), generator=g).float().cuda()
    s = torch.randint(2, (b, r, n), generator=g).float().cuda() * 2 - 1
    z = s @ v
    d = v.square().sum(-1)
    best = torch.full((b, r), float("inf"), device="cuda")
    sol = torch.empty_like(s)
    expected = best.clone()
    ref = sol.clone()
    for t in range(12):
        state = s.cpu()
        bits = state.sign()

        def value(y):
            return (y @ v.cpu()).square().sum(-1) + 2 * (y * f.cpu()[:, None]).sum(-1)

        pos, neg = value(bits), value(-bits)
        score = torch.minimum(pos, neg).cuda()
        good = torch.where((neg < pos)[:, :, None], -bits, bits).cuda()
        ref = torch.where((score < expected)[:, :, None], good, ref)
        expected = torch.minimum(expected, score)
        vals = []
        for i in range(n):
            trial = bits.clone()
            trial[:, :, i] *= -1
            vals.append(torch.minimum(value(trial), value(-trial)))
        costs = torch.stack(vals, -1).masked_fill(state.abs() > t + 1, torch.inf)
        after, j = costs.min(-1, keepdim=True)
        old = state.gather(2, j)
        move = (after < score.cpu()[..., None]) | (tenure > 0)
        state.scatter_(2, j, torch.where(move, -old.sign() * (t + 2 + tenure), old))
        _move[(b * r,)](
            s,
            z,
            f,
            v,
            d,
            z @ v.mT,
            best,
            sol,
            t,
            n,
            k,
            r,
            triton.next_power_of_2(n),
            triton.next_power_of_2(k),
            tenure,
            num_warps=4,
            enable_fp_fusion=False,
        )
        assert torch.equal(s.cpu(), state)
        assert torch.equal(z, s.sign() @ v)
        assert torch.equal(best, expected)
        assert torch.equal(sol, ref)


def test_column_pair_correlation_overrides_participation():
    # High effective rank does not rule out a single near-collinear pair.
    v, _ = panel(n=1024, k=32)
    v[:, :, 1] = -v[:, :, 0] + 1e-5 * v[:, :, 1]
    w = 0.5 * (v.square().sum(-1) - (v * v.sum(1, keepdim=True)).sum(-1))
    gram = v.mT @ v
    ratio = (
        gram.diagonal(dim1=1, dim2=2).sum(1).square() / gram.square().sum((1, 2)) / 32
    )
    assert (ratio > 0.8).all()
    assert highrank_routes(v, w) == ("auto",) * 3


def test_cuda_preserve_auto_when_one_column_pair_correlates():
    cuda()
    v, w = panel()
    v[1, :, 1] = v[1, :, 0]
    w[1] = 0.5 * (v[1].square().sum(-1) - (v[1] * v[1].sum(0)).sum(-1))
    assert highrank_routes(v, w) == ("walk", "auto", "both")
    out = solve_low_rank_highrank(v, w, device="cuda", seed=221)
    original = solve(V=v, linear=w, device="cuda", seed=221)
    assert torch.equal(out.best_solution, original.best_solution)
    assert torch.equal(out.best_energy, original.best_energy)
