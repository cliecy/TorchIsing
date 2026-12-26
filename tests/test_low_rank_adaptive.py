import pytest
import torch

from torchising import low_rank_adaptive as ad
from torchising.recommend import solve


def source(n=553, k=8):
    g = torch.Generator().manual_seed(731)
    v = torch.randn(4, n, k, dtype=torch.double, generator=g) / k**0.5
    v[1, :, 1] = v[1, :, 0]
    w = 0.5 * (v.square().sum(-1) - (v * v.sum(1, keepdim=True)).sum(-1))
    w[2] += 0.01 * torch.randn(n, generator=g)
    v[3, ::12] *= 4
    w[3] = torch.randn(n, generator=g)
    return v, w


def score(v, w, x):
    y = x.double()
    a = v * y[..., None]
    return (y * w).sum(-1) + (a[:, 1:] * a[:, :-1].cumsum(1)).sum((1, 2))


@pytest.mark.parametrize("maximize", [False, True])
def test_small_and_delegated(maximize):
    v, w = source(7)
    x = ad.solve_low_rank_adaptive(v, w, device="cpu", maximize=maximize)
    y = solve(V=v, linear=w, device="cpu", maximize=maximize)
    assert torch.equal(x.best_solution, y.best_solution)
    all_scores = torch.stack(
        [score(v, w, ((j >> torch.arange(7)) & 1).expand(4, -1)) for j in range(128)]
    )
    torch.testing.assert_close(
        x.best_energy, (all_scores.amax if maximize else all_scores.amin)(0)
    )
    huge = ad.PreparedLowRank(v[:, :1].expand(4, 131072, 8), w[:, :1].expand(4, 131072))
    assert huge._delegate is not None


def test_validation_and_repeats():
    v, w = source()
    for kw in [
        {"seed": False},
        {"seed": -1},
        {"warm_start": w},
        {"offset": float("inf")},
        {"offset": [1, 2]},
        {"maximize": 1},
    ]:
        with pytest.raises(ValueError):
            ad.solve_low_rank_adaptive(v, w, device="cpu", **kw)
    with pytest.raises(ValueError):
        ad.solve_low_rank_adaptive(v * torch.nan, w, device="cpu")
    w[0] = torch.arange(len(w[0])) - 10.0
    out = ad.solve_low_rank_adaptive(v[0] * 0, w[0], device="cpu", offset=1e25)
    assert out.solver_metadata["routes"] == ["guard"]
    assert torch.equal(out.best_solution, w[0] < 0)


def test_cpu_warm_and_bias(monkeypatch):
    pytest.importorskip("torchising._native")
    v, w = source()
    p = ad.PreparedLowRank(v, w, device="cpu")
    assert p.plan[0] == "tail"
    r = p.step()
    again = ad.solve_low_rank_adaptive(v, w, device="cpu", offset=1e25)
    assert torch.equal(r.best_solution, again.best_solution)
    old = r.best_solution.clone()
    r.best_solution.fill_(1)
    after = p.step()
    assert (score(v, w, after.best_solution) <= score(v, w, old) + 1e-10).all()
    v, w = source(k=24)
    monkeypatch.setattr(ad, "_cuda_problem", lambda *_: "unavailable")
    a = ad.solve_low_rank_adaptive(v, w, device="cuda")
    assert a.solver_metadata["device"] == "cpu"
    b = ad.solve_low_rank_adaptive(
        v, w, device="cpu", warm_start=a.best_solution, seed=12
    )
    assert (b.best_energy <= a.best_energy + 1e-10).all()


def test_adaptive_gpu_selective():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80+")
    pytest.importorskip("triton")
    v, w = source(k=24)
    bias = torch.arange(4, dtype=torch.double)
    a = ad.solve_low_rank_adaptive(v, w, device="cuda", offset=bias)
    assert a.solver_metadata["routes"] == ["walk", "aligned", "active", "radial"]
    assert set(a.solver_metadata["refined"]) >= {1, 3}
    torch.testing.assert_close(a.best_energy, score(v, w, a.best_solution) + bias)
    p = ad.PreparedLowRank(v, w, device="cuda", offset=bias)
    first, second = p.run()
    assert torch.equal(first.best_solution, a.best_solution)
    assert 2 not in second.solver_metadata["visited"]
    assert (second.best_energy <= first.best_energy + 1e-10).all()
    r = ad.solve_low_rank_adaptive(
        v, w, warm_start=second.best_solution, device="cuda", seed=311, offset=bias
    )
    assert (r.best_energy <= second.best_energy + 1e-10).all()
