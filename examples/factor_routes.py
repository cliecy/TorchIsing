"""Run with python -m examples.factor_routes from the source tree."""

import torch

from torchising.low_rank_fit import curvature_candidates
from torchising.low_rank_highrank import highrank_routes, solve_low_rank_highrank
from torchising.recommend import solve


def main():
    kw = dict(
        V=[[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]],
        linear=[-1.0] * 4,
        device="cpu",
        offset=7.0,
    )
    for method in ("auto", "curvature", curvature_candidates, "highrank"):
        result = solve(strategy=method, **kw)
        assert result.best_energy.item() == -2.0
        print(result.best_solution.tolist(), result.solver_metadata)
    g = torch.Generator().manual_seed(7527)
    v = torch.randn(3, 577, 24, dtype=torch.double, generator=g) / 24**0.5
    w = 0.5 * (v.square().sum(-1) - (v * v.sum(1, keepdim=True)).sum(-1))
    w += torch.tensor([0.0, 0.01, 0.001])[:, None] * torch.randn(w.shape, generator=g)
    print("Geometry", highrank_routes(v, w))
    print("Repeated rows", highrank_routes(v[:, :1].expand_as(v), w))
    r = solve_low_rank_highrank(v, w, device="cpu", seed=8)
    print("CPU fallback", r.best_energy, r.solver_metadata)
    s = solve(
        V=v,
        linear=w,
        strategy="highrank",
        warm_start=r.best_solution,
        device="cpu",
        seed=9,
    )
    assert (s.best_energy <= r.best_energy).all()
    print("Warm start", s.best_energy)


if __name__ == "__main__":
    main()
