import json
import numpy as np
import pytest
import torch

from torchising.low_rank_balance import solve_low_rank_balance
from torchising.low_rank_bound import (
    bound_low_rank,
    solve_low_rank_bound,
    verify_low_rank_bound,
)
from torchising.recommend import solve


def field(v):
    return 0.5 * (v.square().sum(-1) - (v * v.sum(-2, keepdim=True)).sum(-1))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_balance_route(device):
    v = (
        torch.randn(
            2, 8, 1024, generator=torch.Generator().manual_seed(872), dtype=torch.double
        ).mT
        / 8**0.5
    )
    w = field(v)
    warm = w < 0
    a = solve(V=v, linear=w, warm_start=warm, device=device, seed=311)
    assert a.solver_metadata["strategy"] == "balance"
    json.dumps(a.solver_metadata, allow_nan=False)
    x = a.best_solution.double()
    y = x[..., None] * v
    actual = (x * w).sum(-1) + (y[:, 1:] * y.cumsum(1)[:, :-1]).sum((1, 2))
    torch.testing.assert_close(actual, a.best_energy, atol=1e-9, rtol=1e-11)
    assert (actual <= 0).all()
    for change in ("field", "duplicate", "correlation", "dtype", "scale"):
        u = v.clone()
        if change == "duplicate":
            u[1] = u[1, ::4].repeat_interleave(4, 0)
        if change == "correlation":
            u[1, :, 1] = u[1, :, 0]
        if change == "dtype":
            u = u.half()
        if change == "scale":
            u *= 1e-4
        c = field(u.double())
        if change == "field":
            c[1] += 1
        assert (
            solve(V=u, linear=c, device=device).solver_metadata["strategy"] != "balance"
        )


def test_explicit_certificate():
    v = [[2**19, 1, -(2**19)], [2**19, 1 + 2**-16, 2**19]]
    w = [-1 - 2**-17] * 2
    s = solve(V=v, linear=w, strategy="balance", warm_start=[1, 0], device="cpu")
    assert s.best_energy.item() == w[0]
    r = bound_low_rank(v, w, s.best_solution)
    assert verify_low_rank_bound(v, w, r) and float(r.upper) == w[0]
    cert = solve_low_rank_bound(v, w, warm_start=s.best_solution)
    assert verify_low_rank_bound(v, w, cert) and cert.upper == r.upper
    with pytest.raises(ValueError):
        solve(V=v, linear=w, strategy="balance", maximize=True)
    for f in (np.array, torch.tensor):
        bad = [f(-(2**53) - 1), float(-(2**53))]
        for fun in (solve_low_rank_balance, solve_low_rank_bound):
            with pytest.raises(ValueError):
                fun([[2**27], [2**27]], bad, warm_start=[0, 1])


def test_distinct_optima_round_to_same_fp64():
    v = [[1.0], [2.0**-60]]
    w = [-1.0, -(2.0**-59)]
    for strategy in ("auto", "balance"):
        r = solve(V=v, linear=w, strategy=strategy, device="cpu", warm_start=[1, 0])
        assert r.best_solution.tolist() == [1, 1]
        assert r.best_energy.item() == -1.0
        cert = bound_low_rank(v, w, r.best_solution)
        assert cert.upper < -1


@pytest.mark.parametrize("delta", [2.0**-17, 0.0, -(2.0**-17)])
def test_offset_cancellation(delta):
    from torchising.verification import verify_candidates

    a = 400000.5
    v = [[a, 1, -a], [a, 1 + 2**-16, a]]
    w = [-900000.0, -2.0]
    offset = 900001.0 - 2**-16 + delta
    exact = solve_low_rank_bound(v, w, offset=offset)
    assert exact.upper == delta
    for strategy in ("auto", "balance"):
        out = solve(V=v, linear=w, offset=offset, strategy=strategy, device="cpu")
        assert out.best_solution.tolist() == [1, 1] and out.best_energy.item() == delta
    assert (
        solve_low_rank_balance(v, w, offset=offset, device="cpu").best_energy.item()
        == delta
    )
    assert verify_candidates([[1, 1]], V=v, linear=w, offset=offset).item() == delta


@pytest.mark.parametrize("family", ["fit", "mixed"])
def test_prefix_supplement(family, monkeypatch):
    import torchising.recommend as rec
    from benchmarks.factor_prefix_check import sample
    import torchising as ti

    v, w = sample(family, 81051)
    options = dict(V=v, linear=w, device="cpu", seed=81051)
    base = solve(**options, strategy="prefix")
    assert "alternative" not in base.solver_metadata
    result = solve(**options)
    assert result.solver_metadata["strategy"] == "prefix"
    assert (result.best_energy <= base.best_energy).all()
    if rec.find_spec("torchising._native"):
        native = ti.solve_low_rank(
            v,
            w,
            device="cpu",
            backend="native",
            dtype=torch.double,
            order="random",
            steps=8 * v.size(-2),
            num_replicas=1,
            seed=81051,
        )
        from torchising.verification import verify_candidates

        e = verify_candidates(native.solutions, V=v, linear=w).flatten()
        torch.testing.assert_close(
            result.best_energy, torch.minimum(e, base.best_energy)
        )
        assert result.solver_metadata["alternative_steps"] == 8 * v.size(-2)
    monkeypatch.setattr(rec, "find_spec", lambda name: None)
    fallback = solve(**options)
    assert torch.equal(fallback.best_solution, base.best_solution)
    assert "alternative" not in fallback.solver_metadata
