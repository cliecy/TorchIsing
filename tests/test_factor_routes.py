"""Public dispatch and precision checks for explicit factor strategies."""

import json

import pytest
import torch

from torchising.low_rank_fit import curvature_candidates, NativeUnavailable
from torchising.recommend import solve


@pytest.mark.parametrize("method", ["curvature", curvature_candidates, "highrank"])
def test_factor_contract(method):
    kw = dict(V=[[1.0], [-1.0]], linear=[-1.0, -1.0], device="cpu", strategy=method)
    a = solve(**kw, offset=3.25, warm_start=[1, 1])
    assert a.best_solution.tolist() == [1, 1]
    assert a.best_energy.dtype == torch.float64 and a.best_energy.item() == 0.25
    assert a.solver_metadata["device"] == "cpu"
    if method == "highrank":
        assert a.solver_metadata["requested_strategy"] == method
        assert a.solver_metadata["fallback_reason"]
    json.dumps(a.solver_metadata)
    for extra in (
        dict(Q=[[1.0]]),
        dict(maximize=True),
        dict(warm_start=[1.00000001, 0]),
        dict(offset=float("inf")),
        dict(linear=[2**53 + 1, 0.0]),
    ):
        with pytest.raises(ValueError):
            solve(**(kw | extra))


def test_missing_native(monkeypatch):
    monkeypatch.setattr("torchising.low_rank_fit.find_spec", lambda _: None)
    kw = dict(V=[[1.0], [1.0]], linear=[-0.5, -0.5], warm_start=[1, 0], offset=-2.0)
    with pytest.raises(NativeUnavailable):
        solve(**kw, strategy=curvature_candidates)
    out = solve(**kw, strategy="curvature")
    assert out.best_energy.item() == -2.5
    assert "_native" in out.solver_metadata["fallback_reason"]
    assert out.solver_metadata["strategy"] == "enumerate"


def test_explicit_scope():
    for s in ("curvature", curvature_candidates):
        with pytest.raises(ValueError, match="CPU"):
            solve(V=[[0.0]], linear=[1.0], strategy=s, device="cuda")
    with pytest.raises(ValueError, match="short"):
        solve(V=[[0.0]], linear=[1.0], strategy="highrank", budget="long")


def test_highrank_explicit_cpu():
    v = torch.randn(
        512, 24, generator=torch.Generator().manual_seed(83), dtype=torch.double
    )
    kw = dict(V=v, linear=torch.zeros(512), device="cpu", seed=848)
    a = solve(**kw, strategy="highrank")
    assert a.solver_metadata["fallback_reason"] == "highrank requires CUDA"
    assert torch.equal(a.best_solution, solve(**kw).best_solution)
