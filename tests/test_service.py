import pytest
import torch
from torchising import recommend as rec
from torchising.low_rank_active import solve_low_rank_active

cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="requires SM80+",
)


def data(n=8203):
    g = torch.Generator().manual_seed(4739)
    v = torch.randn(3, n, 8, generator=g) / 3
    w = torch.randn(3, n, generator=g)
    w[1] = 0.5 * (v[1].square().sum(-1) - v[1] @ v[1].sum(0))
    return v, w


def test_geometry_tail():
    v, w = data()
    assert rec._geometry(v, w).tolist() == [[True, False], [True, True], [True, False]]
    v[-1, -1, -1] = 1e6
    assert not rec._geometry(v, w)[-1, 0]


def test_cpu_guards():
    v, w = data(80)
    warm = w < 0
    result = rec.solve(V=v, linear=w, warm_start=warm, device="cpu", offset=-1)
    assert (result.best_energy <= -1).all()
    for bad in (warm[0], [1.00000001] * 80):
        with pytest.raises(ValueError):
            rec.solve(V=v, linear=w, warm_start=bad)
    a = solve_low_rank_active(
        [[0.0], [0.0]], [-1.00000001, -1.0], device="cpu", return_fp64=True
    )
    assert a.best_energy.item() == -2.00000001


@cuda
@pytest.mark.parametrize("maximize", [True, False])
def test_mixed_batch(maximize):
    v, w = data()
    start = w > 0 if maximize else w < 0
    bias = torch.tensor([-2.0, 3.0, -0.125])
    r = rec.solve(V=v, linear=w, offset=bias, maximize=maximize, warm_start=start)
    assert r.solver_metadata["balanced_rows"] == [1]
    assert r.solver_metadata["verification"] == "cuda-fp64"
    assert r.best_energy.dtype == torch.double and not r.best_energy.is_cuda

    def value(x):
        z = v.double() * x[..., None]
        return (
            (z[:, 1:] * z.cumsum(1)[:, :-1]).sum((1, 2))
            + (x * w.double()).sum(1)
            + bias
        )

    actual = value(r.best_solution)
    torch.testing.assert_close(actual, r.best_energy, rtol=1e-11, atol=1e-9)
    for x in (start, torch.ones_like(w), torch.zeros_like(w)):
        assert ((actual - value(x)) * (1 if maximize else -1) >= -1e-9).all()


@cuda
def test_cuda_protection(monkeypatch):
    v, w = data()
    v[2, :, 1] = v[2, :, 0]
    r = rec.solve(V=v, linear=w)
    assert r.solver_metadata["strategy"] == "prefix"
    v, w = data()
    monkeypatch.setattr(rec, "_cuda_problem", lambda *args: "insufficient CUDA memory")
    r = rec.solve(V=v[0], linear=w[0])
    assert r.solver_metadata["device"] == "cpu"
    assert "memory" in r.solver_metadata["reason"]


@cuda
def test_stream_trace():
    j = torch.randn(
        1024, 1024, generator=torch.Generator().manual_seed(11), dtype=torch.double
    )
    j.diagonal().fill_(1e13)
    h = torch.randn(1024, generator=torch.Generator().manual_seed(13))
    r = rec.solve(J=j, linear=h, offset=-1024e13)
    assert r.solver_metadata["verification"] == "cuda-fp64"
    x = r.best_solution.double()
    j.diagonal().zero_()
    torch.testing.assert_close(
        r.best_energy, x @ j @ x + x @ h.double(), rtol=1e-12, atol=1e-9
    )
