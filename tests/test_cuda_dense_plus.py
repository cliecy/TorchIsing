import pytest
import torch

from torchising.dense_plus import DensePlus, solve_dense_plus

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="SM80",
)


@pytest.mark.parametrize("maximize", [True, False])
@pytest.mark.parametrize("spin", [True, False])
@pytest.mark.parametrize("effort", ["fast", "balanced", "quality"])
def test_plus(maximize, spin, effort):
    a = torch.randn(
        39, 39, generator=torch.Generator().manual_seed(45), dtype=torch.double
    )
    saved = a.clone()
    h = a[2] if spin else None
    kw = {"h": h, "maximize": maximize, "offset": 0.12345678901}
    x, e = solve_dense_plus(a, **kw, seed=5, effort=effort)
    assert torch.equal(saved, a)
    assert x.dtype == torch.int8 and x.device.type == "cpu"
    y = x.double()
    assert abs(e - (y @ a @ y + (y @ h if spin else 0) + kw["offset"]).item()) < 1e-10
    with torch.autocast("cuda"):
        z = DensePlus(a, **kw).solve(seed=5, effort=effort)
        assert torch.equal(z.best_solution, x)


def test_constants():
    for maximize in (True, False):
        x, e = solve_dense_plus(
            [[1e20, 0], [0, -1e20]], h=[1.0, -2.0], maximize=maximize, offset=7.0
        )
        assert e == (10 if maximize else 4)
        x, e = solve_dense_plus(
            [[1.0, 0.0], [0.0, -1.0]], offset=1e20, maximize=maximize
        )
        assert x.tolist() == ([1, 0] if maximize else [0, 1])
    with pytest.raises(ValueError):
        solve_dense_plus([[1]], seed=-1)


@pytest.mark.parametrize("budget", ["short", "long"])
@pytest.mark.parametrize("maximize", [False, True])
def test_recommended_plus(budget, maximize):
    from torchising.recommend import solve

    a = torch.tensor([[1e17, 1.0], [-3.0, 0.0]], dtype=torch.double)
    before = a.clone()
    result = solve(
        J=a,
        linear=torch.zeros(2),
        offset=-1e17,
        strategy="dense_plus",
        maximize=maximize,
        budget=budget,
    )
    assert result.best_energy.item() == (2.0 if maximize else -2.0)
    assert result.solver_metadata["effort"] == (
        "balanced" if budget == "short" else "quality"
    )
    assert torch.equal(a, before)
    q = solve(Q=a, offset=2.0, strategy="dense_plus", maximize=maximize, budget=budget)
    y = q.best_solution.double()
    assert q.best_energy.item() == (y @ a @ y + 2.0).item()
