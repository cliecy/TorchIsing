import pytest
import torch

from torchising.dense_stream import DenseStream

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="SM80",
)


@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize(
    "options", [{}, {"low_latency": True}, {"low_latency": True, "eager": True}]
)
def test_original(spin, maximize, options):
    g = torch.Generator().manual_seed(7)
    a = torch.randn(31, 31, dtype=torch.double, generator=g)
    h = torch.randn(31, dtype=torch.double, generator=g) if spin else None
    model = DenseStream(a, h=h, offset=1.0000000001, maximize=maximize, **options)
    results = list(model.run(seed=5))
    for x, e in results:
        x = x.double()
        assert ((x == 1) | (x == (-1 if spin else 0))).all()
        assert (
            abs(e - (x @ a @ x + (h @ x if spin else 0) + 1.0000000001).item()) < 1e-11
        )
    energies = [item.best_energy for item in results]
    assert energies == sorted(energies, reverse=not maximize)
    a.zero_()
    assert next(model.run(seed=5)).best_energy == energies[0]


def test_limits():
    for a in ([], [[1.0, 2.0]], [[float("inf")]]):
        with pytest.raises(ValueError):
            DenseStream(a)
    with pytest.raises(ValueError):
        DenseStream([[0.0]], h=[0.0, 1.0])
    for maximize in (True, False):
        model = DenseStream([[5.0, 0.0], [0.0, -1.0]], maximize=maximize)
        assert next(model.run()).best_energy == (5 if maximize else -1)


def test_dense_fast_score():
    from torchising.dense_stream import dense_best

    q = torch.diag(torch.tensor([1.0, 1.0 + 1e-11], device="cuda", dtype=torch.double))
    x = torch.eye(2, device="cuda")
    objective = {"Q": q, "offset": q.new_tensor(0.0)}
    assert dense_best(x, objective, True).best_energy == 1.0 + 1e-11
    with pytest.raises(ValueError):
        dense_best(x + 1, objective)
    for scale in (0.0, 1e-170, 1e170):
        out = next(DenseStream([[scale, 0.0], [0.0, -scale]], low_latency=True).run())
        assert out.best_energy == -scale
    with pytest.raises(ValueError):
        DenseStream([[float("nan")]], low_latency=True)
