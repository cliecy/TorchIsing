import itertools

import pytest
import torch

from torchising.dense_anytime import DenseAnytime, solve_dense_anytime

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="requires Ampere+",
)


@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("guard", [None, 5, 20])
def test_resume(spin, maximize, guard):
    a = torch.randn(
        41, 41, dtype=torch.double, generator=torch.Generator().manual_seed(91)
    )
    h = a[3] if spin else None
    saved = a.clone()
    kw = {"h": h, "maximize": maximize, "offset": 3.00000000001}
    problem = DenseAnytime(a, **kw)
    session = problem.run(seed=4, guard_ms=guard)
    x, e = next(session)
    assert torch.equal(a, saved)
    assert x.device.type == "cpu" and x.dtype == torch.int8
    expected = next(solve_dense_anytime(a, **kw, seed=4, guard_ms=guard))
    assert torch.equal(expected.best_solution, x) and expected.best_energy == e
    a.zero_()
    x.fill_(99)
    for y, v in itertools.islice(session, 3):
        t = y.double()
        assert ((t == 1) | (t == (-1 if spin else 0))).all()
        assert (
            abs(
                v
                - (t @ saved @ t + (t @ saved[3] if spin else 0) + kw["offset"]).item()
            )
            < 1e-10
        )
        assert v >= e if maximize else v <= e
        e = v


def test_all_endpoints_and_large_bias(monkeypatch):
    p = DenseAnytime([[1.0, 0.0], [0.0, 1.0 + 1e-11]], offset=1e25)

    # All public scores round to the same number. The final replica in
    # the second stage is the unique winner over the warm incumbent.
    def sample(seed, stage):
        x = torch.ones((stage[0], 2), device="cuda")
        if seed == 1:
            x[-1, 1] = 0
        return x

    monkeypatch.setattr(p.model, "_sample", sample)
    it = p.run(warm_start=[0, 1])
    assert next(it).best_solution.tolist() == [0, 1]
    assert next(it).best_solution.tolist() == [1, 0]
    for bad in ([1, 2], [1], [1, 1.0 + 1e-12]):
        with pytest.raises(ValueError):
            next(p.run(warm_start=bad))
    out = next(
        solve_dense_anytime([[1e25, 0], [0.0, 1.0]], h=[1.0, -2.0], offset=-1e25)
    )
    assert out.best_energy == -2.0


def test_guard_limits():
    p = DenseAnytime([[1.0, 0.0], [0.0, -1.0]], offset=1e25)
    for guard in (False, 0, 10, 5.1):
        with pytest.raises(ValueError):
            next(p.run(guard_ms=guard))
    for guard in (5, 20):
        seq = p.run(guard_ms=guard, warm_start=[0, 1])
        assert all(x.tolist() == [0, 1] for x, _ in itertools.islice(seq, 4))
