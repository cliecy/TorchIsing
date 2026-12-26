import pytest
import torch

from torchising.low_rank_portfolio import PreparedPortfolio, _small_support


def test_exchange():
    # Pair costs are large and positive. The best isolated variable wins.
    v = torch.ones(1, 17, 2, dtype=torch.double)
    w = -torch.arange(17, dtype=torch.double)[None] / 10
    pool = _small_support(v, w)
    assert (pool[..., -1] == 1).all()
    assert (pool.sum(-1) == 1).all()
    # A negative interaction favors adding a partner, despite positive cost.
    v[:, 0] *= -1
    w[:, 0] = 0.1
    pool = _small_support(v, w)
    assert (pool[..., 0] == 1).all()
    assert ((pool == 0) | (pool == 1)).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_portfolio(device):
    if device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("SM80+")
        pytest.importorskip("triton")
    g = torch.Generator().manual_seed(71)
    v = torch.randn(3, 512, 24, generator=g, dtype=torch.double) / 5
    v[0] += .2
    v[1, 0] = v[1, 1]
    w = torch.randn(3, 512, generator=g, dtype=torch.double)
    warm = (w < 0).double()
    bias = torch.arange(3, dtype=torch.double) - 1
    def score(x):
        a = v * x[..., None]
        return (w*x).sum(1) + (a[:, 1:]*a[:, :-1].cumsum(1)).sum((1, 2)) + bias
    prev = score(warm)
    job = PreparedPortfolio(v, w, offset=bias, device=device, warm_start=warm)
    assert job.small == [0]
    results = list(job.run(3))
    if device == "cuda":
        assert len(results) == 3 and job.race
    for r in results:
        assert ((r.best_solution == 0) | (r.best_solution == 1)).all()
        torch.testing.assert_close(r.best_energy, score(r.best_solution))
        assert (r.best_energy <= prev + 1e-10).all()
        prev = r.best_energy
    with pytest.raises(ValueError):
        PreparedPortfolio(v, w, device=device, warm_start=warm + 1e-8)


def test_delegate_and_offset():
    a = 400000.5
    job = PreparedPortfolio([[a, 1, -a], [a, 1+2**-16, a]], [-900000., -2.],
                            device="cpu", offset=900001.-2**-17)
    assert job.step().best_energy == 2**-17
    huge = torch.ones(1, 8).expand(131072, -1)
    job = PreparedPortfolio(huge, huge[:, 0])
    assert job._delegate is not None and not job.small and not job.race
