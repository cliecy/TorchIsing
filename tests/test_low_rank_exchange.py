import pytest
import torch

from torchising.low_rank_exchange import PreparedExchange, _moves, _descend
from torchising.low_rank_portfolio import PreparedPortfolio


def energy(v, w, x):
    a = x.double()[..., None] * v[:, None]
    return (x*w[:, None]).sum(2) + (a[:, :, 1:]*a[:, :, :-1].cumsum(2)).sum((2,3))


def test_pair_identity():
    g = torch.Generator().manual_seed(372101)
    v = torch.randn(2, 9, 4, dtype=torch.double, generator=g) + 3
    w = torch.randn(2, 9, dtype=torch.double, generator=g)
    x = torch.randint(2, (2, 4, 9), generator=g).double()
    ids, delta = _moves(v, w, x, 9)
    for i in range(9):
        for j in range(i, 9):
            take = ids[..., [i, j]]
            y = x.scatter(2, take, 1 - x.gather(2, take))
            torch.testing.assert_close(delta[..., i, j], energy(v,w,y)-energy(v,w,x))
    assert (energy(v,w,_descend(v,w,x,12)) <= energy(v,w,x)+1e-10).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mixed_exchange(device):
    if device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("SM80+")
        pytest.importorskip("triton")
    g = torch.Generator().manual_seed(793314)
    v = torch.randn(4, 768, 24, generator=g).double()/5
    v[0] += .07
    v[1,1::2] = -v[1,::2]
    v[2,:,0] = v[2,:,1]
    v[3,::8] *= 4
    w = torch.randn(4,768,generator=g).double()
    x = (w < 0).float()
    kw = dict(seed=301, device=device, warm_start=x, offset=-3.)
    baseline = PreparedPortfolio(v,w,**kw).step()
    job = PreparedExchange(v,w,**kw)
    prev = baseline.best_energy
    for a in job.run(3):
        torch.testing.assert_close(a.best_energy, energy(v,w,a.best_solution[:,None])[:,0]-3.)
        assert (a.best_energy <= prev+1e-10).all()
        assert a.solver_metadata["exchange_rows"] == (list(range(4)) if job.race else [])
        prev = a.best_energy


def test_large_delegate():
    v = torch.ones(1,32).expand(131072,-1)
    job = PreparedExchange(v,v[:,0],device="cpu")
    assert job._delegate is not None and not job.race


def test_cpu_search_pool_preserves_every_start():
    g = torch.Generator().manual_seed(797024)
    v = torch.randn(2, 512, 24, generator=g).double()/5
    v[1] += .08
    w = torch.randn(2, 512, generator=g).double()
    job = PreparedExchange(v, w, device="cpu")
    job.iteration = 1
    trials = torch.randint(2, (2, 16, 512), generator=g).float()
    meta = {}
    pool = job._search_pool(trials, meta)
    assert meta == {"shift_rows": [1], "exchange_rows": [0, 1]}
    assert torch.equal(pool[:, 1:17], trials)
    assert torch.equal(pool[:, 0], job.x)
    assert (energy(v,w,pool[:,17:]) <= energy(v,w,pool[:,:17])+1e-9).all()
