from unittest.mock import patch

import pytest
import torch

from torchising import low_rank_adaptive as ad
from torchising import low_rank_radial as rd
from torchising.low_rank_portfolio import PreparedPortfolio


def panel():
    v = torch.randn(3, 512, 24, generator=torch.Generator().manual_seed(0),
                    dtype=torch.double) / 24**0.5
    v[1, ::10] *= 4
    v[2, :, 1] = v[2, :, 0]
    v = (v * 2**18).round() / 2**18
    w = 0.5 * (v.square().sum(-1) - (v * v.sum(1, keepdim=True)).sum(-1))
    w[0] += .01
    w[1] = 1.
    return v, w


def test_dispatch_groups():
    v, w = panel()
    assert ad._routes(v, w, True)[0] == ["active", "radial", "aligned"]
    assert ad.PreparedLowRank._initial_groups["radial"] == "active"
    assert "radial" not in rd.PreparedRadial._initial_groups


@pytest.mark.parametrize("cls", [rd.PreparedRadial, PreparedPortfolio])
def test_cuda_dispatch(cls):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80+")
    pytest.importorskip("triton")
    v, w = panel()
    solo = cls(v[:1], w[:1], device="cuda").step()
    for order in ([0, 1], [1, 2, 0]):
        with patch.object(ad, "solve_low_rank_active", wraps=ad.solve_low_rank_active) as active, \
             patch.object(rd, "_proposals", wraps=rd._proposals) as guided:
            out = cls(v[order], w[order], device="cuda").step()
        assert active.call_count == guided.call_count == 1
        assert torch.equal(active.call_args.args[0].cpu(), v[:1])
        assert torch.equal(guided.call_args.args[0].cpu(), v[1:2])
        meta = out.solver_metadata
        assert meta["routes"][order.index(0)] == "active"
        assert order.index(0) not in meta["pending"]
        assert order.index(1) in meta["refined"]
        if 2 in order:
            assert order.index(2) in meta["refined"]
        if cls is rd.PreparedRadial:
            assert torch.equal(out.best_solution[order.index(0)], solo.best_solution[0])
        x = out.best_solution.double()
        z = x[..., None] * v[order]
        expected = (w[order]*x).sum(1) + (z[:, 1:]*z[:, :-1].cumsum(1)).sum((1, 2))
        torch.testing.assert_close(out.best_energy, expected)
