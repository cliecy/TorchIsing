"""Check active FM selection on original coefficients and sliced batches."""

from types import SimpleNamespace

import pytest
import torch

import torchising.low_rank_active as active

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [None, 2])
def test_cross_terms_survive_disparate_factor_scales(device, rows):
    v = [[1e9], [1e-9]]
    w = [-0.3, -0.3]
    opts = dict(device=device, warm_start=[1, 1], memory_rows=rows, sweeps=0)
    a = active.solve_low_rank_active(v, w, maximize=True, **opts)
    assert a.best_energy.item() == pytest.approx(0.4)
    assert a.best_solution.tolist() == [1, 1]
    b = active.solve_low_rank_active(v, w, prefix=True, **opts)
    assert b.best_energy.item() == pytest.approx(-0.3)
    assert b.best_solution.sum() == 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n,k", [(1, 1), (129, 5), (4099, 3), (13, 65)])
def test_score_original_tensors(device, n, k):
    rng = torch.Generator().manual_seed(317)
    v = torch.randn(3, k, n, generator=rng, dtype=torch.double).mT
    w = torch.randn(3, n, generator=rng, dtype=torch.double)
    x = torch.randint(2, (3, n, 4), generator=rng).mT.float()
    # Streaming scalar reference per bit, independent of reduction order.
    z = torch.zeros(3, 4, k, dtype=torch.double)
    expected = torch.zeros(3, 4, dtype=torch.double)
    for i in range(n):
        expected += x[:, :, i] * (w[:, i, None] + (z * v[:, None, i]).sum(2))
        z += x[:, :, i, None] * v[:, None, i]
    actual = active._scores(v.to(device), w.to(device), x.to(device), 2)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-10, rtol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [None, 2])
def test_rank_every_replica_before_offset(monkeypatch, device, rows):
    # Both reduced solutions look equal after FP32 conversion. Even FP64
    # cannot distinguish their costs after the large offset is added.
    def reduced(a, costs, **kw):
        sol = torch.eye(2, device=device)[None].expand(len(a), -1, -1)
        return SimpleNamespace(
            solutions=sol, best_solution=sol[:, 0], accepted_moves=0, attempted_moves=0
        )

    monkeypatch.setattr(active, "solve_low_rank_search", reduced)
    v = torch.full((5, 2, 1), 2.0, dtype=torch.double)
    w = torch.tensor([[-1.0, -1.0 - 1e-9]], dtype=torch.double).expand(5, -1)
    out = active.solve_low_rank_active(
        v, w, rounds=0, num_replicas=2, offset=1e20, device=device, memory_rows=rows
    )
    assert out.best_solution.tolist() == [[0, 1]] * 5
    # Make 11 strictly better than all replicas to exercise the incumbent.
    out = active.solve_low_rank_active(
        v * 0, w, rounds=0, num_replicas=2, device=device, memory_rows=rows
    )
    assert out.best_solution.tolist() == [[1, 1]] * 5


@pytest.mark.parametrize("device", DEVICES)
def test_preserve_support_starts_and_warm(device):
    v = torch.tensor([[[2.0], [-2.0]]], device=device)
    w = torch.tensor([[1.0, 1.0 + 1e-9]], dtype=torch.double, device=device)
    starts = torch.eye(2, device=device)[None]
    best, score, _ = active._support(
        v, torch.full_like(w.float(), -20), starts, 9, True, v, w, 1
    )
    assert best.tolist() == [[0, 1]] and score.item() == w[0, 1].item()
    out = active.solve_low_rank_active(
        [[2.0], [2.0]],
        [-1.0, -1.0 - 1e-9],
        device=device,
        sweeps=0,
        rounds=0,
        warm_start=[0, 1],
        offset=1e20,
        memory_rows=1,
    )
    assert out.best_solution.tolist() == [0, 1]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "maximize,prefix", [(False, False), (False, True), (True, False)]
)
def test_partial_chunk_replays_batch(device, maximize, prefix):
    rng = torch.Generator().manual_seed(131)
    v = torch.randn(5, 117, 3, dtype=torch.double, generator=rng)
    w = torch.randn(5, 117, dtype=torch.double, generator=rng)
    warm = (w > 0).float()
    before = [t.clone() for t in (v, w, warm)]
    opts = dict(
        maximize=maximize,
        prefix=prefix,
        device=device,
        active_size=11,
        seed=54,
        num_replicas=3,
        refinements=2,
        warm_start=warm,
    )
    a = active.solve_low_rank_active(v, w, **opts)
    for _ in range(2):
        b = active.solve_low_rank_active(v, w, memory_rows=2, **opts)
        assert torch.equal(a.solutions, b.solutions)
        assert torch.equal(a.energies, b.energies)
        assert (
            a.solver_metadata["allocated_rows"] == b.solver_metadata["allocated_rows"]
        )
    assert all(torch.equal(x, y) for x, y in zip(before, (v, w, warm), strict=True))


@pytest.mark.parametrize("rows", [0, -1, True, 0.5])
def test_bad_rows(rows):
    with pytest.raises(ValueError):
        active.solve_low_rank_active([[0]], [0], memory_rows=rows, device="cpu")
