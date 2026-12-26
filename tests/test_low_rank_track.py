"""Incremental ownership, accuracy, restart and memory regression."""

import pytest
import torch

from torchising.low_rank_track import FactorTracker

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="CUDA SM80+",
)
pytest.importorskip("triton")


def panel(n=2037, k=8, b=3):
    g = torch.Generator().manual_seed(451112)
    return torch.randn((b, n, k), generator=g) / k**0.5, torch.randn(b, n, generator=g)


def score(v, w, x):
    a = v.double() * x[..., None]
    return (x * w.double()).sum(-1) + (a[..., 1:, :] * a.cumsum(-2)[..., :-1, :]).sum(
        (-1, -2)
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_storage_and_recovery(dtype):
    v, w = (x.to("cuda", dtype) for x in panel())
    a = FactorTracker(v, seed=7)
    b = FactorTracker(v.clone(), seed=7)
    saved = v.clone()
    v.fill_(0)
    first = a.step(w)
    other = b.step(w)
    assert torch.equal(first.best_solution, other.best_solution)
    assert first.best_solution.device.type == "cpu"
    first.best_solution.zero_()
    first.best_energy.fill_(-1)
    old = w.clone()
    for bad in [w * torch.nan, w + 2**24, w[0], w.int()]:
        with pytest.raises(ValueError):
            a.step(bad)
    for opts in [{"offset": float("inf")}, {"warm_start": w}, {"offset": [1, 2]}]:
        with pytest.raises(ValueError):
            a.step(w, **opts)
    w.add_(1e-6)
    nxt = a.step(w)
    ref = b.step(old + 1e-6)
    assert nxt.solver_metadata["iteration"] == 1
    assert torch.equal(nxt.best_solution, ref.best_solution)
    assert torch.equal(nxt.best_energy, ref.best_energy)
    assert (
        nxt.best_energy <= score(saved, w, other.best_solution.cuda()).cpu() + 1e-8
    ).all()
    z = a.step(w)
    assert z.solver_metadata["reused_projection"]
    assert z.solver_metadata["dual_passes"] == 0
    y = a.step(-w, offset=0.625, warm_start=1 - z.best_solution)
    assert y.solver_metadata["dual_passes"] == 8
    assert (
        y.best_energy
        <= score(saved, -w, 1 - z.best_solution.cuda()).cpu() + 0.625 + 1e-8
    ).all()
    torch.testing.assert_close(
        score(saved, -w, y.best_solution.cuda()).cpu() + 0.625,
        y.best_energy,
        atol=1e-9,
        rtol=1e-12,
    )


def test_ties_bias_and_error_atomicity(monkeypatch):
    v, w = panel(n=19, k=3, b=1)
    v = v[0] * 0
    w = w[0].double()
    a = FactorTracker(v)
    r = a.step(w, offset=1e28)
    assert torch.equal(r.best_solution, w < 0)
    with monkeypatch.context() as mp:

        def boom(*args):
            raise RuntimeError("failed rescore")

        mp.setattr(a, "_select", boom)
        with pytest.raises(RuntimeError):
            a.step(-w)
    t = a.step(-w)
    assert t.solver_metadata["iteration"] == 1
    assert torch.equal(t.best_solution, w > 0)
    assert t.best_energy.shape == ()


def test_spectral_and_periodic():
    v, w = panel(k=17)
    v[:, :, 1] = v[:, :, 2]
    p = FactorTracker(v)
    for i in range(5):
        r = p.step(w)
        assert r.solver_metadata["spectral"]
        torch.testing.assert_close(score(v, w, r.best_solution), r.best_energy)
    assert r.solver_metadata["dual_passes"] == 2


def test_limits_and_bad_factors(monkeypatch):
    v, _ = panel()
    for a in [v * torch.nan, v.long(), v[:, :15], v[:, :1].expand(3, 2**20 + 1, 8)]:
        with pytest.raises(ValueError):
            FactorTracker(a)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (0, 0))
    with pytest.raises(MemoryError):
        FactorTracker(v)


def test_short_last_tile_and_steady_memory():
    v, w = panel(n=8193, k=32)
    p = FactorTracker(v)
    p.step(w)
    p.step(w)
    start = torch.cuda.memory_allocated()
    for i in range(10):
        r = p.step(w + i * 0.001)
        torch.testing.assert_close(
            r.best_energy, score(v, w + i * 0.001, r.best_solution)
        )
    assert torch.cuda.memory_allocated() <= start + 1024**2


def test_alias_and_late_failure(monkeypatch):
    # V, w and warm_start share storage. No input or previous answer may
    # become a mutable view into the cached proposal or linear term.
    from torchising import low_rank_track as track

    v, _ = panel(n=577, k=8, b=2)
    v = v.cuda()
    v[..., 0] = (v[..., 0] > 0).float()
    w, warm = v[..., 1], v[..., 0]
    snapshot = v.clone()
    a, b = FactorTracker(v, seed=73), FactorTracker(snapshot, seed=73)
    first = a.step(w, warm_start=warm)
    b.step(snapshot[..., 1], warm_start=snapshot[..., 0])
    assert torch.equal(v, snapshot)
    v.zero_()
    first.best_solution.fill_(7)
    first.best_energy.fill_(torch.nan)
    with monkeypatch.context() as mp:
        def fail(*args):
            raise ValueError("failed final offset audit")

        mp.setattr(track, "_offset_scores", fail)
        with pytest.raises(ValueError, match="offset audit"):
            a.step(snapshot[..., 1])
    next_w = snapshot[..., 1] + 1e-5
    got, expected = a.step(next_w), b.step(next_w)
    assert got.solver_metadata["iteration"] == 1
    assert got.solver_metadata["seed"] == expected.solver_metadata["seed"]
    assert torch.equal(got.best_solution, expected.best_solution)
    assert torch.equal(got.best_energy, expected.best_energy)
