"""Optional rank curvature and the public CPU candidate hook."""

import itertools

import pytest
import torch

from torchising.low_rank_fit import curvature_candidates
from torchising.recommend import solve


def call(v, w, **kwargs):
    return solve(V=v, linear=w, device="cpu", strategy=curvature_candidates, **kwargs)


def score(v, w, x):
    return sum(
        float(w[i]) * x[i] + sum(float(v[i] @ v[j]) * x[i] * x[j] for j in range(i))
        for i in range(len(w))
    )


def test_rank_curvature_no_native(monkeypatch):
    v = torch.tensor(
        [[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]], dtype=torch.double
    )
    w = torch.full((4,), -1.0)

    def fail(*args):
        raise AssertionError("unexpected fallback")

    monkeypatch.setattr("torchising.low_rank_fit._anneal", fail)
    result = call(v, w, offset=7.0)
    assert result.best_solution.tolist() == [1] * 4
    assert result.best_energy.item() == -2.0


def test_balanced_row_fallback_and_warm(monkeypatch):
    v = torch.tensor([[[1.0], [-1.0]], [[1.0], [1.0]]], dtype=torch.double)
    w = torch.tensor([[-1.0, -1.0], [-0.5, -0.5]])
    calls = []

    def fake(a, b, seed):
        calls.append((a.shape, seed))
        return torch.zeros_like(b)

    monkeypatch.setattr("torchising.low_rank_fit._anneal", fake)
    result = call(v, w, warm_start=[[0, 0], [1, 0]], offset=[7.0, 3.0], seed=88)
    assert calls == [((1, 2, 1), 88)]
    assert result.best_solution.tolist() == [[1, 1], [1, 0]]
    assert result.best_energy.tolist() == [4.0, 2.5]


def test_native_seed_and_exhaustive_warm():
    pytest.importorskip("torchising._native")
    g = torch.Generator().manual_seed(5136)
    v = torch.randn(3, 9, 3, generator=g, dtype=torch.double)
    v[1, :, 2] *= 300
    v[2] = 0.0
    w = torch.randn(3, 9, generator=g, dtype=torch.double)
    w[0] = 0.5 * (v[0].square().sum(1) - v[0] @ v[0].sum(0))
    opt = []
    for a, b in zip(v, w):
        opt.append(
            min((score(a, b, x), x) for x in itertools.product((0, 1), repeat=9))
        )
    warm = torch.tensor([x for _, x in opt])
    out = call(v, w, warm_start=warm, seed=5)
    assert out.best_energy.tolist() == pytest.approx([e for e, _ in opt], abs=1e-9)
    assert torch.equal(
        call(v, w, seed=6).best_solution, call(v, w, seed=6).best_solution
    )


def test_unsupported_scope():
    with pytest.raises(ValueError, match="minimization"):
        call(torch.ones(3, 2), torch.zeros(3), maximize=True)
    with pytest.raises(ValueError, match="32"):
        call(torch.ones(3, 33), torch.zeros(3))
