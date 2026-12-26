"""Correctness tests for the opt-in short CUDA cut search."""

import itertools

import numpy as np
import pytest
import torch

from torchising.cut_latency import QuickCut


@pytest.mark.parametrize(
    "i,w,n,mask",
    [
        ([1.0], [1], 2, None),
        ([1], [1], 1, None),
        ([0], [1], 32769, None),
        ([-1], [1], 5, [False]),
        ([0], [1], 1, [1]),
        ([0], [2**54 + 1], 2, None),
        ([0], [1j], 2, None),
        ([0], [np.nan], 2, None),
    ],
)
def test_bad_edges(i, w, n, mask):
    with pytest.raises(ValueError):
        QuickCut((i, [0]), w, n=n, mask=mask)


@pytest.fixture
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("cupy")


def test_cuda_mask_snapshot_and_signed_restarts(gpu):
    i = np.array([0, 1, 2, 2, 3, 0, 2])
    j = np.array([1, 0, 0, 1, 3, 2, 3])
    w = np.array([2**25 + 1.0, -(2**25), -1.25, 3.0, 1e20, 0.25, np.nan])
    active = np.isfinite(w)
    weights = w.copy()
    with torch.cuda.stream(torch.cuda.Stream()):
        q = QuickCut((i, j), weights, n=5, mask=active, offset=-0.25)
        weights.fill(0)

        def score(x):
            return w[active & (x[i] != x[j])].sum() - 0.25

        opt = max(score(np.array(b)) for b in itertools.product(range(2), repeat=5))
        for k in range(4):
            out = q.step(k)
            assert torch.cuda.current_stream().query()
            assert out.best_solution.dtype == torch.uint8
            assert out.best_solution.device.type == "cpu"
            assert out.best_energy.dtype == torch.float64
            assert out.best_energy.item() == score(out.best_solution.numpy()) == opt
            out.best_solution.fill_(7)


@pytest.mark.parametrize("n", [1, 513, 32768])
def test_cuda_empty(gpu, n):
    q = QuickCut(([], []), [], n=n)
    out = q.step(-1)
    assert out.best_energy.item() == 0
    assert out.best_solution.shape == (n,)


def test_cuda_color_limit(gpu):
    i, j = np.triu_indices(65, 1)
    with pytest.raises(ValueError, match="64"):
        QuickCut((i, j), np.ones(len(i)), n=65)


def test_cuda_star(gpu):
    j = np.arange(1, 4098)
    w = np.where(j % 2 == 0, 0.125, -9.5)
    q = QuickCut((j * 0, j), w, n=4100)
    assert q.step().best_energy.item() == 256.0


def test_cuda_coloring_and_incumbent(gpu):
    rng = np.random.default_rng(29)
    n = 2101
    i, j = rng.integers(n, size=(2, 22013))
    w = rng.choice([-5.0, 1.0, 3.0], size=len(i))
    q = QuickCut((i, j), w, n=n)
    order = q._data[4].cpu().numpy()
    assert sorted(order.tolist()) == list(range(n))
    labels = np.empty(n, dtype=int)
    for c, (pos, length, _) in enumerate(q._groups):
        labels[order[pos : pos + length]] = c
    assert np.all((i == j) | (labels[i] != labels[j]))
    previous = -np.inf
    for s in (8, 9, 10):
        out = q.step(s)
        bits = out.best_solution.numpy()
        value = out.best_energy.item()
        assert value == w[bits[i] != bits[j]].sum()
        assert value >= previous
        previous = value


def test_cuda_offset_parallel_terms(gpu):
    from math import fsum

    i, j = [0, 1, 0], [1, 0, 1]
    w = [1e16, 3.0, -2.0]
    q = QuickCut((i, j), w, n=2, offset=-1e16)
    for k in (0, 1):
        out = q.step(k)
        assert out.best_solution[0] != out.best_solution[1]
        assert out.best_energy.item() == fsum([-1e16, *w]) == 1.0
