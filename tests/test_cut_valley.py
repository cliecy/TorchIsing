"""Tests for conditional chain DP and elite reheating."""

from itertools import product

import numpy as np
import pytest
import torch

from torchising._cut_chains import _paths
from torchising.cut_valley import ValleyCut, _contract, _score, _verify


def test_gauge():
    raw = (
        np.array([0, 1, 2, 0, 1, 4]),
        np.array([1, 0, 3, 2, 3, 4]),
        np.array([-2.0, 7.0, 1.0, -6.0, 4.0, 1.0]),
    )
    parents = np.array([[1, 0, 0, 0, 1], [0, 1, 0, 0, 1]], np.uint8)
    n, label, offset, g = _contract(raw, parents, np.zeros(5, bool))
    assert n == 3
    for bits in product((0, 1), repeat=n):
        y = np.array(bits)
        assert _score(raw, parents[0] ^ y[label]) == offset + _score(g, y)
    with pytest.raises(ArithmeticError):
        _verify(raw, parents[0], offset + 0.1)


def wheel(n):
    leaf = np.arange(2, n)
    return np.r_[leaf, leaf, leaf[1:], 0], np.r_[leaf * 0, leaf * 0 + 1, leaf[:-1], 1]


def test_residual_cycle():
    i, j = wheel(12)
    assert _paths((np.r_[i, 11], np.r_[j, 2], np.ones(len(i) + 1)), 12) is None


@pytest.fixture
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("cupy")


@pytest.mark.parametrize("n", [8, 11])
def test_cuda_batch_optimal_chain(gpu, n):
    i, j = wheel(n)
    w = np.random.default_rng(n).choice([-4.0, -2.0, 1.0, 2.5], len(i))
    opt = max(_score((i, j, w), np.array(x)) for x in product((0, 1), repeat=n))
    q = ValleyCut((i, j), w, n=n)
    out = q.step(-1)
    assert q.complete and out.best_energy.item() == opt
    out.best_solution.fill_(7)
    assert _score((i, j, w), q.step(2).best_solution.numpy()) == opt


@pytest.mark.parametrize("mode", ["valley", "ablate", "thermal"])
def test_cuda_archive(gpu, mode):
    raw = (
        np.array([0, 1, 1, 1, 2, 3, 3, 1]),
        np.array([1, 0, 2, 3, 3, 3, 0, 4]),
        np.array([7.0, -2.0, -0.5, 3.0, 1.0, 99.0, 1.0, np.nan]),
    )
    i, j, w = raw
    keep = np.isfinite(w)
    with torch.cuda.stream(torch.cuda.Stream()):
        q = ValleyCut((i, j), w, n=5, mask=keep, mode=mode)
        best = -np.inf
        for t in range(10):
            out = q.step(t)
            assert torch.cuda.current_stream().query()
            x = out.best_solution.numpy()
            assert out.best_energy.item() == w[keep & (x[i] != x[j])].sum() >= best
            best = out.best_energy.item()
            out.best_solution.fill_(7)


def test_cuda_edgeless(gpu):
    q = ValleyCut(([], []), [], n=1)
    for t in range(4):
        assert q.step(t).best_energy.item() == 0


def test_cuda_three_spokes(gpu):
    i, j = wheel(10)
    i, j = np.r_[i, 2, 9], np.r_[j, 0, 1]
    w = np.random.default_rng(892).choice([-1.0, 2.0, 4.0], len(i))
    opt = max(_score((i, j, w), np.array(x)) for x in product((0, 1), repeat=10))
    q = ValleyCut((i, j), w, n=10)
    assert q.step(7).best_energy.item() == opt and q.complete


def test_cuda_path_visits(gpu):
    # More than one batch. Each full boundary sweep includes a randomized
    # neighborhood of the incumbent after the first 4096 unique assignments.
    h, n = 14, 84
    i = np.arange(h, n)
    j = (i - h) % h
    w = np.where(i % 2, -2.0, 3.0)
    q = ValleyCut((i, j), w, n=n)
    assert q.step(1).best_energy.item() == w[w > 0].sum()
    assert not q.complete
    assert q.step(2).best_energy.item() == w[w > 0].sum()
    assert q.complete and q.stats["covered"] == 8192
