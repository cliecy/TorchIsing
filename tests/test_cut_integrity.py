from itertools import product
from math import fsum
from unittest.mock import patch

import numpy as np
import pytest
import torch

from torchising._sparse_score import cut_proposals
from torchising.cut_latency import QuickCut
from torchising.cut_valley import ValleyCut, _score
from torchising.sparse_gpu_search import PreparedCut


CASES = [
    ([1, 1, 1, 1, 2], [1e16, 1., -1e16, 4., 2.]),
    ([1, 1, 1, 1, 2, 3], [1e16, 1., -1e16, 0., 2., 1.]),
    ([1, 2, 1, 1, 2], [1e16, 1., -1e16, 4., 2.]),
]


@pytest.mark.parametrize("j,w", CASES)
def test_folded_original(j, w):
    j = np.array(j)
    i = np.zeros_like(j)
    i[1], j[1] = j[1], 0
    for sign in (1, -1):
        raw = i, j, np.array(w) * sign
        folded = cut_proposals(*raw)
        for bits in product((0, 1), repeat=5):
            x = np.array(bits)
            selected = x[i] != x[j]
            assert _score(raw, x) == folded[selected].sum() == fsum(raw[2][selected])


@pytest.mark.parametrize("cls", [ValleyCut, QuickCut, PreparedCut])
def test_precision_limit(cls):
    for w in ([np.array(2**53+1), 1.], [torch.tensor(2**53+1), 1.],
              [1e16, 1.], [1., 2**-90]):
        with pytest.raises(ValueError):
            cls(([0, 0], [1, 2]), w, n=3)


@pytest.fixture
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("cupy")


@pytest.mark.parametrize("j,w", CASES)
def test_cuda_original(gpu, j, w):
    edges = [0]*len(j), j
    for cls in (ValleyCut, QuickCut, PreparedCut):
        job = cls(edges, w, n=5)
        for seed in (0, 2**32):
            r = job.solve(seed=seed % 2**32) if cls is PreparedCut else job.step(seed)
            x = r.best_solution.tolist()
            assert r.best_energy == fsum(a for b, a in zip(j, w) if x[0] != x[b])
            if cls is ValleyCut:
                assert job.complete and r.best_energy == fsum(w)


def test_cuda_retry(gpu):
    i = np.arange(14, 84)
    j = (i - 14) % 14
    w = np.where(i % 2, -2., 3.)
    job = ValleyCut((i, j), w, n=84)
    for seed in (3, 4):
        snapshot = job.turn, job.stats.copy(), job.stall, job.boundary, job.pool
        with patch("torchising.cut_valley._verify", side_effect=ArithmeticError):
            with pytest.raises(ArithmeticError):
                job.step(seed)
        assert snapshot == (job.turn, job.stats, job.stall, job.boundary, job.pool)
        assert not job.complete
        assert job.boundary is None or job.boundary.done == 4096
        assert job.step(seed).best_energy == w[w > 0].sum()
    assert job.complete


def test_cuda_partial_batch_rollback(gpu):
    job = ValleyCut(([0, 1], [1, 2]), [1, -2], n=3)
    bits = np.array([[0, 1, 1], [0, 1, 0]])
    with patch.object(ValleyCut, "_advance", return_value=(bits, [1., 42.])):
        with pytest.raises(ArithmeticError):
            job.step(0)
    assert not job.pool and job.turn == job.stall == 0 and job.stats == {}
    assert job.step(0).best_energy == 1.
