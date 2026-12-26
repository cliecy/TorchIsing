import itertools

import numpy as np
import pytest
import torch

from torchising.sparse_gpu_search import PreparedCut, _graph, _partition, solve_maxcut


def test_partition_independent():
    groups = _partition(np.array([0, 2, 4, 6, 6]), np.array([1, 2, 0, 2, 0, 1]))
    assert sorted(itertools.chain.from_iterable(groups)) == list(range(4))
    for group in groups:
        assert len(set(group) & {0, 1, 2}) <= 1


@pytest.mark.parametrize(
    "i,w,mask",
    [
        ([-1], [1], None),
        ([2], [1], [False]),
        ([0.0], [1], None),
        ([0], [np.nan], None),
        ([0], [1], [1]),
        ([0], [1], []),
        ([0], [[1]], None),
        ([0], [], None),
        ([0], [1j], None),
    ],
)
def test_invalid(i, w, mask):
    with pytest.raises(ValueError):
        _graph((i, [1]), w, 2, mask)


def test_mask_and_snapshot():
    a = np.array([1.0, np.nan, 2.0])
    _i, _j, w = _graph(([0, 1, 1], [1, 0, 0]), a, 2, [True, False, True])
    a.fill(0)
    np.testing.assert_array_equal(w, [1, 2])


@pytest.fixture
def cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("cupy")
    pytest.importorskip("scipy")


@pytest.mark.parametrize("maximize", [True, False])
def test_cuda_sign_raw_offset_mask_and_stream(cuda, maximize):
    i = np.array([0, 1, 2, 1, 3, 0, 1, 3])
    j = np.array([1, 0, 2, 2, 2, 3, 2, 1])
    w = np.array([2**25 + 1.0, -(2**25), 1e20, -3.125, 2.0, 1.0, 0.5, np.nan])
    mask = np.arange(len(w)) < 7

    def value(x):
        return w[mask & (x[i] != x[j])].sum() + 0.125

    opt = (max if maximize else min)(
        value(np.array(b)) for b in itertools.product(range(2), repeat=4)
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        out = solve_maxcut(
            (i, j),
            w,
            n=4,
            mask=mask,
            seed=9,
            replicas=33,
            relax=5,
            sweeps=69,
            offset=0.125,
            maximize=maximize,
        )
        assert torch.cuda.current_stream().query()
    assert out.best_solution.device.type == "cpu"
    assert out.best_energy.dtype == torch.float64
    assert value(out.best_solution.numpy()) == out.best_energy.item() == opt
    assert out.runtime >= out.preprocessing_time > 0


def test_cuda_repeat_and_fusion(cuda):
    rng = np.random.default_rng(104)
    n = 701
    i, j = rng.integers(n, size=(2, 1901))
    w = rng.integers(-3, 4, size=len(i))
    problem = PreparedCut((i, j), w, n=n)
    for maximize in (False, True):
        kw = {"seed": 17, "sweeps": 64, "replicas": 16, "maximize": maximize}
        before = problem.solve(crossover=False, **kw)
        after = problem.solve(**kw)
        assert (after.best_energy - before.best_energy) * (1 if maximize else -1) >= 0
        assert torch.equal(after.best_solution, problem.solve(**kw).best_solution)
        x = after.best_solution.numpy()
        assert w[x[i] != x[j]].sum() == after.best_energy.item()


def test_cuda_empty_and_invalid_options(cuda):
    problem = PreparedCut(([], []), [], n=7)
    assert problem.solve(replicas=1, relax=0, sweeps=0).best_energy == 0
    for kw in ({"replicas": 0}, {"sweeps": -1}, {"offset": np.nan}, {"hot": 0}):
        with pytest.raises(ValueError):
            problem.solve(**kw)


def test_cuda_sparse_high_degree_memory(cuda):
    n = 100000
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    j = np.arange(1, 1025)
    result = solve_maxcut(
        (np.zeros_like(j), j), np.ones(len(j)), n=n, replicas=4, sweeps=6
    )
    assert result.best_energy.item() == 1024
    assert torch.cuda.max_memory_allocated() - start < 64 * 1024**2


def test_cuda_component_boundaries(cuda):
    """Exact two-parent oracle for disagreement, agreement and odd tails."""
    import cupy as cp

    from torchising.sparse_gpu_search import _pointers

    # Relative to all +, the second parent disagrees on vertex 0 and
    # component 2-3. Only vertex 0 profits. Complementing instead selects
    # vertex 4 (positive gain) but leaves vertex 1 (negative gain).
    p = PreparedCut(([0, 1, 2, 3], [1, 2, 3, 4]), [4, 1, 7, -5], n=5)
    x = torch.tensor(
        [[1, -1, 1], [1, 1, 1], [1, -1, 1], [1, -1, 1], [1, 1, 1]],
        dtype=torch.float32,
        device="cuda",
    )
    out = torch.empty_like(x)
    parent = torch.empty_like(x, dtype=torch.int32)
    gain = torch.empty_like(x, dtype=torch.float64)
    args = (
        *_pointers(*p._data[:3], x, out, parent, gain),
        np.int32(5),
        np.int32(3),
        np.int32(1),
    )
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        for phase in range(4):
            p.kernels[2]((1,), (256,), args + (np.int32(phase),))
    # The complemented comparison starts at parent 2, so flip gains
    # have reversed signs on every boundary edge.
    assert out.cpu().T.tolist() == [
        [-1, 1, 1, 1, 1],
        [-1, 1, -1, -1, -1],
        [1, 1, 1, 1, 1],
    ]


@pytest.mark.parametrize("r", [1, 33, 64])
def test_cuda_split_mixed_sign_star(cuda, r):
    j = np.arange(1, 514)
    w = np.where(j % 2 == 0, 2.0, -3.0)
    problem = PreparedCut((j * 0, j), w, n=515)
    for maximize, want in [(True, 512.0), (False, -771.0)]:
        result = problem.solve(maximize=maximize, replicas=r, sweeps=71, relax=2)
        assert result.best_energy.item() == want
