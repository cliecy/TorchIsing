import itertools

import pytest
import torch

from torchising.low_rank_search import solve_low_rank_search as search


def score(v, w, x, offset):
    # Independent definition using only the strict upper triangle.
    q = (v.double() @ v.double().mT).triu(1) + torch.diag_embed(w.double())
    y = x.double()
    return ((y @ q) * y).sum(-1) + offset[..., None]


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("strategy", ["single", "guided", "block"])
def test_exhaustive_and_contract(maximize, strategy):
    bits = torch.tensor(list(itertools.product([0.0, 1.0], repeat=6)))
    g = torch.Generator().manual_seed(72)
    v = torch.randn(2, 5, 6, generator=g, dtype=torch.double).mT
    w = torch.randn(2, 6, generator=g, dtype=torch.double)
    bias = torch.tensor([1.125, -12.25])
    exact = score(v, w, bits.expand(2, -1, -1), bias)
    starts = bits.expand(2, -1, -1).clone()
    state = torch.get_rng_state()
    out = search(
        v,
        w,
        offset=bias,
        maximize=maximize,
        strategy=strategy,
        dtype=torch.float64,
        num_replicas=len(bits),
        warm_start=starts,
        steps=19,
        refresh=7,
        device="cpu",
        seed=453,
    )
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(starts, bits.expand_as(starts))
    assert out.solutions.shape == (2, 64, 6)
    assert out.best_solution.shape == (2, 6)
    assert out.random_seed == 453
    assert 0 <= out.accepted_moves <= out.attempted_moves == 2 * 64 * 19
    assert out.runtime >= out.preprocessing_time > 0
    torch.testing.assert_close(
        score(v, w, out.solutions, bias), out.energies, atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        out.best_energy, exact.sort(descending=maximize).values[:, 0]
    )
    torch.testing.assert_close(out.best_solution, out.solutions[:, 0])
    assert torch.equal(out.energies, out.energies.sort(descending=maximize).values)


@pytest.mark.parametrize("maximize", [True, False])
def test_joint_move_escapes_strict_one_bit_trap(maximize):
    # At 00 both one-bit flips cost 1. The pair improves by 2.
    sign = 1 if maximize else -1
    v = [[2.0], [2.0 * sign]]
    w = [-sign, -sign]
    kw = dict(
        warm_start=[0, 0],
        init_rounds=0,
        num_replicas=1,
        steps=1,
        device="cpu",
        maximize=maximize,
    )
    assert search(v, w, strategy="single", **kw).best_energy.item() == 0
    out = search(v, w, strategy="guided", **kw)
    assert out.best_energy.item() == 2 * sign
    assert out.best_solution.tolist() == [1.0, 1.0]
    assert out.best_energy.ndim == 0


@pytest.mark.parametrize("initializer", ["fw", "projected"])
@pytest.mark.parametrize("maximize", [True, False])
def test_repeat_scale_and_offset(initializer, maximize):
    g = torch.Generator().manual_seed(8)
    v = torch.randn(19, 4, generator=g)
    w = torch.randn(19, generator=g)
    args = dict(
        num_replicas=5,
        steps=33,
        refresh=16,
        seed=12,
        initializer=initializer,
        order="cyclic",
        device="cpu",
        maximize=maximize,
    )
    out = search(v, w, **args)
    for c in (1.0, 2**-10, 2**12):
        other = search(v * c**0.5, w * c, offset=3 * c, **args)
        assert torch.equal(out.solutions, other.solutions)
        torch.testing.assert_close(out.energies + 3, other.energies / c)


def test_zero_linear_diagonal_and_batch_one():
    kw = dict(device="cpu", num_replicas=1, steps=7)
    assert search([[1e5]], [-0.25], warm_start=[1], **kw).best_energy == -0.25
    out = search(torch.zeros(1, 4, 3), torch.tensor([[1, -2, 3, -4]]), **kw)
    assert out.best_solution.tolist() == [[0, 1, 0, 1]]
    assert out.best_energy.shape == (1,)
    out = search([[0.0]], [0.0], offset=-3.5, warm_start=[1], **kw)
    assert out.best_solution.item() == 1 and out.best_energy == -3.5


@pytest.mark.parametrize(
    "kw",
    [
        dict(warm_start=[0, 0.5]),
        dict(warm_start=[1]),
        dict(warm_start=[[1, 0], [0, 1]]),
        dict(strategy="invalid"),
        dict(steps=-1),
        dict(refresh=0),
        dict(dtype=torch.int8),
        dict(initializer="bad"),
        dict(order="bad"),
        dict(offset=float("inf")),
    ],
)
def test_invalid(kw):
    with pytest.raises(ValueError):
        search([[1], [2]], [0, 0], num_replicas=1, device="cpu", **kw)


@pytest.mark.parametrize(
    "v,w", [([[]], [0]), ([[1]], []), ([[1]], None), ([[float("nan")]], [0])]
)
def test_invalid_shapes(v, w):
    with pytest.raises(ValueError):
        search(v, w, device="cpu")


def test_initialization_only():
    out = search(
        [[1], [2]],
        [1, 1],
        warm_start=[1, 0],
        device="cpu",
        steps=0,
        init_rounds=0,
        num_replicas=1,
    )
    assert out.accepted_moves == out.attempted_moves == 0
    assert out.solutions.tolist() == [[1, 0]]
    assert out.best_energy == 1


def needs_triton():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("needs CUDA capability >= 8")
    pytest.importorskip("triton")


@pytest.mark.parametrize("n,k", [(1, 1), (5, 7), (37, 16), (63, 65)])
@pytest.mark.parametrize("strategy", ["guided", "single", "block"])
def test_cuda_replay(n, k, strategy):
    needs_triton()
    g = torch.Generator().manual_seed(47)
    v = torch.randint(-2, 3, (2, n, k), generator=g)
    w = torch.randint(-2, 3, (2, n), generator=g)
    kw = dict(
        device="cuda",
        num_replicas=8,
        steps=39,
        refresh=17,
        seed=1234,
        strategy=strategy,
        maximize=n % 3 == 0,
        init_rounds=0,
        order="cyclic",
    )
    with torch.autocast("cuda"):
        a = search(v, w, backend="triton", **kw)
        b = search(v, w, backend="torch", **kw)
    assert a.accepted_moves == b.accepted_moves
    assert torch.equal(a.solutions, b.solutions)
    assert torch.equal(a.energies, b.energies)
    assert torch.equal(a.energies.cpu(), score(v, w, a.solutions.cpu(), torch.zeros(2)))


def test_cuda_memory_growth():
    needs_triton()

    def peak(n):
        v = torch.ones(n, 8, device="cuda")
        w = torch.zeros(n, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        search(v, w, device="cuda", num_replicas=8, steps=32, refresh=16)
        return torch.cuda.max_memory_allocated() - start

    peak(512)
    small, large = peak(8192), peak(32768)
    assert large < 6 * small
    assert large < 128 * 1024**2


def test_cpu_native_dispatch():
    pytest.importorskip("torchising._native")
    kw = dict(device="cpu", seed=7, num_replicas=2, steps=32)
    out = search([[1], [2]], [-1, -2], **kw)
    assert out.solver_metadata["strategy"] == "native_sa"
    assert out.solver_metadata["backend"] == "native"
    assert out.best_energy == -2
    warm = search([[1], [2]], [-1, -2], warm_start=[1, 0], **kw)
    assert warm.solver_metadata["backend"] == "torch"


@pytest.mark.parametrize("n,k", [(1024, 8), (1537, 3)])
def test_cuda_support(n, k):
    needs_triton()
    g = torch.Generator().manual_seed(17)
    v = torch.randint(-2, 3, (2, n, k), generator=g)
    w = torch.randint(-2, 3, (2, n), generator=g)
    kw = dict(
        device="cuda",
        maximize=True,
        seed=17,
        steps=0,
        init_rounds=12,
        num_replicas=9,
        backend="triton",
    )
    fused = search(v, w, **kw)
    eager = search(v, w, initializer="fw", **kw)
    assert fused.solver_metadata["fused_support"]
    assert torch.equal(fused.solutions, eager.solutions)
    assert torch.equal(fused.energies, eager.energies)


def test_huge_irrelevant_diagonal():
    out = search(
        [[1e25]],
        [-0.25],
        warm_start=[0],
        num_replicas=1,
        steps=1,
        init_rounds=0,
        device="cpu",
    )
    assert out.best_energy.item() == -0.25


@pytest.mark.parametrize("maximize", [True, False])
def test_guided_against_exhaustive_without_supplied_starts(maximize):
    v = torch.tensor([[2.0, 1], [3, -2], [1, 1], [-1, 2], [1, 3]])
    w = torch.tensor([3.0, 0, 2, -1, -2])
    x = torch.tensor(list(itertools.product([0.0, 1.0], repeat=5)))
    expected = score(v, w, x, torch.tensor(-0.25))
    out = search(
        v,
        w,
        offset=-0.25,
        strategy="guided",
        num_replicas=8,
        steps=20,
        seed=111,
        device="cpu",
        maximize=maximize,
    )
    assert out.best_energy == (expected.max() if maximize else expected.min())


def test_cyclic_coverage_spans_refresh():
    out = search(
        torch.zeros(17, 1),
        -torch.ones(17),
        device="cpu",
        num_replicas=1,
        steps=17,
        refresh=4,
        seed=6,
        strategy="single",
        warm_start=[0] * 17,
        init_rounds=0,
    )
    assert out.best_energy == -17


@pytest.mark.parametrize("order", ["random", "cyclic"])
@pytest.mark.parametrize("strategy", ["guided", "single", "block"])
def test_json_metadata_preserves_proposal_order(order, strategy):
    import json

    g = torch.Generator().manual_seed(7)
    v = torch.randn(3, 27, 5, generator=g)
    w = torch.randn(3, 27, generator=g)
    out = search(v, w, strategy=strategy, order=order, seed=19, device="cpu")
    metadata = json.loads(json.dumps(out.solver_metadata, allow_nan=False))
    assert metadata["order"] == order
    assert metadata["strategy"] == strategy
    assert (out.energies.diff(dim=1) >= 0).all()
