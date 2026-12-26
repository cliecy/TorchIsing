"""Candidate integrity in the joint FM move kernel."""

import itertools

import pytest
import torch

from torchising.low_rank_search import _torch_moves, solve_low_rank_search
from torchising.verification import verify_candidates


def gpu():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA SM80 or newer")
    pytest.importorskip("triton")


def cancellation():
    # In binary32, (1+d)(1-d) rounds to 1, but a fused subtraction
    # of 1 gives -2^-26. The two orders disagree on the winning slot.
    d = 2**-13
    v = torch.zeros((1, 8, 4), dtype=torch.double)
    v[0, 2, 0], v[0, 2, 2] = 1 + d, 1
    v[0, 3, 0], v[0, 3, 2] = 1 - d, -1
    w = torch.tensor(
        [[-8.0, 3 * 2**-27, 2**-25, 2**-27, 0, 0, 0, 0]], dtype=torch.double
    )
    x = torch.tensor([[[0.0, 1, 1, 1, 0, 0, 0, 0]]])
    return v, w, x


def test_cuda_one_move_near_tie():
    gpu()
    from torchising._low_rank_moves import run

    v, w, x = cancellation()
    bits = x.cuda()
    a = v.float().cuda()
    ids = torch.zeros(1, 1, 1, 2, dtype=torch.int32, device="cuda")
    threshold = torch.zeros(1, 1, 1, device="cuda")
    count = run(bits, bits @ a, a, w.float().cuda(), ids, threshold, -1, 8)
    assert count.item() == 1
    assert bits.tolist() == [[[1.0, 1, 0, 1, 0, 0, 0, 0]]]
    # Public reproducer with the same fixed move under CUDA Philox.
    out = solve_low_rank_search(
        v,
        w,
        device="cuda",
        seed=5,
        steps=1,
        init_rounds=0,
        num_replicas=1,
        warm_start=x,
    )
    assert torch.equal(out.solutions, bits)
    assert out.best_energy.item() == -8 + 4 * 2**-27


@pytest.mark.parametrize(
    "n,k", [(1, 1), (2, 4), (3, 8), (5, 3), (7, 5), (8, 4), (11, 7)]
)
@pytest.mark.parametrize("partners,strategy", [(1, "block"), (8, "guided")])
def test_cuda_repeated_indices_and_replay(n, k, partners, strategy):
    gpu()
    from torchising._low_rank_moves import run

    # All anchor/pivot combinations including wraparound, collisions, repeated
    # partner slots for N<8, rank padding, rejected and undone moves.
    g = torch.Generator().manual_seed(202)
    ids = torch.cartesian_prod(torch.arange(n), torch.arange(n)).to(torch.int32)
    ids = ids[None, :, None, :].repeat(2, 1, 6, 1)
    ids[:, :, 2:4] = ids[:, :, 2:4].flip(-1)
    x = torch.randint(2, (2, n * n, n), generator=g).float()
    v = torch.randint(-2, 3, (2, n, k), generator=g).float()
    w = torch.randint(-3, 4, (2, n), generator=g).float()
    t = (
        torch.tensor([-10000.0, -10000.0, 10000.0, 0.0, -10000.0, -10000.0])
        .expand(2, n * n, 6)
        .contiguous()
    )
    want, expected = _torch_moves(x.clone(), x @ v, v, w, ids, t, -1, strategy)
    actual = x.cuda()
    accepted = run(
        actual, (x @ v).cuda(), v.cuda(), w.cuda(), ids.cuda(), t.cuda(), -1, partners
    )
    assert torch.equal(actual.cpu(), want)
    assert torch.equal(accepted.cpu(), expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("strategy", ["guided", "single", "block"])
@pytest.mark.parametrize("maximize", [True, False])
def test_exhaustive_warm_and_sorted_originals(strategy, device, maximize):
    if device == "cuda":
        gpu()
    g = torch.Generator().manual_seed(308)
    v = torch.randn(2, 6, 5, dtype=torch.double, generator=g)
    # Dyadic rows make the first panel exactly balanced even after summation.
    v[0] = (v[0] * 16).round() / 16
    w = 0.5 * (v.square().sum(-1) - (v * v.sum(1, keepdim=True)).sum(-1))
    w[1] += 1e-7 * torch.randn(6, generator=g)
    bias = torch.tensor([0.25, -2.125], dtype=torch.double)
    warm = torch.tensor(list(itertools.product([0.0, 1.0], repeat=6))).expand(2, -1, -1)
    saved = warm.clone()
    options = {
        "offset": bias,
        "device": device,
        "seed": 236,
        "steps": 21,
        "refresh": 8,
        "init_rounds": 0,
        "dtype": torch.float32,
        "num_replicas": 64,
        "warm_start": warm,
        "strategy": strategy,
        "maximize": maximize,
    }
    result = solve_low_rank_search(v, w, **options)
    assert torch.equal(saved, warm)
    assert torch.equal(
        result.solutions, solve_low_rank_search(v, w, **options).solutions
    )
    x = result.solutions.cpu().double()
    assert ((x == 0) | (x == 1)).all()
    q = torch.triu(v @ v.mT, 1) + torch.diag_embed(w)

    def score(bits):
        return ((bits @ q) * bits).sum(-1) + bias[:, None]

    e = result.energies.cpu()
    torch.testing.assert_close(e, score(x), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        e[:, 0], score(saved.double()).sort(descending=maximize).values[:, 0]
    )
    assert torch.equal(e, e.sort(descending=maximize).values)
    assert torch.equal(result.best_solution, result.solutions[:, 0])


def test_domain_guard_remains_strict():
    v, w, x = cancellation()
    x[0, 0, 3] = -1
    with pytest.raises(ValueError, match="invalid candidate domain"):
        verify_candidates(x, V=v, linear=w)


def test_indistinguishable_scores_guard_remains_strict():
    # A one-bit linear change below the larger score's binary64 spacing.
    with pytest.raises(ValueError, match="indistinguishable"):
        verify_candidates([[1, 0], [1, 1]], V=[[0.0], [0.0]], linear=[1.0, 2.0**-60])


@pytest.mark.parametrize("case", range(5))
def test_cuda_reported_rank_four_fresh_and_reused(case):
    gpu()
    from benchmarks.low_rank_domain import FAILURES, LONG, inputs, check

    source, _, call = FAILURES[case]
    spec = LONG["rank4"]
    panel = inputs(spec, source)
    fresh = check(panel, spec, call, "cuda")
    reused = check(panel, spec, call, "cuda")
    assert "error" not in fresh, fresh
    assert "error" not in reused, reused
    assert fresh == reused
