"""CPU and portable arithmetic regressions for large ambiguous FM pools."""

from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest
import torch

from torchising import _fm_exact as exact
from torchising.low_rank_active import solve_low_rank_active
from torchising.verification import rerank_candidates, verify_candidates


def prefix(v, w, x, bias):
    """Independent pair accumulation using exclusive FP64 prefixes."""
    total = float(bias)
    carry = np.zeros(v.shape[-1])
    for i in range(0, len(w), 4096):
        take = x[i : i + 4096].astype(bool)
        rows = v[i : i + 4096][take].astype(np.float64)
        total += w[i : i + 4096][take].sum(dtype=np.float64)
        if len(rows):
            sums = np.cumsum(rows, axis=0)
            total += carry @ sums[-1] + np.sum(rows[1:] * sums[:-1])
            carry += sums[-1]
    return total


@pytest.mark.parametrize("k", [8, 32])
def test_active_large_gaussian_cpu(k):
    rng = np.random.default_rng(673)
    v = rng.standard_normal((8, 131072, k), dtype=np.float32) * np.float32(
        1 / np.sqrt(k)
    )
    w = rng.standard_normal(v.shape[:2], dtype=np.float32)
    bias = np.arange(8) - 1.75
    result = solve_low_rank_active(
        torch.from_numpy(v),
        torch.from_numpy(w),
        offset=torch.from_numpy(bias),
        device="cpu",
        seed=99083,
        num_replicas=16,
        rounds=10,
        sweeps=3,
        memory_rows=1,
        return_fp64=True,
    )
    x = result.best_solution.numpy()
    assert x.shape == w.shape and ((x == 0) | (x == 1)).all()
    expected = [prefix(*a) for a in zip(v, w, x, bias)]
    np.testing.assert_allclose(
        result.best_energy.numpy(), expected, atol=1e-10, rtol=1e-12
    )


def oracle(v, w, x):
    rows = [i for i, bit in enumerate(x) if bit]
    total = sum(Fraction(w[i]) for i in rows)
    for i, j in combinations(rows, 2):
        total += sum(Fraction(a) * Fraction(b) for a, b in zip(v[i], v[j]))
    return float(total)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64])
def test_direct_pairs_with_shared_and_residual_columns(dtype):
    g = torch.Generator().manual_seed(7102)
    x = torch.randint(2, (2, 5, 22), generator=g)
    x[:, :, :7] = 1
    x[:, -1] = x[:, 0]
    v = torch.randn(2, 22, 35, generator=g, dtype=torch.double)
    w = torch.randn(2, 22, generator=g, dtype=torch.double)
    if dtype == torch.int64:
        v = (v * 2**55).long()
        v[:, 0, 0] = torch.iinfo(dtype).min
        w = (w * 2**54).long()
    else:
        v *= 2.0 ** torch.randint(-19, 29, v.shape, generator=g).double()
    v, w = v.to(dtype), w.to(dtype)
    expected = [
        [oracle(a, b, z) for z in pool]
        for a, b, pool in zip(v.tolist(), w.tolist(), x.tolist())
    ]
    assert verify_candidates(x, V=v, linear=w).tolist() == expected
    for maximize in [False, True]:
        r = rerank_candidates(x, V=v, linear=w, maximize=maximize, offset=[1e99, -1e99])
        assert r.indices.tolist() == [
            sorted(range(5), key=row.__getitem__, reverse=maximize) for row in expected
        ]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tile_overflow_boundary(dtype):
    # 2**15 products of (2**24-1)**2 just fit int64. Include a tail.
    value = float(
        torch.nextafter(torch.tensor(2.0, dtype=dtype), torch.tensor(1.0, dtype=dtype))
    )
    n = exact.TILE + 3
    v = torch.full((n, 1), value, dtype=dtype)
    bits = torch.ones(1, 1, n)
    expected = float(Fraction(value) ** 2 * (n * (n - 1) // 2))
    assert exact.scores(v[None], None, bits).item() == expected


def test_distinct_repeated_ties_and_masks(monkeypatch):
    n, k = 8193, 16
    v = torch.ones(n, k)
    bits = torch.ones(128, n, dtype=torch.uint8)
    bits[::2, 0] = 0
    bits[1::2, -1] = 0
    # The two masks have n-2 common positions and two distinct residuals.
    monkeypatch.setattr(exact, "WORK", n * k)
    score = (n - 1) * (n - 2) // 2 * k
    r = rerank_candidates(bits, V=v, offset=-score)
    assert r.indices.tolist() == list(range(len(bits)))
    assert r.energies.eq(0).all()
    monkeypatch.setattr(exact, "WORK", n * k - 1)
    with pytest.raises(ValueError, match="work limit"):
        verify_candidates(bits, V=v)
    mask = torch.arange(len(bits)) % 2 == 0
    bits[~mask] = 3
    out = verify_candidates(bits, V=v, mask=mask, offset=-score)
    assert out[mask].eq(0).all() and out[~mask].isnan().all()


@pytest.mark.parametrize("sign", [-1, 1])
def test_extreme_offsets_subnormal_and_limits(sign):
    tiny = sign * 2.0**-1074
    bits = torch.ones(1, 136)
    v = torch.zeros(136, 2, dtype=torch.double)
    v[0, 0], v[-1, 0] = tiny, 1.0
    w = torch.zeros(136, dtype=torch.double)
    w[0] = float(2**60)
    assert verify_candidates(bits, V=v, linear=w, offset=-float(2**60)).item() == tiny
    v[-1, 0] = 0.5
    with pytest.raises(ValueError, match="underflow"):
        verify_candidates(bits, V=v)
    v[0, 0], v[-1, 0] = sign * 2.0**700, 2.0**600
    with pytest.raises(ValueError, match="outside"):
        verify_candidates(bits, V=v)
    v[0, 1], v[-1, 1] = -v[0, 0], v[-1, 0]
    assert verify_candidates(bits, V=v).item() == 0
    v[0, 0] = float("inf")
    with pytest.raises(ValueError):
        verify_candidates(bits * 0, V=v)


@pytest.mark.parametrize("maximize", [True, False])
def test_unrepresentable_distinct_scores_and_best(maximize):
    v = torch.zeros(200, 1)
    w = torch.zeros(200, dtype=torch.double)
    w[0], w[1] = 1.0, 2.0**-58
    bits = torch.ones(4, 200)
    bits[1::2, 1] = 0
    with pytest.raises(ValueError, match="indistinguishable"):
        rerank_candidates(bits, V=v, linear=w, maximize=maximize)
    rank = rerank_candidates(
        bits, V=v, linear=w, maximize=maximize, _best_only=maximize
    )
    assert rank.indices[0] == (0 if maximize else 1)


def test_fast_path_untouched(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("ordinary scores should stay on the fast path")

    monkeypatch.setattr("torchising.verification._exact_factor_scores", fail)
    x = torch.arange(7)[None, :] < torch.arange(2, 8)[:, None]
    assert verify_candidates(x, V=torch.ones(7, 1)).tolist() == [1, 3, 6, 10, 15, 21]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("delta", [-1, 0, 1])
@pytest.mark.parametrize("sign", [-1, 1])
def test_same_bin_saturation(dtype, delta, sign):
    info = torch.finfo(dtype)
    n = 32768 + delta
    for val in [info.max, info.tiny * (1 - info.eps), info.tiny * info.eps]:
        value = val * sign
        matrix = torch.full((n, 1), value, dtype=dtype)
        integer = Fraction(value) * (1 << 1074)
        assert integer.denominator == 1
        sums, sq = exact._accumulate(matrix, np.arange(n), True)
        assert sums == [n * integer.numerator]
        assert sq == n * integer.numerator**2
        if delta == 1:
            with pytest.raises(ValueError, match="tile"):
                exact._moments(matrix, True)


def test_capacity_without_large_allocation():
    # This private entry is tested before bitset expansion.
    x = torch.zeros(1, 1, 1).expand(1, 513, 131072)
    with pytest.raises(ValueError, match="workspace"):
        exact.scores(torch.ones(1, 1, 1).expand(1, 131072, 1), None, x)


def test_integer_unsigned_extremes():
    v = torch.from_numpy(np.full((132, 1), 2**64 - 1, dtype=np.uint64))
    x = torch.ones(1, 132)
    assert verify_candidates(x, V=v).item() == float(132 * 131 // 2 * (2**64 - 1) ** 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("where", ["cpu", "cuda"])
def test_cuda_duplicate_ties_and_batch_offset(where):
    n, k = 16385, 32
    v = torch.ones(2, n, k, device=where)
    bits = torch.ones(2, 18, n, dtype=torch.uint8, device="cuda")
    bits[:, ::2, 0] = 0
    bits[:, 1::2, 1] = 0
    expected = (n - 1) * (n - 2) // 2 * k
    w = torch.zeros(2, n, dtype=torch.double)
    w[1, -1] = 2.0**-60
    out = rerank_candidates(bits, V=v, linear=w, offset=[-expected, -expected])
    assert out.energies[0].eq(0).all() and out.energies[1].eq(2.0**-60).all()
    assert out.indices.cpu().tolist() == [list(range(18))] * 2
