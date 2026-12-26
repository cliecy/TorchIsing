from fractions import Fraction

import numpy as np
import pytest
import torch

from torchising._dense_exact import _BLOCK, _UNIT, ScreenedDense, _units
from torchising.dense_anytime import solve_dense_anytime


def test_exponent_bins():
    g = np.random.default_rng(331)
    x = g.integers(0, 2**64, size=8000, dtype=np.uint64).view(np.float64)
    x = x[np.isfinite(x)]
    assert _units(x) == sum(map(Fraction, x)) * _UNIT
    for v in [5e-324, np.finfo(float).max, -1.9999999999999998]:
        assert _units(np.full(_BLOCK, v)) == Fraction(float(v)) * _BLOCK * _UNIT
    for bad in [
        np.zeros(_BLOCK + 1),
        np.array([np.inf]),
        np.array([np.nan]),
        np.zeros(2, "f"),
    ]:
        with pytest.raises(ValueError):
            _units(bad)


@pytest.mark.parametrize("n", [9, 512, 513, 1024, 4096])
@pytest.mark.parametrize("power", [-500, 0])
@pytest.mark.parametrize("sign", [-1, 1])
def test_padded(n, power, sign):
    a = torch.zeros((n, n), dtype=torch.double)
    step = min(n, _BLOCK // n)
    u = sign * 2.0**power
    a[0, 0] = u * 2**44
    a[-1, -1] = u * 2**-10
    a[step - 1, 0] = u * 2**-13
    a[0, step - 1] = -u * 2**-13
    x = torch.ones((2, n), dtype=torch.int8)
    x[0, -1] = 0
    bias = -a[0, 0]
    m = ScreenedDense(a, None, bias, a.abs().sum().item(), row_mass=a.abs().sum(1))
    prior = m.best(x[:1], sign > 0)
    for p in [None, prior]:
        bits, key = m.best(x, sign > 0, p)
        assert torch.equal(bits, x[1])
        assert m.value(key) == float(Fraction(u) * Fraction(1, 1024))
        assert m.best(x.flip(0), sign > 0, (bits, key))[1] == key


def test_asymmetric_spin_and_field():
    n = 513
    q = torch.zeros(n, n, dtype=torch.double)
    q[0, -1] = 2**44
    q[-1, 0] = 2**-10
    h = torch.zeros(n, dtype=torch.double)
    h[-1] = -(2**44)
    x = torch.ones((2, n), dtype=torch.int8)
    x[0, -1] = -1
    m = ScreenedDense(q, h, q.new_tensor(0), 2**45)
    bits, key = m.best(x, True)
    assert torch.equal(bits, x[1])
    assert m.value(key) == 2**-10
    # Only zero-field global reversal is equivalent.
    q.zero_()
    q[0, -1] = 1.0
    h.zero_()
    m = ScreenedDense(q, h, q.new_tensor(0), 1.0)
    x[0] = -x[1]
    assert torch.equal(m.best(x, True)[0], x[0])
    assert m.promotions == 0
    h[0] = 2**-60
    m = ScreenedDense(q, h, q.new_tensor(0), 1.0)
    assert torch.equal(m.best(x, True)[0], x[1])
    assert m.promotions == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("stabilize", [True, False])
def test_review_513(sign, stabilize):
    q = torch.zeros(513, 513, dtype=torch.double)
    q[0, 0], q[1, 1] = sign * 2**44, sign * 2.0**-10
    it = solve_dense_anytime(
        q,
        offset=-q[0, 0],
        warm_start=torch.ones(513),
        maximize=sign > 0,
        stabilize=stabilize,
        seed=431829,
    )
    for _ in range(2):
        bits, e = next(it)
        assert bits[:2].tolist() == [1, 1]
        assert e == sign * 2.0**-10


def test_dense_tail_and_reversed_order():
    # Noncontiguous input, one full 511-row slab and a partial last slab.
    n = 513
    q = torch.ones(n, n, dtype=torch.double).T
    q[::2] *= -1
    q[-1] = 0
    q[-1, -1] = 2.0**-100
    x = torch.ones(2, n, dtype=torch.int8)
    x[0, -1] = 0
    m = ScreenedDense(q, None, q.new_tensor(0.0), q.abs().sum().item())
    a, k = m.best(x, True)
    assert a[-1] and m.value(k) == 2.0**-100
    b, k = m.best(x.flip(0), False)
    assert not b[-1] and m.value(k) == 0
    assert m.promotions == 1


def test_trace_offset_and_unselected_mass():
    q = torch.zeros(513, 513, dtype=torch.double)
    q[0, 0], q[1, 1] = 2.0**60, 1.0
    x = torch.zeros(1, 513)
    x[0, 1] = 1
    m = ScreenedDense(q, None, q.new_tensor(0.25), 2.0**60, row_mass=q.abs().sum(1))
    assert m.value(m.best(x, True)[1]) == 1.25 and not m.promotions
    d = torch.tensor([2.0**60, -(2.0**60), 2.0**-90], dtype=torch.double)
    q.zero_()
    m = ScreenedDense(q, x[0].double(), q.new_tensor(-1.0), 1.0, diagonal=d)
    assert m.value(m.best(torch.ones_like(x), True)[1]) == 2.0**-90


def test_noncontiguous_active_rows_across_slabs():
    n = 2048
    q = torch.zeros(n, n, dtype=torch.double)
    # More than 128 nonconsecutive active rows. Every selected row is
    # dense, including a final partial slab with the decisive directed bit.
    q[::13, ::2] = 1.0
    q[::13, 1::2] = -1.0
    q[-1, 0] = 2.0**-80
    x = torch.ones((2, n), dtype=torch.int8)
    x[0, -1] = 0
    q[::13, -2:] = 0
    masses = torch.linalg.vector_norm(q, ord=1, dim=1)
    m = ScreenedDense(q, None, q.new_tensor(0.0), masses.sum().item(), row_mass=masses)
    bits, key = m.best(x, True)
    assert bits[-1] and m.value(key) == float(Fraction(1, 2**80))
    assert m.promotions == 1
