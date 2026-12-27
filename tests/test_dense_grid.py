from fractions import Fraction
import pytest
import torch
from torchising._dense_grid import certified
from torchising._dense_exact import ScreenedDense

devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("spin", [True, False])
@pytest.mark.parametrize("maximize", [True, False])
@pytest.mark.parametrize("power", [-500, 0, 450])
def test_unbiased(device, spin, maximize, power):
    n = 64
    a = torch.zeros(n, n, dtype=torch.double, device=device)
    a[0, 1], a[1, 0], a[3, 4] = 1.5, -0.5, 2**-26
    h = a.new_zeros(n) if spin else None
    if spin:
        h[1] = -1.0
    else:
        a[0, 0] = -1.0
    a.mul_(2.0**power)
    if spin:
        h.mul_(2.0**power)
    bias = a.new_tensor(2.0**800)
    m = ScreenedDense(a, h, bias, 4.0 * 2.0**power)
    x = a.new_ones(4, n)
    x[1, 3] = x[2, 4] = -1 if spin else 0
    x[3, -1] = -1 if spin else 0
    entries = [(i, j, Fraction(a[i, j].item())) for i, j in a.nonzero().tolist()]

    def oracle(row):
        return sum(v * row[i] * row[j] for i, j, v in entries) + (
            Fraction(h[1].item()) * row[1] if spin else 0
        )

    for pool in (x, x.flip(0)):
        keys = [oracle(row) for row in pool.int().tolist()]
        i = (max if maximize else min)(range(len(keys)), key=keys.__getitem__)
        bits, key = m.best(pool, maximize)
        assert torch.equal(bits, pool[i].cpu()) and key == keys[i]
        assert m.value(key) == float(bias) and m.certifications
        assert torch.equal(m.best(pool.flip(0), maximize, (bits, key))[0], bits)


@pytest.mark.parametrize("device", devices)
def test_grid_limits(device):
    a = torch.eye(513, dtype=torch.double, device=device)
    h = a[0].clone()
    assert certified(a, h)
    for v in (5e-324, 2.0**-80, float("inf"), float("nan"), 2.0**1000):
        for t in (a[0], h):
            t[-1] = v
            assert not certified(a, h)
            t[-1] = 0
    assert not certified(a.T, h)
    assert not certified(a.int(), None)
    assert not certified(a.new_zeros(1, 2).expand(8193, 2), None)
    # 513**2+513 terms need 19 bits, leaving 34. Largest is 1.
    a[0, -1] = 2.0**-33
    assert certified(a, h)
    a[0, -1] = 2.0**-34
    assert not certified(a, h)


@pytest.mark.parametrize("device", devices)
def test_subnormal_and_recheck(device):
    a = torch.zeros(64, 64, dtype=torch.double, device=device)
    a[0, 1], a[1, 0] = 1.0, -1.0
    h = a.new_zeros(64)
    h[0] = 1.0
    x = a.new_ones(2, 64)
    x[0, -1] = -1
    m = ScreenedDense(a, h, a.new_tensor(-1.0), 3.0)
    assert m.best(x, True)[0][-1] == -1 and m.certifications == 1
    h[-1] = 5e-324
    bits, key = m.best(x, True)
    assert bits[-1] == 1 and m.value(key) == 5e-324 and m.certifications == 1


@pytest.mark.parametrize("device", devices)
def test_zero_field_budget(device):
    # Same bit boundary as 8192, with smaller allocation.
    n = 64
    a = torch.eye(n, dtype=torch.double, device=device)
    a[0, 1] = 2.0**-40
    h = a.new_zeros(n)
    assert certified(a, h)
    h[0] = 1.0
    assert not certified(a, h)
    h[0] = 5e-324
    assert not certified(a, h)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("spin", [True, False])
@pytest.mark.parametrize("maximize", [True, False])
def test_large_directed(device, spin, maximize):
    n = 4096
    q = torch.zeros((n, n), device=device, dtype=torch.float64)
    # Known dyadic coefficients including asymmetric reverse entries.
    vals = [(0, 1, 1.0), (1, 0, -0.5), (n - 1, 0, 2.0**-26), (0, n - 1, -(2.0**-25))]
    for i, j, v in vals:
        q[i, j] = v
    h = q.new_zeros(n) if spin else None
    if spin:
        h[0] = 0.125
    x = q.new_ones(32, n)
    x[1::2, 0] = -1 if spin else 0
    x[2::4, -1] = -1 if spin else 0
    x[torch.arange(32), torch.arange(32) + 3] = -1 if spin else 0
    m = ScreenedDense(q, h, q.new_tensor(2.0**80), 2.0)
    values = [
        sum(Fraction(v) * s[i] * s[j] for i, j, v in vals)
        + (Fraction(1, 8) * s[0] if spin else 0)
        for s in x.int().tolist()
    ]
    i = (max if maximize else min)(range(len(values)), key=values.__getitem__)
    bits, key = m.best(x, maximize)
    assert m.certifications == 1 and torch.equal(bits, x[i].cpu())
    assert values[i] == key and m.value(key) == 2.0**80


@pytest.mark.parametrize("n", [512, 513, 4096, 8192])
def test_cpu_actual_shape_boundary(n):
    q = torch.zeros(n, n, dtype=torch.double)
    q[0, 0] = 1.0
    h = q.new_zeros(n)
    step = 2.0 ** ((n * n - 1).bit_length() - 52)
    q[-1, -1] = step
    assert certified(q, h)
    h[-1] = 1.0
    assert certified(q, h) == (n * n + n <= 1 << (n * n - 1).bit_length())
    h.zero_()
    q[-1, -1] = step / 2
    assert not certified(q, h)


def test_unused_entry_forces_fallback_and_exact_cancellation():
    q = torch.zeros(513, 513, dtype=torch.double)
    q[0, 1], q[1, 0] = 2.0**700, -(2.0**700)
    q[1, 1], q[2, 2], q[-1, -1] = 1, 2.0**-700, 5e-324
    x = q.new_zeros(2, 513)
    x[:, :2] = 1
    x[1, 2] = 1
    m = ScreenedDense(q, None, q.new_tensor(-1), 2.0**702)
    bits, key = m.best(x, True)
    assert torch.equal(bits, x[1]) and m.value(key) == 2.0**-700
    assert m.promotions and not m.certifications


def test_no_grid_scan_for_clear_winner(monkeypatch):
    from torchising import _dense_grid

    def unexpected(*args):
        pytest.fail("isolated winner scanned")

    monkeypatch.setattr(_dense_grid, "certified", unexpected)
    q = torch.eye(9, dtype=torch.double)
    m = ScreenedDense(q, None, q.new_tensor(-0.5), 9)
    x = q.new_zeros(2, 9)
    x[1] = 1
    assert m.value(m.best(x, True)[1]) == 8.5
