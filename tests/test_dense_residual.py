from fractions import Fraction
import itertools
import pytest
import torch
from torchising._dense_residual import score
from torchising._dense_exact import ScreenedDense

devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
unit = 1 << 1074


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize(
    "dtype", [torch.int8, torch.int64, torch.float32, torch.float64]
)
def test_all(device, spin, dtype):
    q = torch.tensor(
        [
            [1.0, 0.5, 2.0**-63, -0.75],
            [-0.5, 2.0**700, 0.25, 0.0],
            [5e-324, 0.0, -(2.0**700), -5e-324],
            [1.0, 2.0**-68, 2.0, 3.0],
        ],
        dtype=torch.double,
    )
    h = (
        torch.tensor([-1.0, 2.0**-69, 0.0, -5e-324], dtype=torch.double)
        if spin
        else None
    )
    x = torch.tensor(
        list(itertools.product((-1 if spin else 0, 1), repeat=4)), dtype=dtype
    )
    rows = torch.stack((x, x), 2)[:, :, 1]
    a = q.to(device)
    ref = []
    for r in rows.int().tolist():
        e = sum(
            Fraction(v) * r[i] * r[j]
            for i, row in enumerate(q.tolist())
            for j, v in enumerate(row)
        )
        if spin:
            e += sum(Fraction(v) * r[i] for i, v in enumerate(h.tolist()))
        ref.append(int(e * unit))
    assert score(a, h.to(device) if spin else None, rows) == ref
    assert torch.equal(a.cpu(), q)


@pytest.mark.parametrize("device", devices)
def test_limits(device):
    a = torch.ones(513, 513, dtype=torch.double, device=device)
    x = torch.ones(2, 513)
    a[-1, :64] = 2.0**-90
    assert score(a, None, x) == [int((513**2 - 64) * unit + 64 * (unit >> 90))] * 2
    a[-1, 64] = 5e-324
    assert score(a, None, x) is None
    assert score(a, None, x[:0]) is None
    assert score(a, None, x[:, :-1]) is None
    assert score(a.T, None, x) is None
    assert score(a, None, x.expand(1, -1, -1)) is None
    with pytest.raises(ValueError):
        score(a, None, x * 0.5)
    a.fill_(1.0)
    for v in (float("inf"), float("nan")):
        a[-1, -1] = v
        with pytest.raises(ValueError):
            score(a, None, x)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_end(device, spin, sign):
    a = torch.zeros(1031, 1031, dtype=torch.double, device=device)
    a[0, 1], a[1, 0] = 1.0, -1.0
    a[-1, 0] = sign * 2.0**-80
    h = a.new_zeros(len(a)) if spin else None
    if spin:
        h[0] = 5e-324
    x = a.new_ones(5, len(a))
    x[0, -1] = -1 if spin else 0
    for i in range(1, 5):
        x[i, i + 1] = x[0, -1]
    m = ScreenedDense(a, h, a.new_tensor(2.0**90), 2.0)
    for pool in (x, x.flip(0)):
        best = m.best(pool, sign > 0)
        assert torch.equal(best[0], pool[1 if pool is x else 0].cpu())
        assert best[1] == Fraction(sign, 2**80) + (Fraction(5e-324) if spin else 0)
        assert m.value(best[1]) == 2.0**90
        assert torch.equal(m.best(x, sign > 0, best)[0], best[0])
    assert m.residuals == 4


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("e", [-800, 0, 800])
def test_cuda_round_trip_limit(device, e):
    from torchising._dense_grid import certified

    n = 4
    a = torch.full((n, n), -0.0, dtype=torch.double, device=device)
    a[0, 1] = 2.0 ** (e - 1)
    a[2, 3] = -(2.0 ** (e - 49))
    assert certified(a, None)
    a[2, 3] = -(2.0 ** (e - 50))
    assert not certified(a, None)
    a[0, 1] = -a[0, 1]
    assert not certified(a, None)
    x = torch.ones(1, n)
    assert score(a, None, x) == [-(1 << (e - 1 + 1074)) - (1 << (e - 50 + 1074))]


@pytest.mark.parametrize("spin", [True, False])
def test_extreme_signed_keys_and_pool_limit(spin):
    from torchising._dense_exact import ExactDense

    a = torch.zeros(256, 256, dtype=torch.double)
    a[0, 1] = torch.finfo(torch.double).max
    a[1, 0] = -a[0, 1]
    a[2, 3] = -5e-324
    h = a[2].clone() if spin else None
    x = torch.ones(128, len(a), dtype=torch.int8)
    x[::2, 2] = -1 if spin else 0
    x[1::3, 1] = -1 if spin else 0
    reference = ExactDense(a, h, a.new_zeros(()))._score(x)[1]
    assert score(a, h, x) == reference
    assert score(a, h, torch.cat((x, x[:1]))) is None
