from fractions import Fraction as F
import itertools
import torch
import pytest
from torchising._dense_layers import layered
from torchising._dense_exact import ScreenedDense

devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("n,p", [(256, -800), (513, 0), (1025, 800)])
def test_bands(device, spin, n, p):
    b = 53 - (n * n - 1).bit_length()
    step = 2.0 ** (p - 2 * b)
    vals = [
        [2.0 ** (p - 1), 2.0 ** (p - b - 1), -step, -0.0],
        [-(2.0 ** (p - b - 1)), -(2.0 ** (p - 1)), 3 * step, 0.0],
        [0.0, -7 * step, 2.0 ** (p - b), -step],
        [0.0, 0.0, step, 0.0],
    ]
    a = torch.zeros(n, n, dtype=torch.double, device=device)
    a[-4:, -4:] = a.new_tensor(vals)
    h = a.new_zeros(n) if spin else None
    if spin:
        h[-1] = 5e-324
    rows = list(itertools.product((-1 if spin else 0, 1), repeat=4))
    x = torch.ones(16, n, dtype=torch.int8)
    x[:, -4:] = torch.tensor(rows)
    expected = [
        sum(
            F(v) * r[i] * r[j]
            for i, line in enumerate(vals)
            for j, v in enumerate(line)
        )
        + (F(5e-324) * r[-1] if spin else 0)
        for r in rows
    ]
    assert [F(v, 1 << 1074) for v in layered(a, h, x)] == expected
    a[-1, -1] = step / 2
    assert layered(a, h, x) is None
    a[-1, -1] = 5e-324
    assert layered(a, h, x) is None


@pytest.mark.parametrize("device", devices)
def test_reordered(device):
    n = 513
    a = torch.ones(n, n, device=device, dtype=torch.double)
    a.fill_(2.0**-45)
    a.diagonal().fill_(1.0)
    x = torch.ones(6, n, device=device)
    for i in range(6):
        x[i, i] = 0
    s = ScreenedDense(a, None, a.new_tensor(-512.0), n + 1)
    s.owned = True
    key = F(512) + F(512 * 511, 2**45)
    for rows in (x, x.flip(0)):
        row, e = s.best(rows, False)
        assert torch.equal(row, rows[0].cpu()) and e == key
        assert s.value(e) == float(key - 512)
    assert s.promotions == s.residuals == 1
    a[0, 0] += 1
    assert torch.equal(s.best(x.flip(0), False)[0], x[0].cpu())
    assert s.promotions == 2


def test_limits():
    a = torch.eye(256, dtype=torch.double)
    x = a.new_ones(129, 256)
    for rows in (x, x[:0], x[:1, :-1]):
        assert layered(a, None, rows) is None
    assert layered(a.T, None, x[:1]) is None
    with pytest.raises(ValueError):
        layered(a, None, x[:1] * 0.5)
    a[-1, -1] = 2.0**800
    assert layered(a, None, x[:1]) is None
    for v in (float("inf"), float("nan")):
        a[0, 0] = v
        with pytest.raises(ValueError):
            layered(a, None, x[:1])


@pytest.mark.parametrize("power", [-64, -1000])
def test_directed_tail(power):
    a = torch.zeros(256, 256, dtype=torch.double)
    a[0, 1], a[1, 0], a[2, 2] = 1., -(2.**power), -1.
    rows = torch.ones(4, 256, dtype=torch.int8)
    rows[1::2, :3] = 0
    expected = F(a[0, 1].item()) + F(a[1, 0].item()) + F(a[2, 2].item())
    assert (layered(a, None, rows) is None) == (power == -1000)
    scorer = ScreenedDense(a, None, a.new_tensor(0.), 3.)
    for maximize in (True, False):
        row, key = scorer.best(rows, maximize)
        assert key == (0 if maximize else expected)
        assert torch.equal(row, rows[int(maximize)])
