from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
import pytest
import torch
from torchising._dense_exact import ScreenedDense
from torchising._dense_residual import score

devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("count", [0, 65, 4096, 4097])
@pytest.mark.parametrize("spin", [True, False])
def test_split_keys(device, count, spin):
    n = 513
    a = torch.ones(n, n, dtype=torch.double)
    a[0, 0] = -0.0
    a.flatten()[1 : count + 1] = 5e-324
    h = torch.full((n,), 2.0**-100, dtype=torch.double) if spin else None
    if spin:
        h[:3] = torch.tensor([2.0**730, -(2.0**730), -5e-324], dtype=torch.double)
    rows = torch.ones(4, n, dtype=torch.int8)
    rows[1, 0] = rows[2, -1] = rows[3, 1] = -1 if spin else 0
    found = score(a.to(device), h.to(device) if spin else None, rows, split_terms=True)
    if count > 4096:
        assert found is None
        return
    for x, key in zip(rows.tolist(), found):
        delta = sum(x[i // n] * x[i % n] for i in range(1, count + 1))
        value = sum(x) ** 2 - x[0] ** 2 + delta * (Fraction(5e-324) - 1)
        if spin:
            value += sum(Fraction(v) * b for v, b in zip(h.tolist(), x))
        assert Fraction(key, 1 << 1074) == value


@pytest.mark.parametrize("device", devices)
def test_repeat(device):
    n = 513
    a = torch.ones(n, n, dtype=torch.double, device=device)
    h = a.new_zeros(n)
    h[2] = 2.0**-100
    s = ScreenedDense(a, h, a.new_tensor(-float((n - 2) ** 2)), n * n + 1)
    s.owned = True
    x = a.new_ones(6, n)
    for i in range(6):
        x[i, i] = -1
    row, key = s.best(x, True)
    assert torch.equal(row, x[0].cpu())
    assert s.value(key) == 2.0**-100
    row.zero_()
    assert torch.equal(s.best(x.flip(0), True)[0], x[-1].cpu())
    assert s.promotions == 1
    h[2].neg_()
    assert torch.equal(s.best(x, True)[0], x[2].cpu())
    a[0, 1] = -1
    assert torch.equal(s.best(x, True)[0], x[0].cpu())
    assert s.promotions == 3
    if device == "cpu":
        with ThreadPoolExecutor(1) as ex:
            ex.submit(s.best, x, True).result()
        assert s.promotions == 4
    else:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            s.best(x, True)
        assert s.promotions == 4


@torch.inference_mode()
def test_unversioned_snapshot_does_not_cache():
    a = torch.eye(4, dtype=torch.double)
    s = ScreenedDense(a, None, a.new_zeros(()), 4)
    s.owned = True
    x = a[:2]
    assert torch.equal(s.best(x, True)[0], x[0])
    assert torch.equal(s.best(x.flip(0), True)[0], x[1])
    assert s.promotions == 2
    assert s._snapshot_keys is None
