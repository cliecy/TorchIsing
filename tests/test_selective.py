from fractions import Fraction

import pytest
import torch
from torchising._dense_exact import ScreenedDense
from torchising.dense_anytime import DenseAnytime

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", [9, 64, 512, 513, 1024, 4096])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("spin", [True, False])
def test_path(n, device, sign, spin):
    q = torch.zeros(n, n, dtype=torch.double, device=device)
    q[0, 0] = sign * 0.25
    q[0, 1] = sign
    q[1, 0] = sign * 0.125
    q[-1, 0] = sign * 2.0**-60
    h = torch.zeros_like(q[0]) if spin else None
    bias = q.new_tensor(-sign * 1.375)
    mass = torch.linalg.vector_norm(q, ord=1, dim=1)
    models = [
        ScreenedDense(q, h, bias, 2.0, row_mass=None if spin else mass)
        for _ in range(2)
    ]
    models[1].selective = True
    low = -1 if spin else 0
    pool = torch.ones(3, n, device=device, dtype=torch.double)
    pool[0, 1] = low
    pool[1, -1] = low
    ref = opt = None
    for x in [pool[:1], pool, pool.flip(0), pool[:1]]:
        ref = models[0].best(x, sign > 0, ref)
        opt = models[1].best(x, sign > 0, opt)
        assert torch.equal(ref[0], opt[0]) and ref[1] == opt[1]
        assert models[0]._last == models[1]._last
        assert models[0].promotions == models[1].promotions
    assert models[1].isolated and models[1].value(opt[1]) == sign * 2.0**-60
    assert isinstance(opt[1], Fraction)
    pool[0, 0] = float("nan")
    with pytest.raises(ValueError):
        models[1].best(pool, True, opt)


@pytest.mark.parametrize("device", DEVICES)
def test_alias(device):
    a = torch.eye(64, dtype=torch.double, device=device)
    m = ScreenedDense(a, None, a.new_tensor(0.0), 64)
    m.selective = True
    x = torch.ones(2, 64, device=device, dtype=torch.int8)
    x[0, -1] = 0
    best = m.best(x, True)
    x.zero_()
    assert best[0].all()
    saved = m.best(x, True, best)
    saved[0].zero_()
    assert best[0].all() and m.isolated == 2
    with pytest.raises(ValueError, match="selective"):
        DenseAnytime(a, selective=1)
