from fractions import Fraction

import pytest
import torch

from torchising.dense_anytime import DenseAnytime, solve_dense_anytime
from torchising.dense_plus import DensePlus
from torchising.dense_stream import DenseStream

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="requires Ampere+",
)


@pytest.mark.parametrize("sign", [1, -1])
def test_review(sign):
    q = [[sign * 1e16, 0], [0, sign]]
    x, e = next(
        solve_dense_anytime(
            q, maximize=sign > 0, offset=-sign * 1e16, warm_start=[1, 1]
        )
    )
    assert x.tolist() == [1, 1] and e == sign


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("n,power", [(9, 0), (9, -10), (32, -54), (32, -600)])
def test_finalists_and_resume(monkeypatch, sign, spin, cancel, n, power):
    q = torch.zeros(n, n, dtype=torch.double)
    q[0, 0] = sign * 1e16
    h = None
    if spin:
        h = torch.zeros(n, dtype=torch.double)
        q[1, 1] = sign
        q[0, 1] = sign * 1e16
        h[1] = -sign * 1e16
        q[1, 0] = sign * 0.25
    else:
        q[1, 1] = sign
    kw = {"h": h, "offset": -sign * 1e16 if cancel else 1e30, "maximize": sign > 0}
    factor = 2.0**power
    q *= factor
    if spin:
        h *= factor
    kw["offset"] *= factor
    p = DenseAnytime(q, **kw)
    streams = [DenseStream(q, **kw, low_latency=fast) for fast in [True, False]]
    plus = DensePlus(q, **kw)
    q.zero_()
    if spin:
        h.zero_()
    pool = torch.ones(3, n, device="cuda")
    pool[:2, 1] = -1 if spin else 0
    common = Fraction(kw["offset"]) + sign * 10**16 * Fraction(factor)
    expected = float(common + sign * Fraction(factor) * Fraction(5 if spin else 4, 4))

    def sample(seed, stage):
        return pool if seed else pool[:1]

    for model in [p.model, *streams]:
        monkeypatch.setattr(model, "_sample", sample)
    monkeypatch.setattr(plus, "_pool", lambda seed, plan: pool)
    for run in [p.run(warm_start=pool[0]), *(s.run(rounds=2) for s in streams)]:
        x, e = next(run)
        assert x[1] == (-1 if spin else 0)
        assert e == float(
            common + sign * Fraction(factor) * Fraction(3 if spin else 0, 4)
        )
        x.zero_()
        x, e = next(run)
        assert x.tolist() == [1] * n and e == expected
    x, e = plus.solve()
    assert x.tolist() == [1] * n and e == expected


def test_mass_boundary():
    q = torch.zeros(513, 513, dtype=torch.double)
    q[0, 0] = 2**45 - 1
    for delta in (0, 1):
        q[0, 0] += delta
        obj = DenseAnytime(q, offset=-q[0, 0], maximize=True)
        assert next(obj.run(warm_start=torch.ones(513))).best_energy == 0


@pytest.mark.parametrize("n", [9, 32, 512])
def test_wrong_sign(monkeypatch, n):
    q = torch.zeros(n, n, dtype=torch.double)
    h = torch.zeros(n, dtype=torch.double)
    u = 2.0**-54
    q[0, 1], q[1, 0], h[1] = 1e16 * u, u, -1e16 * u
    p = DenseAnytime(q, h=h, offset=-0.25 * u, maximize=True)
    pool = torch.ones(4, n, device="cuda")
    monkeypatch.setattr(p.model, "_sample", lambda seed, stage: pool)
    seq = p.run()
    for _ in range(2):
        assert next(seq).best_energy == 0.75 * u
