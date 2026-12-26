import pytest
import torch
from torchising.dense_ramp import DenseRamp, _RelinkExact, ExactDense


@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("n", [64, 513, 1537])
def test_delta(n, spin):
    g = torch.Generator().manual_seed(186)
    a = torch.randn(n, n, generator=g, dtype=torch.double)
    h = a[0].clone() if spin else None
    x = torch.ones(4, n, dtype=torch.int8)
    x[1, 0] = x[2, -1] = -1 if spin else 0
    x[3, : n // 9] = x[1, 0]
    args = a, h, a.new_tensor(1.0)
    assert ExactDense(*args)._score(x)[1] == _RelinkExact(*args)._score(x)[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("sign", [1, -1])
def test_ramp(spin, sign):
    n = 513
    a = torch.zeros(n, n, dtype=torch.double)
    a[0, 0], a[-1, 0] = sign * 2**44, sign * 2**-10
    h = torch.full((n,), sign * 2.0**-12, dtype=torch.double) if spin else None
    m = DenseRamp(a, h=h, offset=-a[0, 0], maximize=sign > 0)
    for short in (True, False):
        it = m.checkpoints(seed=77, short=short)
        last = -float("inf")
        for i in range(4):
            x, e = next(it)
            value = (
                (int(x[0]) - 1) * 2**44 + int(x[-1]) * int(x[0]) * 2.0**-10
                if not spin
                else int(x[-1]) * int(x[0]) * 2.0**-10 + int(x.sum()) * 2.0**-12
            )
            assert sign * e == value and value >= last
            last = value
            x.zero_()
