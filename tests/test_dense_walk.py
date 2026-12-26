import pytest
import torch
from torchising.dense_ramp import DenseRamp
from torchising.dense_walk import DenseWalk, ExactDense


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("n", [1, 9, 64, 513, 1024])
@pytest.mark.parametrize("spin", [False, True])
def test_walk_degenerate(n, spin):
    q = torch.zeros(n, n, dtype=torch.double)
    h = q[0].clone() if spin else None
    m = DenseWalk(q, h=h, offset=1.25)
    assert (type(m.model._exact.exact) is ExactDense) == (n < 2048)
    it = m.checkpoints()
    a, b = next(it), next(it)
    assert a[1] == b[1] == 1.25 and torch.equal(a[0], b[0])
    with pytest.raises(ValueError):
        next(m.checkpoints(seed=-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("sign", [1, -1])
def test_walk(spin, sign):
    n = 513
    a = torch.zeros(n, n, dtype=torch.double)
    a[0, 0], a[-1, 0] = sign * 2**44, sign * 2**-10
    h = torch.full((n,), sign * 2.0**-12, dtype=torch.double) if spin else None
    m = DenseWalk(a, h=h, offset=-a[0, 0], maximize=sign > 0)
    for effort in ("short", "middle", "long"):
        it = m.checkpoints(seed=77, effort=effort)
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


@pytest.mark.parametrize("cls", [DenseRamp, DenseWalk])
def test_rejects_cpu_device(cls):
    with pytest.raises(ValueError, match="CUDA"):
        cls(torch.eye(2), device="cpu")
