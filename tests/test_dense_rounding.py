"""One final rounding of the screened score and exact constant."""
from fractions import Fraction

import pytest
import torch

from torchising._dense_exact import ScreenedDense
from torchising.dense_anytime import solve_dense_anytime


@pytest.mark.parametrize("n", [8, 9, 512, 513])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("bias,field", [(2**52, .375), (2**52, .125), (2**52 + 1, .125)])
def test_offset_ties(n, sign, bias, field):
    q = torch.zeros(n, n, dtype=torch.double)
    h = q.new_zeros(n)
    h[0] = sign * field
    model = ScreenedDense(q, h, q.new_tensor(sign*bias), field, q.new_tensor([sign*.375]))
    bits, key = model.best(torch.ones(1, n), sign > 0)
    assert bits.eq(1).all()
    assert model.value(key) == float(sign*(Fraction(bias) + Fraction(3, 8) + Fraction(field)))
    assert model.promotions == int(n <= 8)


def test_switch_and_subnormal():
    q = torch.zeros(9, 9, dtype=torch.double)
    h = q.new_zeros(9)
    h[0] = .375
    model = ScreenedDense(q, h, q.new_tensor(2**52), .375, q.new_tensor([.375]))
    pair = torch.ones(2, 9)
    pair[:, 0] = -1
    pair[0, 1] = -1
    prior = model.best(pair, True)
    assert isinstance(prior[1], Fraction)
    _, key = model.best(torch.ones(1, 9), True, prior)
    assert type(key) is float and model.value(key) == 2**52 + 1
    # Tiny positive residue decides which side of a half-ulp tie wins.
    tiny = float.fromhex("0x1p-1074")
    model = ScreenedDense(q, h, q.new_tensor(2**52), .375, q.new_tensor([.125, tiny]))
    assert model.value(.375) == 2**52 + 1
    binary = ScreenedDense(q, None, q.new_tensor(2**52), 1.)
    assert binary.value(.5) == 2**52
    assert binary.value(Fraction(1, 2) + Fraction(tiny)) == 2**52 + 1
    large = ScreenedDense(q, None, q.new_tensor(torch.finfo(torch.double).max), 1.)
    with pytest.raises(ValueError, match="nonfinite"):
        large.value(Fraction(2**1024))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("spread", [True, False])
def test_checkpoint_rounding(sign, spread):
    j = torch.zeros(9, 9, dtype=torch.double)
    j[0, 0] = sign * .375
    h = j.new_full((9,), sign * .03125 if spread else 0.)
    h[0] = sign * (.125 if spread else .375)
    it = solve_dense_anytime(j, h=h, offset=sign*2**52, maximize=sign > 0,
                             warm_start=torch.ones(9), seed=813949)
    for _ in range(2):
        x, value = next(it)
        assert x[0] == 1 and (not spread or x.eq(1).all())
        assert value == sign*(2**52 + 1)
