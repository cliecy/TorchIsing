"""Use a rational oracle independent of the common-denominator implementation."""

import itertools
import sys
from fractions import Fraction

import pytest
import torch

from torchising._dense_exact import ExactDense


def oracle(q, h, bias, bits):
    total = Fraction(bias)
    for i, xi in enumerate(bits):
        if h is not None:
            total += Fraction(h[i]) * xi
        for j, xj in enumerate(bits):
            total += Fraction(q[i][j]) * xi * xj
    return total


def fp(x):
    return torch.tensor(x, dtype=torch.double)


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize(
    "q,h,bias",
    [
        ([[1e16, 0], [0, 1]], None, -1e16),
        ([[-1e16, 0], [0, -1]], None, 1e16),
        ([[1e25, 1e16], [-1e16, 1]], [0.5, -0.125], -1e25),
        ([[1, 1e16], [0.25, 0]], [-1e16, 0.125], 0.0),
        ([[1e16, 0], [0, 5e-324]], None, -1e16),
        ([[1, 0], [0, 1 + 2**-52]], None, 1e25),
        ([[1, 0], [0, 3 * 2**-53]], None, 0),
    ],
)
def test_rational(q, h, bias, maximize):
    model = ExactDense(fp(q), None if h is None else fp(h), fp(bias))
    rows = list(itertools.product((0 if h is None else -1, 1), repeat=len(q)))
    rows += rows[::-1]
    scores = [oracle(q, h, bias, row) for row in rows]
    for row, score in zip(rows, scores):
        _, key = model.best(fp([row]), maximize)
        assert model.value(key) == float(score)
    idx = (max if maximize else min)(range(len(rows)), key=scores.__getitem__)
    winner, key = model.best(fp(rows), maximize)
    assert winner.tolist() == list(rows[idx])
    assert model.value(key) == float(scores[idx])


def test_exact_limits():
    model = ExactDense(fp([[sys.float_info.max]]), None, fp(sys.float_info.max))
    with pytest.raises(ValueError, match="nonfinite"):
        model.value(model.best(fp([[1]]), True)[1])
    for bad in [0.999999999999, float("nan"), -1]:
        with pytest.raises(ValueError, match="candidate"):
            model.best(fp([[1], [bad]]), True)
    with pytest.raises(ValueError, match="8192"):
        ExactDense(fp([[0.0]]).expand(8193, 8193), None, fp(0))


@pytest.mark.parametrize("n", [9, 32])
@pytest.mark.parametrize("power", [-10, -54, -600, -1022])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("case", ["diagonal", "directional", "field", "near"])
def test_rescale(n, power, sign, case):
    from torchising._dense_exact import ScreenedDense

    u = sign * 2.0**power
    q = torch.zeros(n, n, dtype=torch.double)
    q[0, 0] = 1e16 * u
    q[1, 1] = u
    bias = -1e16 * u
    h = None
    bits = torch.ones(2, n, dtype=torch.double)
    bits[0, 1] = 0
    if case == "directional":
        q[0, 1], q[1, 0] = 1e16 * u, -1e16 * u
        q[2, 1] = -0.25 * u
    if case == "field":
        bits[0, 1] = -1
        h = torch.zeros(n, dtype=torch.double)
        q[0, 1], q[1, 0] = 1e16 * u, 0.25 * u
        h[1] = -1e16 * u
    if case == "near":
        bias = 0.0
    mass = q.abs().sum().item() + (h.abs().sum().item() if h is not None else 0)
    if power == -10 and case in ("field", "directional"):
        assert mass < 2**45
    model = ScreenedDense(q, h, fp(bias), mass)
    truth = [
        oracle(q.tolist(), None if h is None else h.tolist(), bias, list(map(int, row)))
        for row in bits.tolist()
    ]
    assert (truth[1] - truth[0]) * sign > 0
    prior = model.best(bits[:1], sign > 0)
    assert model.value(prior[1]) == float(truth[0])
    for pool, previous in [(bits, None), (bits.flip(0), None), (bits[1:], prior)]:
        x, key = model.best(pool, sign > 0, previous)
        assert torch.equal(bits[1], x)
        assert model.value(key) == float(truth[1])
        assert model.best(bits[1:].expand(5, -1), sign > 0, (x, key))[1] == key


def test_screen_without_promotion():
    from torchising._dense_exact import ScreenedDense

    model = ScreenedDense(torch.eye(512, dtype=torch.double), None, fp(1e30), 512)
    x = torch.ones(4, 512)
    x[-1, 0] = 0
    best = model.best(x, True)
    assert best[1] == 512 and model.exact is None
    with pytest.raises(ValueError, match="candidate"):
        model.best(x + 1, True)
