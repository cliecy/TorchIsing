"""Independent spin identity, move, merge and end-to-end checks."""

from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest
import torch

from torchising.low_rank_balance import (
    _merge,
    _problem,
    _walk,
    balance_eligible,
    solve_low_rank_balance as solve,
)

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ),
]


def energy(v, w, x):
    value = sum(F(float(c)) for c, bit in zip(w, x) if bit)
    for i in range(len(w)):
        if x[i]:
            for j in range(i):
                if x[j]:
                    value += sum(F(float(a)) * F(float(b)) for a, b in zip(v[i], v[j]))
    return value


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "v,w",
    [
        ([[1e9], [1e-9]], [-0.3, -0.3]),
        ([[2], [2]], [-1.0, -1.0 - 1e-11]),
        ([[1.0], [-1.0], [1.0], [-1.0]], [0.5, 0.5, 0.5, 0.5]),
        ([[1.0], [-1.0], [1.0], [-1.0]], [0.5 + 2**-36, 0.5, 0.5, 0.5]),
        ([[0], [0], [0]], [1, -1, 0]),
        ([[1e250]], [-2.0]),
        ([[1, -1]] * 8, [-1, 2, 1, 2, 0, -3, 4, -1]),
    ],
)
def test_exhaustive_original_precision(device, v, w):
    all_bits = list(product([0, 1], repeat=len(w)))
    optimum = min(energy(v, w, bits) for bits in all_bits)
    for offset in (1e24, -1.25):
        out = solve(v, w, offset=offset, device=device, warm_start=all_bits[-1])
        assert energy(v, w, out.best_solution.tolist()) == optimum
        assert out.best_energy.dtype == torch.float64
        assert out.best_energy.item() == pytest.approx(float(optimum) + offset)


@pytest.mark.parametrize("shift", [0.0, 2.0**-34, -0.25])
def test_spin_identity_and_symmetry(shift):
    v = torch.tensor(
        [[2.0, -1.0], [0.0, 2.0], [-2.0, 1.0], [2.0, -1.0]], dtype=torch.double
    )
    w = 0.5 * (v.square().sum(1) - v @ v.sum(0))
    w[0] += shift
    _, _, field, _ = _problem(v, w, torch.device("cpu"))
    assert field[0].tolist() == [shift, 0.0, 0.0, 0.0]
    for x in product((0, 1), repeat=len(w)):
        s = 2 * torch.tensor(x, dtype=v.dtype) - 1
        cost = (
            (s @ v).square().sum() / 8
            + field[0] @ s / 2
            - v.sum(0).square().sum() / 8
            + field.sum() / 2
        )
        assert float(cost) == energy(v, w, x)
        assert (energy(v, w, x) == energy(v, w, 1 - np.array(x))) == (shift == 0)


def test_match_includes_orientation_and_external_field():
    g = torch.Generator().manual_seed(31)
    v = torch.randn(2, 7, 3, generator=g, dtype=torch.double)
    r = torch.randn(2, 7, generator=g, dtype=torch.double)
    s = torch.randint(2, (2, 9, 7), generator=g).double() * 2 - 1
    x = _merge(s, v, r, True)[0]

    def value(t):
        return (t @ v.flatten(0, 1)).square().sum(1) / 8 - (t @ r.flatten()).abs() / 2

    oracle = torch.stack(
        [torch.cat([u, z * m]) for u, z, m in product(s[0], s[1], [-1, 1])]
    )
    torch.testing.assert_close(value(x), value(oracle).sort().values[:8])


@pytest.mark.parametrize("device", DEVICES)
def test_joint_walk_never_increases_spin_cost(device):
    g = torch.Generator(device=device).manual_seed(131)
    v = torch.randn(4, 19, 3, device=device, dtype=torch.double, generator=g)
    s = torch.randint(2, (4, 7, 19), device=device, generator=g).double() * 2 - 1
    r = torch.randn(4, 19, device=device, dtype=torch.double, generator=g)

    def score(x):
        return (x @ v).square().sum(-1) / 8 + (x * r[:, None]).sum(2) / 2

    initial = score(s)
    _walk(v, r, s, g, 0, 8, 5)
    assert (score(s) <= initial + 1e-10).all()


@pytest.mark.parametrize("device", DEVICES)
def test_protect_starts_odd_lengths_and_generator(device):
    g = torch.Generator().manual_seed(4)
    v = torch.randn(3, 4, 79, dtype=torch.double, generator=g).mT
    w = torch.randn(3, 79, dtype=torch.double, generator=g)
    warm = (w < 0.1).int()
    start = warm.clone()
    kw = dict(
        warm_start=warm, device=device, seed=109, blocks=8, num_replicas=24, pairs=1
    )
    state = torch.get_rng_state()
    a = solve(v, w, **kw)
    b = solve(2 * v, 4 * w, **kw)
    assert torch.equal(a.best_solution, b.best_solution)
    assert torch.equal(warm, start) and torch.equal(torch.get_rng_state(), state)
    assert a.solutions.shape == (3, 1, 79) and a.energies.shape == (3, 1)
    for i in range(3):
        q = torch.triu(v[i] @ v[i].T, 1) + torch.diag(w[i])
        candidates = torch.stack(
            [warm[i], w[i] < 0, torch.ones(79), torch.zeros(79)]
        ).double()
        x = a.best_solution.cpu().double()[i]
        assert x @ q @ x <= ((candidates @ q) * candidates).sum(-1).min() + 1e-10
        torch.testing.assert_close(x @ q @ x, a.best_energy.cpu()[i])


def test_eligibility():
    rng = np.random.default_rng(341)
    v = rng.normal(size=(2, 1024, 8)) / 8**0.5
    w = 0.5 * ((v * v).sum(2) - np.einsum("bnk,bk->bn", v, v.sum(1)))
    assert balance_eligible(v, w)
    w[1] += 0.01
    assert not balance_eligible(v, w)
    assert not balance_eligible(np.zeros_like(v), np.zeros_like(w))


@pytest.mark.parametrize(
    "kw",
    [
        dict(seed=-1),
        dict(num_replicas=0),
        dict(steps=-1),
        dict(anchors=True),
        dict(blocks=3),
        dict(dtype=torch.int32),
        dict(warm_start=[0, 2]),
        dict(offset=np.inf),
    ],
)
def test_invalid(kw):
    with pytest.raises(ValueError):
        solve([[1], [1]], [0.0, 0.0], device="cpu", **kw)


def test_bad_inputs():
    for v, w in [([], []), ([[0], [0]], [0]), ([[np.inf]], [0]), ([[1]], [1j])]:
        with pytest.raises(ValueError):
            solve(v, w, device="cpu")
