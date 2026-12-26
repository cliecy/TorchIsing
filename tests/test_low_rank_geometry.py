from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest
import torch

from torchising.low_rank_geometry import prepare_geometry, verify_geometry, verify_geometry_batch


def exact(v, c, d, h, t, bits):
    # Independent pairwise FM with no projected square.
    t = F(t)
    a, b = F(c[0]) + t * F(d[0]), F(c[1]) + t * F(d[1])
    total = F(h) + (a * a + b * b) / 2
    for i, (u, w) in enumerate(v):
        if bits[i]:
            x, y = F(u), F(w)
            total += (x * x + y * y) / 2 + a * x + b * y
            for j, (s, r) in enumerate(v[:i]):
                if bits[j]:
                    total += x * F(s) + y * F(r)
    return total


def check(v, c, d, h=0):
    p = prepare_geometry(v, c, d, offset=h)
    assert verify_geometry(v, c, d, p, offset=h)
    ts = [-2, 0, 1, F(1, 3)]
    for i, t in enumerate(p.breaks):
        ts.extend([t - F(1, 2**130), t, t + F(1, 2**130)])
        assert p.value(t)[1] == p.lines[i + 1][2]
    batch = p.query(ts)
    all_bits = list(product([0, 1], repeat=len(v)))
    for t, j, x, y in zip(ts, batch.ids, p.decode(batch.ids), batch.numerators):
        e = max(exact(v, c, d, h, t, bits) for bits in all_bits)
        assert e == F(int(y), batch.denominator) == exact(v, c, d, h, t, x)
        assert p.value(t) == (e, j)
        assert np.array_equal(x, p.decode(j))


@pytest.mark.parametrize(
    "v,c,d",
    [
        ([(0, 0), (0, 0)], (0, 0), (0, 0)),
        ([(3, 0), (-4, 0), (0, 0), (2, 0)], (0, -1), (1, 1)),
        ([(2, 0), (0, 2)], (-1, -1), (1, 0)),
        ([(1, 1), (1, -1), (-2, -2)], (3, -2), (0, 0)),
        ([(2**100, 0), (1, 0), (2**100, 1)], (-(2**100), 0), (1, 0)),
        ([(2**100, 1), (2**100 + 1, 1), (-1, 2)], (-(2**100), 0), (1, 0)),
        ([(1e300, 1e-300), (-1e300, -1e-300), (0, 5e-324)], (1e-290, 0), (0, -1)),
        ([(0.5, -0.25), (0.75, 1.0)], (F(1, 2), 1), (F(-1, 8), 2)),
    ],
)
def test_exact(v, c, d):
    check(v, c, d, F(-13, 16))


def test_integral_sweep():
    g = np.random.default_rng(52149)
    for n in range(1, 17):
        v = g.integers(-5, 6, (n, 2))
        c, d = g.integers(-6, 7, (2, 2))
        p = prepare_geometry(v, c, d)
        assert verify_geometry(v, c, d, p)
        bits = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
        points = bits @ v + c
        for t in [-10, 0, 4, *p.breaks]:
            f = F(t)
            q = points * f.denominator + d * f.numerator
            values = (q * q).sum(1)
            e, j = p.value(t)
            assert e == F(int(values.max()), 2 * f.denominator**2)
            x = p.decode(j)
            assert values[int(x @ (1 << np.arange(n)))] == values.max()
        r = p.query(np.arange(-11, 12), denominator=3)
        for t, x, j in zip(range(-11, 12), r.numerators, r.ids):
            assert p.value(F(t, 3)) == (F(int(x), r.denominator), j)


def test_dyadic_integer_input():
    v = [[np.array(2**53 + 1), 0.0], [torch.tensor(-(2**53) - 1), 1.0]]
    p = prepare_geometry(v, [0.0, 0.0], [1, 1])
    assert verify_geometry(v, [0.0, 0.0], [1, 1], p)
    assert p.value(0)[0] == F((2**53 + 1) ** 2 + 1, 2)
    for ts in [
        np.array([2**64 - 1], dtype=np.uint64),
        [2**250, -(2**250)],
        [-(2**63), 2**63 - 1],
        np.array([0.5, 0.7]),
    ]:
        r = p.query(ts)
        for t, e, j in zip(ts, r.numerators, r.ids):
            assert p.value(t) == (F(int(e), r.denominator), j)
    assert p.decode(p.query([]).ids).shape == (0, 2)


@pytest.mark.parametrize("c", [2**100, -(2**100), 2**63 - 1, -(2**63), 0])
def test_extreme_cuts(c):
    p = prepare_geometry([(2, 0)], (c, 0), (1, 0))
    vs = np.array([-(2**63), -1, 0, 2**63 - 1], np.int64)
    assert list(p.query(vs).ids) == [p.value(t)[1] for t in vs]


def test_tamper():
    v = [(1, 0), (-1, -2), (2, 1), (0, 0)]
    c, d = (1, 2), (3, 4)
    p = prepare_geometry(v, c, d)
    m, b, j = p.lines[0]
    for bad in [
        replace(p, initial=bytes(len(v))),
        replace(p, scale=2),
        replace(p, quadratic=0),
        replace(p, ranks=(1, 1, 2, 0)),
        replace(p, ranks=(2, 3, 1, 0)),
        replace(p, lines=((m, b + 1, j), *p.lines[1:])),
        replace(p, lines=p.lines[:1], breaks=()),
        replace(p, breaks=(p.breaks[0] + 1, *p.breaks[1:])),
        replace(p, lines=((m, b, -1), *p.lines[1:])),
        replace(p, lines=((m, float(b), j), *p.lines[1:])),
    ]:
        assert not verify_geometry(v, c, d, bad)
    assert not verify_geometry(v, c, d, p, offset=2)


def test_inputs():
    for v in [
        [],
        [[1]],
        [[1, 2, 3]],
        [[np.inf, 0]],
        [[F(1, 3), 2]],
        [[0, 1j]],
        [[1, np.nan]],
        np.ma.array([[1, 2]], mask=True),
    ]:
        with pytest.raises((TypeError, ValueError)):
            prepare_geometry(v, [0, 0], [1, 1])
    p = prepare_geometry(torch.eye(2), [0, 0], [1, 2])
    for ids in [[-1], [4], [0.4]]:
        with pytest.raises(ValueError):
            p.decode(ids)
    for t in [np.nan, 1j, "3", np.inf]:
        with pytest.raises(ValueError):
            p.value(t)
    with pytest.raises(ValueError):
        p.query([0], denominator=0)


def test_numpy_specialization_against_unbounded_path():
    g = np.random.default_rng(89713)
    for n in (1, 2, 3, 8, 13, 47, 178):
        for _ in range(30):
            v = g.integers(-8, 9, (n, 2))
            c, d = g.integers(-5, 6, (2, 2))
            p = prepare_geometry(v, c, d, offset=-4)
            assert p == prepare_geometry(v.tolist(), c, d, offset=-4)
            assert verify_geometry(v, c, d, p, offset=-4)
    v = np.array([[2**63 - 1, 1], [-(2**63), 2]], dtype=np.int64)
    assert prepare_geometry(v, c, d) == prepare_geometry(v.tolist(), c, d)


@pytest.mark.parametrize("ids", [
    np.ma.array([1], mask=True), np.ma.array(1, mask=False), [np.ma.masked],
    [np.ma.array(1, mask=True)], [1, True], np.bool_(True), [1, 0.0],
    np.array([[1]]), np.array([1], dtype=object), np.array([2**64-1], dtype=np.uint64),
    torch.tensor(True), torch.tensor([], dtype=torch.float64), 2**90,
])
def test_strict_vertex_ids(ids):
    p = prepare_geometry([[1, 0]], (0, 0), (1, 0))
    with pytest.raises(ValueError):
        p.decode(ids)


def test_batch_order_and_geometry_even_when_all_answers_coincide():
    v, c, d = [[1, 0]], (-5, 0), (0, 0)
    path = prepare_geometry(np.array(v), c, d)
    ts = [1, -3, 1]
    batch = path.query(ts)
    assert verify_geometry_batch(v, c, d, path, ts, batch)
    assert verify_geometry([[2, 0]], c, d, path)
    assert not verify_geometry_batch([[2, 0]], c, d, path, ts, batch)
    assert not verify_geometry_batch(v, c, d, path, [-3, 1, 1], batch)
    assert not verify_geometry_batch(v, c, d, path, ts, batch, denominator=2)
    assert not verify_geometry_batch(v, c, d, path, ts, batch, offset=1)
    assert not verify_geometry_batch(v, c, d, path, ts, replace(batch, request_digest=b""))
    assert not verify_geometry_batch(v, c, d, replace(path, source_digest=b""), ts, batch)


def test_batch_intersections_and_corruption():
    v, z, d = [[1, 0]], (0, 0), (1, 0)
    path = prepare_geometry(v, z, d)
    ts = [-1, -2, 0, -1]
    batch = path.query(ts, denominator=2)
    bits = path.decode(batch.ids)
    assert bits.tolist() == [[1], [0], [1], [1]]

    def valid(b=batch, x=bits, t=ts):
        return verify_geometry_batch(v, z, d, path, t, b, bits=x, denominator=2)

    assert valid() and valid(x=None)
    assert not valid(t=np.ma.array(ts, mask=False))
    assert not valid(x=bits ^ 1)
    assert not valid(x=bits.ravel())
    assert not valid(x=bits.astype(float))
    assert not valid(x=np.ma.array(bits, mask=True))
    assert not valid(replace(batch, denominator=float(batch.denominator)))
    for key in ("ids", "numerators"):
        a = getattr(batch, key)
        for bad in (a ^ 1, a[:, None], a.astype(float), np.ma.array(a, mask=False)):
            assert not valid(replace(batch, **{key: bad}), x=None)
    batch.ids[2] = 0
    assert verify_geometry(v, z, d, path)
    assert not valid(x=None)


@pytest.mark.parametrize("ts", [[], [F(1, 3), F(-1, 2)], [2**100, -2**100]])
def test_batch_exact_large_numbers(ts):
    v, c, d = [[2**90, -1]], (0, 0), (1, 1)
    p = prepare_geometry(v, c, d, offset=F(-1, 8))
    b = p.query(ts)
    assert verify_geometry_batch(v, c, d, p, ts, b, offset=F(-1, 8), bits=p.decode(b.ids))
    if ts:
        b.numerators[0] = float(b.numerators[0])
        assert not verify_geometry_batch(v, c, d, p, ts, b, offset=F(-1, 8))


@pytest.mark.filterwarnings("ignore:.*prototype stage.*")
@pytest.mark.parametrize("valid", [True, False])
def test_torch_mask_rejected_before_conversion(valid):
    make = torch.masked.masked_tensor
    scalar = make(torch.tensor(1), torch.tensor(valid))
    vector = make(torch.tensor([1]), torch.tensor([valid]))
    matrix = make(torch.tensor([[1, 0]]), torch.tensor([[valid, valid]]))
    v, c, d = torch.tensor([[1, 0]]), (0, 0), (1, 0)
    p = prepare_geometry(v, c, d)
    ts = torch.tensor([1])
    b = p.query(ts)
    assert p.decode(torch.tensor(1)).tolist() == [1]
    assert p.decode(ts).tolist() == [[1]]
    assert verify_geometry_batch(v, c, d, p, ts, b)
    for bad in (scalar, [scalar], vector, matrix):
        with pytest.raises(ValueError):
            p.decode(bad)
        with pytest.raises(ValueError):
            p.query(bad)
        assert not verify_geometry_batch(v, c, d, p, bad, b)
    for bad_v in (matrix, [[scalar, 0]], [vector]):
        assert not verify_geometry(bad_v, c, d, p)
        assert not verify_geometry_batch(bad_v, c, d, p, ts, b)
    assert not verify_geometry_batch(v, c, d, p, ts, b, offset=scalar)
    assert not verify_geometry_batch(v, c, d, p, ts, b, bits=matrix)
    assert not verify_geometry_batch(v, c, d, p, ts, replace(b, ids=vector))
