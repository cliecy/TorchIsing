import math
from itertools import product

import numpy as np
import pytest

from .api import _run, solve


def audit(v, w, x):
    u = v.astype(float) * x[:, None]
    return float(w.astype(float) @ x + (u[1:] * u[:-1].cumsum(0)).sum())


def test_small():
    g = np.random.default_rng(379365)
    for n in range(1, 12):
        v = g.integers(-8, 9, size=(n, 7)).astype("f") / 8
        w = g.integers(-8, 9, size=n).astype("f") / 8
        s, x = solve(v, w, offset=-0.5)
        assert (
            s == min(audit(v, w, np.array(y)) for y in product([0, 1], repeat=n)) - 0.5
        )
        assert audit(v, w, x) - 0.5 == s


@pytest.mark.parametrize(
    "n,k", [(19, 1), (57, 5), (403, 64), (1021, 15), (8192, 16), (8193, 17)]
)
def test_rows(n, k):
    g = np.random.default_rng(7318302 + n)
    v = g.standard_normal((n, k)).astype("f")[:, ::-1] / 4
    w = g.standard_normal(n).astype("f")
    for a in [v, np.broadcast_to(v[0], v.shape), np.zeros_like(v)]:
        for b in [w, (0.5 * ((a * a).sum(1) - a @ a.sum(0)) + 0.002 * w).astype("f")]:
            s, x = solve(a, b, seed=2**32 - 1)
            assert x.shape == (n,) and x.dtype == np.uint8 and (x <= 1).all()
            assert math.isclose(s, audit(a, b, x), abs_tol=1e-9, rel_tol=1e-11)
            assert s <= _run(a, b, 2**32 - 1, 0.0, 0)[0] <= 0
            x[:] = 3
            s2, y = solve(a, b, seed=2**32 - 1)
            assert s2 == s and (y <= 1).all()


def test_domain():
    v = np.zeros((19, 3), "f")
    w = np.zeros(19, "f")
    v[:, 0] = 1024
    w[0] = -(2**18)
    assert solve(v, w)[0] == -(2**18)
    for bad in [
        v * 2,
        v * np.nan,
        v.astype(float),
        v[0],
        v[:, :0],
        np.zeros((19, 65), "f"),
    ]:
        with pytest.raises(ValueError):
            solve(bad, w)
    for bad in [w * 2, w[:-1], w.astype(float), w + np.inf]:
        with pytest.raises(ValueError):
            solve(v, bad)
    for kw in [
        {"seed": True},
        {"seed": 2**32},
        {"seed": -1},
        {"offset": float("nan")},
        {"offset": 1e13},
    ]:
        with pytest.raises(ValueError):
            solve(v, w, **kw)


def test_near_collinear_and_strides():
    g = np.random.default_rng(3681022)
    v = g.normal(size=(3217, 9)).astype("f")
    v[:, 1:] = v[:, :1] + 0.01 * v[:, 1:]
    w = 0.5 * ((v * v).sum(1) - v @ v.sum(0)) + 0.003 * g.normal(size=len(v)).astype(
        "f"
    )
    v, w = v[::-1], w[::-1]
    value, bits = solve(v, w, seed=27)
    assert value <= _run(v, w, 27, 0.0, 3)[0]
    assert math.isclose(value, audit(v, w, bits), rel_tol=1e-11, abs_tol=1e-9)
