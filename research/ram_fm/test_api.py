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


def test_layout_alias_and_pair_oracle():
    # One byte of padding forces an unaligned FP32 buffer. The field aliases V.
    v = np.ndarray((23, 16), "f", buffer=bytearray(23 * 16 * 4 + 1), offset=1)
    v[:] = (np.arange(v.size).reshape(v.shape) % 13 - 6) / 8
    v.flags.writeable = False
    for a in (v, v[::-1, ::-1], np.broadcast_to(v[:1], v.shape), np.asfortranarray(v)):
        w = a[:, 1]
        before = a.copy()
        value, x = solve(a, w, offset=-0.125)
        assert x.flags.owndata and not np.shares_memory(a, x)
        assert np.array_equal(a, before)
        selected = np.flatnonzero(x)
        expected = -0.125 + sum(float(w[i]) for i in selected)
        expected += sum(float(a[i, k]) * float(a[j, k])
                        for i in selected for j in selected if i < j
                        for k in range(a.shape[1]))
        assert value == expected


def test_view_limits_before_copy(monkeypatch):
    from . import api

    def unexpected(*args, **kwargs):
        pytest.fail("unsafe view reached copy or kernel")

    monkeypatch.setattr(api, "_kernel", unexpected)
    monkeypatch.setattr(np, "require", unexpected)
    a = np.ones(1, "f")
    for stride in (4, -4, 2**62):
        bad = np.lib.stride_tricks.as_strided(a, shape=(3,), strides=(stride,))
        with pytest.raises(ValueError, match="backing"):
            solve(bad[:, None], np.ones(3, "f"))
        with pytest.raises(ValueError, match="backing"):
            solve(np.ones((3, 1), "f"), bad)
    empty = np.empty(0, "f")
    forged = np.lib.stride_tricks.as_strided(empty, shape=(1, 1), strides=(0, 0))
    with pytest.raises(ValueError, match="backing"):
        solve(forged, a)
    for n in (0, 1048577):
        with pytest.raises(ValueError, match="shape"):
            solve(np.broadcast_to(a, (n, 1)), np.broadcast_to(a, (n,)))


def test_norm_and_unselected_invalid():
    v = np.zeros((3, 2), "f")
    w = np.ones(3, "f")
    for pair in [(1024, 2**-20), (1024, 2**-149), (0, np.inf), (np.nan, 0)]:
        v[-1] = pair
        with pytest.raises(ValueError):
            solve(v, w)
    v.fill(0)
    w[-1] = np.nan
    with pytest.raises(ValueError):
        solve(v, w)
