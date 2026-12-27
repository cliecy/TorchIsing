import itertools
import numpy as np
import pytest
from .field import Field


def test_sign_and_trace():
    rng = np.random.default_rng(607701)
    for n in range(1, 10):
        i, j = rng.integers(n, size=(2, 5 * n))
        w = rng.integers(-5, 6, len(i))
        b = rng.integers(-7, 8, n)
        off = -(2**62)

        def score(x):
            return (
                off
                + sum(int(c) * int(x[u]) * int(x[v]) for u, v, c in zip(i, j, w))
                + sum(int(c) * int(z) for c, z in zip(b, x))
            )

        all_values = list(map(score, itertools.product((0, 1), repeat=n)))
        for mx in (False, True):
            model = Field((i, j), w, linear=b, offset=off, maximize=mx)
            for seed in (0, 2**64 - 1):
                val, x = model.step(seed)
                assert score(x) == val and min(all_values) <= val <= max(all_values)
                if n <= 2:
                    assert val == (max if mx else min)(all_values)
                assert np.array_equal(model.step(seed)[1], x)
                base = model.step(seed, pairs=0)[0]
                assert val >= base if mx else val <= base


def test_limits():
    z = np.empty(0, int)
    b = np.array([2**28])
    model = Field((z, z), z, linear=b, offset=2**62, maximize=True)
    b.fill(0)
    assert model.step(0)[0] == 2**62 + 2**28
    assert Field((z, z), z, linear=b).step(0)[0] == 0
    for kw in (
        dict(seed=True),
        dict(seed=-1),
        dict(seed=2**64),
        dict(seed=0, steps=16385),
        dict(seed=0, pairs=-1),
    ):
        with pytest.raises(ValueError):
            model.step(**kw)
    for bad in (
        z,
        np.zeros(1025, int),
        np.array([2**28, 1]),
        np.array([2**64 - 1], np.uint64),
        np.ones(2, float),
        np.ones((1, 1), int),
    ):
        with pytest.raises(ValueError):
            Field((z, z), z, linear=bad)
    for bad in (dict(offset=2**62 + 1), dict(maximize=1), dict(offset=0.0)):
        with pytest.raises(ValueError):
            Field((z, z), z, linear=b, **bad)
    for endpoint in (-1, 1):
        with pytest.raises(ValueError):
            Field((np.array([endpoint]), b), b, linear=b)
    with pytest.raises(ValueError):
        Field((b, b), z, linear=b)
    with pytest.raises(ValueError):
        Field((b, b), np.zeros(524289, int), linear=b)


def test_checked_model_and_ties():
    import copy
    import pickle

    z = np.zeros(3, dtype=np.int64)
    i = np.array([0, 1, 2])
    j = np.array([1, 0, 2])
    w = np.array([7, -7, 3])
    linear = np.array([0, 0, -3])
    for a in (i, j, w, linear):
        a.flags.writeable = False
    for maximize in (False, True):
        for offset in (-2**62, 2**62):
            m = Field((i[::-1], j[::-1]), w[::-1], linear=linear,
                      offset=offset, maximize=maximize)
            v, x = m.step(1, steps=0, pairs=0)
            assert v == offset and x.dtype == np.uint8 and np.array_equal(x, z)
            x.fill(1)
            assert np.array_equal(m.step(1)[1], z)
            with pytest.raises(AttributeError):
                m._n = 1
            for op in (copy.copy, copy.deepcopy, pickle.dumps):
                with pytest.raises(TypeError):
                    op(m)
    with pytest.raises(ValueError):
        Field((i, j), np.array([2**28, -(2**28), 0]), linear=z)


def test_loader_refuses_missing_and_linked_files(tmp_path, monkeypatch):
    from . import field

    monkeypatch.setattr(field, "__file__", str(tmp_path / "field.py"))
    field._native.cache_clear()
    with pytest.raises(OSError, match="regular kernel"):
        field._native()
    target = tmp_path / "other"
    target.touch()
    (tmp_path / "kernel.so").symlink_to(target)
    with pytest.raises(OSError, match="regular kernel"):
        field._native()
