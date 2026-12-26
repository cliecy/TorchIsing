from itertools import product

import numpy as np
import pytest

from .cut import CutChain


@pytest.mark.parametrize("maximize", [False, True])
def test_bound(maximize):
    rng = np.random.default_rng(55)
    for n in range(1, 10):
        allf = np.array(list(product([0, 1], repeat=n)))
        for r in range(15):
            i, j = rng.integers(n, size=(2, n * 5))
            w = rng.choice([-127, -3, -1, 0, 1, 4, 127], len(i))
            x, y, g = rng.integers(2, size=(3, n))

            def score(t, i=i, j=j, w=w):
                return w[t[i] != t[j]].sum()

            s = 1 if maximize else -1
            b = s * w * (1 - 2 * (x[i] ^ x[j]))
            d = x ^ y
            z = x ^ g
            sig = d[i] - d[j]
            if r % 2:
                sig = np.where(sig, sig, z[i] - z[j])

            def model(f, i=i, j=j, b=b, sig=sig):
                df = f[..., i] - f[..., j]
                return np.where(b < 0, b * abs(df), b * sig * df).sum(axis=-1)

            with CutChain(n, (i, j), w, maximize=maximize) as p:
                val, t, lb = p.combine(x, y, g if r % 2 else None)
                assert lb == model(allf).max() == model(x ^ t)
                assert model(d) == s * (score(y) - score(x))
                assert val == score(t) and s * val >= s * score(x) + lb >= max(
                    s * score(x), s * score(y)
                )
                assert np.all(model(allf) <= ((allf[:, i] ^ allf[:, j]) * b).sum(1))


def test_path():
    n = 150000
    i = np.r_[np.arange(n - 1), 0]
    j = np.r_[np.arange(1, n), n - 1]
    with CutChain(n, (i, j), np.r_[np.full(n - 1, -127), 127]) as p:
        x = np.zeros(n, int)
        y = x.copy()
        y[0] = 1
        assert p.combine(x, y)[::2] == (0, 0)


def test_invalid():
    with CutChain(0, ([], []), []) as p:
        assert p.combine([], [])[0] == 0
    with CutChain(1, ([0], [0]), [-127]) as p:
        for bad in [[], [-1], [2], [1.5], [[0]], [np.nan]]:
            with pytest.raises(ValueError):
                p.combine([1], [0], bad)
    with pytest.raises(RuntimeError):
        p.combine([1], [0])


@pytest.mark.parametrize("maximize", [False, True])
def test_search(maximize):
    rng = np.random.default_rng(113)
    for weights in [[1, -1], [1, 2, -127, 127]]:
        i, j = rng.integers(67, size=(2, 201))
        w = rng.choice(weights, len(i))
        args = (67, (i, j), w)
        with (
            CutChain(*args, seed=2**64 - 1, maximize=maximize) as p,
            CutChain(*args, seed=2**64 - 1, maximize=maximize) as q,
        ):
            prev = None
            for k in range(15):
                y, x = p.step()
                r = q.poll()
                assert y == w[x[i] != x[j]].sum()
                if y == prev:
                    assert r is None
                else:
                    assert prev is None or (y > prev) == maximize
                    assert r[0] == y and np.array_equal(r[1], x)
                    r[1][:] = 3
                prev = y
                x[:] = 3
            assert p._route == (127 in weights)
        with pytest.raises(RuntimeError):
            p.step()


def test_parallel_mass():
    a = np.zeros(1000000, dtype=np.int32)
    with CutChain(2, (a, a + 1), a + 127) as p:
        assert p.combine([1, 1], [1, 0])[::2] == (127000000, 127000000)


def test_zero():
    with CutChain(2, ([0, 1, 0], [1, 0, 0]), [127, -127, 127]) as p:
        assert p.combine([1, 1], [1, 0])[::2] == (0, 0)
