import ctypes as C

import numpy as np
import pytest

from .search import Chain, _lib


def patch(model, vertices, width):
    v = np.array(vertices, dtype=np.int32)
    out = np.empty(model._n, np.uint8)
    fn = _lib().test_patch
    fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_void_p]
    result = fn(model._ptr, v.ctypes.data, len(v), width, out.ctypes.data)
    return result * model._sign, out


@pytest.mark.parametrize("sign", [1, -1])
def test_strip_exact(sign):
    rng = np.random.default_rng(78123)
    for h, w in [(3, 1), (4, 2), (4, 3), (3, 4), (2, 6), (1, 8)]:
        n = h * w
        cells = np.arange(n).reshape(h, w)
        links = list(zip(cells[:, 1:].flat, cells[:, :-1].flat)) + list(
            zip(cells[1:].flat, cells[:-1].flat)
        )
        links += links[::-1] + [(u, n + u % 2) for u in range(n)] + [(1, 1), (n, n + 1)]
        i, j = np.asarray(links).T
        weights = rng.integers(-127, 128, len(i))
        with Chain(n + 2, (i, j), weights, maximize=sign > 0) as p:
            before = p.step()[1]
            val, out = patch(p, range(n), w)
            assert np.array_equal(out[n:], before[n:])
            states = np.tile(before, (2**n, 1))
            states[:, :n] = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
            assert sign * val == np.max(
                (states[:, i] != states[:, j]) @ (weights * sign)
            )
            assert val == weights[out[i] != out[j]].sum()

            assert np.array_equal(patch(p, [0, 1, 1, 2], 2)[1], out)


def test_chord_rejected():
    with Chain(4, ([0, 1, 2, 0], [1, 2, 3, 3]), [1, 1, 1, 1]) as p:
        y, x = p.step()
        value, actual = patch(p, range(4), 2)
        assert y == value and np.array_equal(x, actual)


@pytest.mark.parametrize("periodic", [True, False])
def test_discovery(periodic):
    rng = np.random.default_rng(74)
    a = rng.permutation(23 * 26).reshape(23, 26)
    links = []
    for b in (a, a.T):
        links += list(zip(b[1:].flat, b[:-1].flat))
        if periodic:
            links += list(zip(b[0], b[-1]))
    rng.shuffle(links)
    i, j = np.asarray(links).T
    w = rng.choice([-1, 1], len(i))
    with Chain(a.size, (i, j), w, seed=85) as p:
        first = p.step()[0]
        for _ in range(4):
            y, x = p.step()
            assert y == w[x[i] != x[j]].sum() and y >= first
        fn = _lib().patches
        fn.argtypes = [C.c_void_p]
        fn.restype = C.c_uint64
        assert fn(p._ptr) > 0


def test_continuation():
    rng = np.random.default_rng(1)
    i, j = rng.integers(1800, size=(2, 9000))
    args = (1800, (i, j), rng.integers(-4, 5, len(i)))
    with Chain(*args) as p, Chain(*args) as q:
        for sweeps in [48, 640, 2304, 3328]:
            y, x = q._advance(1, True, False, 10)[:2]
            while p._stats()[-1] < q._stats()[-1] or p._stats()[0] == 0:
                score, out = p.step()
            assert score == y and np.array_equal(x, out)
            assert p._stats() == q._stats()
