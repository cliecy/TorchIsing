import numpy as np
import pytest

from .search import Chain


@pytest.mark.parametrize("maximize", [True, False])
def test_poll_and_pinned_opening(maximize):
    rng = np.random.default_rng(229)
    n = 205
    i = np.arange(200)
    j = rng.integers(200, 203, 200)
    i, j = np.r_[i, i, i[:5]], np.r_[j, (i + 1) % 200, j[:5]]
    w = rng.choice([-127, -3, 1, 4, 127], len(i))
    args = n, (i, j), w
    with (
        Chain(*args, seed=2**64 - 1, maximize=maximize) as a,
        Chain(*args, seed=2**64 - 1, maximize=maximize) as b,
    ):
        last = None
        for k in range(25):
            y, x = a.step()
            event = b.poll() if k != 9 else b.step()
            assert y == int(w[x[i] != x[j]].sum())
            if k != 9 and y == last:
                assert event is None
            else:
                assert event[0] == y and np.array_equal(event[1], x)
                event[1][:] = 2
            last = y
        assert a._stats()[-1] < 15


def test_empty_poll():
    with Chain(0, ([], []), []) as p:
        assert p.poll()[0] == 0
        assert p.poll() is None
    with pytest.raises(RuntimeError):
        p.poll()


def test_fast_draws():
    rng = np.random.default_rng(67)
    for n in [2, 29, 81]:
        i, j = rng.integers(n, size=(2, n * 6))
        w = rng.choice([-127, -1, 0, 1, 127], len(i))
        with Chain(n, (i, j), w) as a, Chain(n, (i, j), w) as b:
            for s in [1, 17, 83, 100]:
                y, x, _ = a._advance(s, True, False)
                v, z, _ = b._advance(s, True, True)
                assert v == y and np.array_equal(x, z)
