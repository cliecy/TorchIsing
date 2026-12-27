from itertools import product

import numpy as np
import pytest

from .cut import CutChain
from .stall import StallChain


@pytest.mark.parametrize("maximize", [True, False])
@pytest.mark.parametrize("seed", [0, 2**64 - 1])
def test_escalation(maximize, seed):
    i = np.array([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 2])
    j = np.array([1, 2, 3, 4, 5, 6, 7, 0, 2, 0, 4, 2])
    w = np.array([127, -2, 3, -47, 1, -2, 27, 0, 41, -127, -52, 127])
    allx = np.array(list(product([0, 1], repeat=8)))
    exact = (allx[:, i] != allx[:, j]) @ w
    args = (8, (i, j), w)
    kw = {"seed": seed, "maximize": maximize}
    with (
        StallChain(*args, **kw) as a,
        StallChain(*args, **kw) as b,
        CutChain(*args, **kw) as old,
    ):
        prev = None
        for t in range(15):
            score, x = a.step()
            assert score == w[x[i] != x[j]].sum()
            if t < 5:
                v, y = old.step()
                assert v == score and np.array_equal(y, x)
            event = b.poll()
            if prev == score:
                assert event is None
            else:
                assert prev is None or (score > prev) == maximize
                assert event[0] == score and np.array_equal(event[1], x)
                event[1][:] = 2
            prev = score
            x[:] = 3
        assert a._stale >= 2 and a._round == 14
        assert prev == (max if maximize else min)(exact)
    with pytest.raises(RuntimeError):
        a.step()


def test_fallback():
    i = np.arange(150)
    args = 150, (i, (i + 3) % 150), np.ones(150, int)
    with StallChain(*args) as p, CutChain(*args) as q:
        for _ in range(8):
            a, x = p.step()
            b, y = q.step()
            assert a == b and np.array_equal(x, y)
        assert p._round == p._stale == 0


@pytest.mark.parametrize("maximize", [True, False])
def test_resume(maximize):
    from .cut import _explore

    rng = np.random.default_rng(20311)
    n = 124
    i, j = rng.integers(n, size=(2, n * 3))
    w = rng.choice([-127, -8, -1, 2, 57], len(i))
    seed = 2**64 - 1
    with StallChain(n, (i, j), w, seed=seed, maximize=maximize) as a:
        a._quota = 153
        for _ in range(60):
            k = a._round
            pending = a._parent
            value, x = a.step()
            assert value == int(w[x[i] != x[j]].sum())
            if pending and not a._parent:
                score, z = _explore(a, (seed + 1000003 * (k + 1)) % 2**64, 1400)
                assert a._round == k + 1
                assert np.array_equal(a._third, z) or np.array_equal(a._third, 1 - z)
                assert score == int(w[z[i] != z[j]].sum())
                break
        else:
            pytest.fail("long parent never completed")
        for _ in range(60):
            a.poll()
            if a._parent:
                break
        assert a._parent
    assert a._parent is None
    with pytest.raises(RuntimeError):
        a.poll()


def test_budget_and_close():
    i = np.arange(120)
    j = (i + 1) % len(i)
    w = np.resize([-1, 3, 51, -19], len(i))
    with StallChain(len(i), (i, j), w) as job:
        job.step()
        job._round, job._stale, job._route = 4, 2, True
        job._quota = 1
        job.step()
        assert job._parent
        for q in (0, -1, 2**31, 2**32 + 1):
            job._quota = q
            with pytest.raises(ValueError):
                job.step()
        job._quota = 2**31 - 1
        value, x = job.step()
        assert value == w[x[i] != x[j]].sum()
        assert not job._parent
    job.close()
    with pytest.raises(RuntimeError):
        job.poll()


@pytest.mark.parametrize("w", [-128, 128, 2**63])
def test_bad_weight(w):
    with pytest.raises(ValueError):
        StallChain(2, ([0], [1]), [w])
