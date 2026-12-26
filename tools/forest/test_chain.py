import copy
import math

import numpy as np
import pytest

from .search import Chain


def stream(seed):
    mask = 2**64 - 1
    while True:
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        a = seed
        a = ((a ^ (a >> 30)) * 0xBF58476D1CE4E5B9) & mask
        a = ((a ^ (a >> 27)) * 0x94D049BB133111EB) & mask
        yield a ^ (a >> 31)


@pytest.mark.parametrize("seed", [0, 2**64 - 1])
@pytest.mark.parametrize("sign", [-1, 1])
def test_scalar(seed, sign):
    rng = np.random.default_rng(615)
    for n in range(1, 15):
        i, j = rng.integers(n, size=(2, n * 5))
        w = rng.choice([-127, -4, -1, 0, 1, 3, 127], len(i))
        random = stream(next(stream(seed)))
        x = np.array([next(random) >> 63 for _ in range(n)])
        order = list(range(n))
        for k in range(n - 1, 0, -1):
            z = next(random) % (k + 1)
            order[k], order[z] = order[z], order[k]

        def score(x, i=i, j=j, w=w):
            return sign * int(w[x[i] != x[j]].sum())

        best = score(x)
        bits = x.copy()
        scale = math.sqrt(2 * int((w[i != j] ** 2).sum()) / n)
        with Chain(n, (i, j), w, maximize=sign == 1, seed=seed) as p:
            for full, count in [(True, 25), (False, 17), (True, 1)]:
                y, out, trace = p._advance(count, full, True)
                for t, row in enumerate(trace):
                    temp = scale * (
                        0.48 - 0.54 * t / count if full else 0.245 - 0.245 * t / count
                    )
                    if t + 2 >= count:
                        temp = 0
                    next(random)
                    for v, (a, g, accepted, s) in zip(order, row):
                        assert v == a
                        old = score(x)
                        x[v] ^= 1
                        delta = score(x) - old
                        assert g == delta
                        accept = delta > 0 or (
                            temp > 0
                            and (
                                delta == 0
                                or (next(random) >> 32)
                                < int(math.exp(delta / temp) * 2**32)
                            )
                        )
                        if not accept:
                            x[v] ^= 1
                        assert accepted == accept and s == score(x)
                    if score(x) > best:
                        best = score(x)
                        bits = x.copy()
                assert sign * y == best and np.array_equal(out, bits)
                out.fill(0)


def test_bounds():
    with Chain(0, ([], []), []) as p:
        assert p.step()[0] == 0
    with pytest.raises(RuntimeError):
        p.step()
    for args in [
        (0, ([0], [0]), [1]),
        (1, ([0], [0]), [128]),
        (2, ([0], [1]), [1.0]),
        (1, ([0], []), [1]),
        (200001, ([], []), []),
    ]:
        with pytest.raises(ValueError):
            Chain(*args)
    for seed in (-1, 2**64, True):
        with pytest.raises(ValueError):
            Chain(1, ([], []), [], seed=seed)
    with Chain(3, ([1, 0, 1], [0, 1, 1]), [127, -127, 2]) as p:
        assert p.step()[0] == 0
        for s in (0, 8193, True):
            with pytest.raises(ValueError):
                p._advance(s, True, False)
        with pytest.raises(TypeError):
            copy.deepcopy(p)


def test_replay():
    with (
        Chain(3, ([0, 1], [1, 2]), [-1, 1], seed=2) as p,
        Chain(3, ([1, 2], [0, 1]), [-1, 1], seed=2) as q,
    ):
        for k in (3, 11, 2):
            assert np.array_equal(p.step()[1], q.step()[1])
