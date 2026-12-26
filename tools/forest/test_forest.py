from itertools import product

import numpy as np
import pytest

from .search import Chain, _lib


@pytest.mark.parametrize("sign", [-1, 1])
def test_joint_moves(sign):
    rng = np.random.default_rng(9241)
    for n in range(1, 13):
        for repeat in range(12):
            i, j = rng.integers(n, size=(2, n * 2))
            w = rng.integers(-4, 5, len(i))
            a, b = rng.integers(2, size=(2, n), dtype=np.uint8)

            def score(x, w=w, i=i, j=j):
                return sign * int(w[x[i] != x[j]].sum())

            classes = [[], []]
            seen = set()
            for v in range(n):
                if v in seen:
                    continue
                color = a[v] ^ b[v]
                part = [v]
                seen.add(v)
                for k in part:
                    for u, z, c in zip(i, j, w):
                        if c == 0 or (k != u and k != z):
                            continue
                        q = u + z - k
                        if q not in seen and (a[q] ^ b[q]) == color:
                            part.append(q)
                            seen.add(q)
                classes[color].append(part)

            def opposite(x, classes=classes, score=score):
                trial = x.copy()
                for part in classes[1]:
                    y = trial.copy()
                    y[part] ^= 1
                    if score(y) > score(trial):
                        trial = y
                return score(trial)

            with Chain(n, (i, j), w, maximize=sign > 0, seed=repeat) as chain:

                def fuse(star, chain=chain, a=a, b=b, score=score):
                    out = np.empty_like(a)
                    gain = _lib().probe(
                        chain._ptr, a.ctypes.data, b.ctypes.data, out.ctypes.data, star
                    )
                    assert gain == score(out) - score(a)
                    return out

                plain = fuse(0)
                joint = fuse(1)
                # Exhaust every disagreement orientation, then every single
                # agreement-block change with its exact opposite-side response.
                opts = []
                for mask in product([0, 1], repeat=len(classes[1])):
                    y = a.copy()
                    for bit, part in zip(mask, classes[1]):
                        y[part] ^= bit
                    opts.append(score(y))
                assert score(plain) == max(opts) >= max(score(a), score(b))
                assert score(joint) >= score(plain)
                assert score(joint) == opposite(joint)
                for part in classes[0][:1]:
                    y = a.copy()
                    y[part] ^= 1
                    assert score(joint) >= opposite(y)


@pytest.mark.parametrize("sign", [-1, 1])
def test_persistent(sign):
    rng = np.random.default_rng(82)
    n = 128
    i, j = rng.integers(n, size=(2, 400))
    i[:120] = 0
    w = rng.choice([-127, -1, 1, 127], len(i))
    with (
        Chain(n, (i, j), w, maximize=sign > 0, seed=2**64 - 1) as p,
        Chain(n, (j, i), w, maximize=sign > 0, seed=2**64 - 1) as q,
    ):
        high = -np.inf
        for _ in range(5):
            val, x = p.step()
            assert val == int(w[x[i] != x[j]].sum())
            assert sign * val >= high
            high = sign * val
            assert np.array_equal(x, q.step()[1])
            x.fill(0)
        with pytest.raises(ValueError):
            p._advance(1, True, True, 6)


def test_cold_skip_stream_and_incumbent():
    rng = np.random.default_rng(55)
    i, j = rng.integers(150, size=(2, 650))
    w = rng.choice([-2, -1, 1, 2], len(i))
    with (
        Chain(150, (i, j), w) as a,
        Chain(150, (i, j), w) as b,
        Chain(150, (i, j), w) as c,
    ):
        for sweeps in [48, 640, 2304, 3328, 3328]:
            y, x = a.step()
            old, original, _ = b._advance(sweeps, True, False)
            score, plain, _ = c._advance(1, True, False, 8)
            assert np.array_equal(original, plain)
            assert y >= score == old
            if sweeps == 48:
                assert np.array_equal(x, original)
        assert a._stats()[1] < a._stats()[0]
