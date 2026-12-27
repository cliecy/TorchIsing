from dataclasses import replace
from itertools import combinations, product
import random
import pytest
import numpy as np
from tools.cube.exact import (
    solve,
    verify,
    solve_qubo,
    verify_qubo,
    BlockLimit,
    _binding,
    _problem,
)


def test_brute():
    rng = random.Random(894237)
    for n in range(13):
        for _ in range(4):
            e = list(combinations(range(n), 2))
            if n:
                e.extend([(0, n - 1), (n - 1, 0), (0, 0)])
            i, j = zip(*e) if e else ([], [])
            w = rng.choices([-11, -2, 0, 2, 9], k=len(e))
            b = rng.choices([-11, 0, 13], k=n)

            def value(x, qubo):
                if qubo:
                    return (
                        5
                        + sum(c * t for c, t in zip(b, x))
                        + sum(c * x[u] * x[v] for (u, v), c in zip(e, w))
                    )
                return 5 + sum(c * (x[u] ^ x[v]) for (u, v), c in zip(e, w))

            for qubo in [True, False]:
                vals = [value(x, qubo) for x in product([0, 1], repeat=n)]
                for direction in [True, False]:
                    kw = dict(maximize=direction, offset=5)
                    if qubo:
                        kw.update(indices=(i, j), values=w, linear=b)
                        p = solve_qubo(**kw)
                        actual, x = verify_qubo(p, **kw)
                    else:
                        kw.update(n=n, indices=(i, j), weights=w)
                        p = solve(**kw)
                        actual, x = verify(p, **kw), p.bits
                    assert (
                        value(x, qubo)
                        == actual
                        == (max(vals) if direction else min(vals))
                    )


def test_corrupt():
    i, j = zip(*combinations(range(12), 2))
    w = random.Random(51461).choices([-7, 1, 9], k=len(i))
    args = (12, (i, j), w)
    p = solve(*args)
    assert p == solve(*args)
    digest = _problem(*args, True, 0)[2]

    def forge(tree, bits=p.bits, value=p.value):
        return replace(
            p,
            bits=bits,
            value=value,
            tree=tree,
            binding=_binding(digest, bits, value, tree),
        )

    def framed(x):
        return len(x).to_bytes(4, "little") + x

    t = p.tree[4:]
    assert t[0] in (2, 3)
    for z in [t[:-1], t + t, b"\0", b"\1", b"\xff", bytes([t[0] + 2]) + t[1:], b""]:
        with pytest.raises(ValueError):
            verify(forge(framed(z)), *args)
    for bad in [
        forge(p.tree, bytes(12), 0),
        replace(p, value=True),
        replace(p, bits=bytes(v ^ 1 for v in p.bits)),
        replace(p, bits=bytes([2]) * 12),
        None,
    ]:
        with pytest.raises(ValueError):
            verify(bad, *args)
    with pytest.raises(ValueError):
        verify(p, *args, maximize=False)
    with pytest.raises(ValueError):
        verify(p, *args, offset=1)
    with pytest.raises(ValueError):
        verify(p, 12, (i, j), [-v for v in w])
    with pytest.raises(BlockLimit):
        solve(*args, limit=1)


def test_limits():
    for n in (0, 12, 2048):
        d = (n, ([], []), [])
        assert verify(solve(*d), *d) == 0
    d = (3, ([0, 1, 2], [1, 0, 2]), [1, -1, 3])
    assert verify(solve(*d), *d) == 0
    for a in [True, 2**50 + 1, 1.0, np.nan, -(2**63), np.uint64(2**64 - 1)]:
        with pytest.raises(ValueError):
            solve(2, ([0], [1]), [a])
    with pytest.raises(ValueError):
        solve(2, ([0, 1], [1, 0]), [2**50, -(2**50)])
    with pytest.raises(ValueError):
        solve(2, ([0], [2]), [1])
    with pytest.raises(ValueError):
        solve(2049, ([], []), [])
    with pytest.raises(BlockLimit):
        solve(31, (range(31), list(range(1, 31)) + [0]), [1] * 31)
    for c in (-(2**50), 2**50):
        d = (2, ([0], [1]), [c])
        assert verify(solve(*d), *d) == max(c, 0)
