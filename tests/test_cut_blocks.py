from dataclasses import replace
from itertools import product, combinations
import numpy as np
import pytest
from torchising.cut_blocks import (
    solve_cut_blocks as solve,
    verify_cut_blocks as verify,
    BlockLimit,
)


def test_exhaustive():
    rng = np.random.default_rng(7735)
    for n in range(10):
        for _ in range(12):
            i, j = rng.integers(max(1, n), size=(2, 4 * n))
            w = rng.integers(-10, 11, len(i))
            vals = [
                -9 + sum(int(c) * (x[a] ^ x[b]) for a, b, c in zip(i, j, w))
                for x in product(range(2), repeat=n)
            ]
            for maximum in [True, False]:
                d = dict(n=n, indices=(i, j), weights=w, maximize=maximum, offset=-9)
                p = solve(**d)
                assert verify(p, **d) == (max if maximum else min)(vals)


def test_blocks():
    d = dict(n=2048, indices=(range(2047), range(1, 2048)), weights=[1] * 2047)
    p = solve(**d)
    assert verify(p, **d) == 2047
    d = dict(
        n=5,
        indices=([0, 1, 2, 2, 3, 4, 2, 2], [1, 2, 0, 3, 4, 2, 3, 2]),
        weights=[-3, 5, 9, 4, 7, 1, -4, 3],
    )
    p = solve(**d)
    assert verify(p, **d) == 16 + 1 + 5
    for bad in [
        replace(p, value=True),
        replace(p, digest=""),
        replace(p, bits=b"\x02" * 5),
        replace(p, bits=bytes(5)),
        replace(p, orders=p.orders[:-1]),
        replace(p, orders=((0, 0, ()),) + p.orders[1:]),
        replace(p, orders=((2, -1, (0, 0)),) + p.orders[1:]),
    ]:
        with pytest.raises(ValueError):
            verify(bad, **d)
    for change in [
        dict(maximize=False),
        dict(offset=1),
        dict(weights=[3] + d["weights"][1:]),
    ]:
        with pytest.raises(ValueError):
            verify(p, **(d | change))


def test_limits():
    assert solve(2, ([0], [1]), [2**50]).value == 2**50
    for w in [True, 2.0, 1.5, np.nan, 2**50 + 1, -(2**63), np.uint64(2**64 - 1)]:
        with pytest.raises(ValueError):
            solve(2, ([0], [1]), [w])
    for i in [-1, 2, True, 0.5]:
        with pytest.raises(ValueError):
            solve(2, ([i], [1]), [1])
    with pytest.raises(ValueError):
        solve(2, ([0, 1], [1, 0]), [2**50, -(2**50)])
    for n in [21, 22]:
        edges = list(combinations(range(n), 2))
        d = dict(n=n, indices=tuple(zip(*edges)), weights=[1] * len(edges))
        if n == 22:
            with pytest.raises(BlockLimit):
                solve(**d)
        else:
            p = solve(**d)
            assert p.orders[0][1] >= 0 and verify(p, **d) == 110


def test_replay_coverage_and_order():
    d = dict(n=6, indices=([0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3]),
             weights=[-3, 4, 7, 1, -2, 3], offset=2**50 - 20)
    p = solve(**d)
    assert verify(p, **d) == p.value
    a, pin, order = p.orders[0]
    for plans in (p.orders[::-1], (p.orders[0],) * 2,
                  ((a, pin, order[:-1]), p.orders[1]),
                  ((a, pin, order + order[:1]), p.orders[1])):
        with pytest.raises(ValueError):
            verify(replace(p, orders=plans), **d)
    with pytest.raises(ValueError):
        verify(p, **(d | dict(indices=d["indices"][::-1])))
    with pytest.raises(ValueError):
        verify(replace(p, value=p.value + 1), **d)
