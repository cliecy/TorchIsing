"""Geometry reuse must not observe, suppress or reorder callback results."""

import numpy as np
import pytest

from torchising.layout_guard import (
    GuardedGeometry,
    _combine,
    fit_guarded_layout,
    optimize_guarded_layout,
)
from torchising.layout_search import _grid


@pytest.mark.parametrize("side", [2, 3, 4])
def test_table_and_fresh_callback(side):
    n = side**2
    w = np.exp(-_grid(n) / 2)
    x = np.random.default_rng(305).integers(2, size=(129, n))

    def value(row):
        return float((1 - np.exp(-row @ w)).sum() - 0.6 * row.sum())

    prior = fit_guarded_layout(x, list(map(value, x)))
    geometry = GuardedGeometry(side)

    def run(table, kind):
        rows = []

        def pay(mask):
            rows.append(tuple(mask))
            v = value(mask)
            if kind == "tied":
                v = round(v, 1)
            if kind == "constant":
                v = 7.0
            mask[:] = 1
            return v

        initial, rounds = (6, 2) if side == 2 else (13, 6)
        result = optimize_guarded_layout(
            pay, prior, seed=804, initial=initial, rounds=rounds, geometry=table
        )
        assert result["calls"] == len(rows) == len(set(rows)) == initial + rounds * 4
        return result, rows

    for kind in ("varied", "tied", "constant"):
        a, trace = run(None, kind)
        b, other = run(geometry, kind)
        assert a == b and trace == other
        if kind == "constant":
            assert b["value"] == 7 and b["best"] == list(trace[0])
        elif side > 2 and kind == "varied":
            assert a["transfer"]


@pytest.mark.parametrize("n", [4, 9, 16, 25, 64, 81])
def test_packed_combinations_and_ties(n):
    rng = np.random.default_rng(n)
    parent = rng.integers(2, size=n)
    opts = parent ^ np.eye(n, dtype=int)
    seen = opts[::2]
    merits = [np.zeros(n), rng.normal(size=n)]
    rows, valid = _combine(opts, parent, seen, *merits)
    expected = list(opts)
    for merit in merits:
        edits = opts[np.argsort(-merit)[:16]] ^ parent
        for first in edits[:8]:
            mask = first.copy()
            for edit in edits:
                if not (mask & edit).any():
                    mask |= edit
                    expected.append(parent ^ mask)
                    if mask.sum() >= 7:
                        break
    np.testing.assert_array_equal(rows, np.unique(expected, axis=0))
    assert valid.tolist() == [tuple(z) not in set(map(tuple, seen)) for z in rows]


def test_bad_table_and_callback_exit():
    prior = fit_guarded_layout([[0] * 9], [0])
    for side in (1, True, 5, 3.0):
        with pytest.raises(ValueError):
            GuardedGeometry(side)
    calls = []

    def pay(x):
        calls.append(tuple(x))
        if len(calls) == 9:
            raise LookupError("measurement")
        return 1

    with pytest.raises(ValueError, match="geometry"):
        optimize_guarded_layout(pay, prior, geometry=GuardedGeometry(2))
    assert not calls
    with pytest.raises(LookupError, match="measurement"):
        optimize_guarded_layout(pay, prior, geometry=GuardedGeometry(3))
    assert len(calls) == 9


@pytest.mark.parametrize("side", [2, 3, 4, 5, 8, 9])
def test_vectorized_columns_match_streaming(side):
    from torchising.layout_guard import _Geometry, _geometry

    d2 = _grid(side**2)
    optimized = _Geometry(d2)
    rng = np.random.default_rng(197)
    for count in (13, 24, 47):
        x = rng.integers(2, size=(count, side**2))
        np.testing.assert_array_equal(optimized._features(x), _geometry(x, d2))


def test_geometry_cannot_be_relabelled():
    table = GuardedGeometry(2)
    with pytest.raises(AttributeError):
        table.side = 3
    for array in (table._bits, table._table, table._weight):
        with pytest.raises(ValueError):
            array.flat[0] = 1
