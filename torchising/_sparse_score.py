"""Sparse binary score checks independent of search transformations."""

from itertools import chain
from math import fsum

import numpy as np


def selected_sum(i, j, v, b, x, offset):
    y = x.astype(bool, copy=False)
    return fsum(chain((offset,), b[y], v[y[i] & y[j]]))


def needs_snapshot(b, v):
    # Below this conservative mass cap any subset of integral terms adds
    # exactly in binary64. The final offset then costs one rounded addition.
    mass = float(np.abs(b).sum() + np.abs(v).sum())
    if not np.isfinite(mass):
        raise ValueError("unsafe sparse mass")
    if (
        mass <= 2**52
        and np.equal(b, np.trunc(b)).all()
        and np.equal(v, np.trunc(v)).all()
    ):
        return 0.0
    return mass


def sensitive(mass, value, offset):
    # Revisit substantial cancellation either within the graph or against
    # the constant. Include the boundary and a margin for reduction error.
    return mass > 0 and (
        abs(value) <= mass / 8
        or abs(value + offset) <= (mass + abs(offset)) / 8
        or mass >= 2**52
    )


def corrected(i, j, v, b, x, raw, offset):
    mass = needs_snapshot(b, v)
    out = raw + offset
    if mass:
        for r, value in enumerate(raw):
            if sensitive(mass, value, offset):
                out[r] = selected_sum(i, j, v, b, x[r], offset)
    return out


def cut_score(selected, offset):
    """Rank and return from original crossing terms, rounding constants once."""
    # Preserve the vectorized integer fast path. Never infer exactness from
    # the rounded result or let a large constant participate in ranking.
    if (np.abs(selected).sum() <= 2**52
            and np.equal(selected, np.trunc(selected)).all()):
        raw = float(selected.sum())
        return raw, raw + offset
    raw = fsum(selected)
    return raw, fsum(chain((offset,), selected)) if offset else raw


def cut_proposals(i, j, w):
    """Fold hazardous parallel bonds without dropping original COO slots.

    Use integer units of the smallest binary quantum for the exceptional
    path. Require exact FP64 subset sums after folding, except for a single
    bond where only its sign matters and final scoring uses the originals.
    """
    mag = np.abs(w[i != j])
    peak = mag.max(initial=0.)
    if not peak or (mag.sum() <= 2**52 and peak <= 2**32 * np.min(
            mag, where=mag > 0, initial=np.inf)):
        return w
    if len(w) > 1_000_000:
        raise ValueError("extreme cut exceeds folding workspace")
    groups = {}
    scale = max(float(t).as_integer_ratio()[1] for t in w)
    for pos, (a, b, t) in enumerate(zip(i, j, w)):
        if a == b or not t:
            continue
        num, den = float(t).as_integer_ratio()
        key = (min(a, b), max(a, b))
        entry = groups.setdefault(key, [pos, 0])
        entry[1] += num * (scale // den)
    bonds = [(pos, units) for pos, units in groups.values() if units]
    if len(bonds) > 1:
        quantum = min(u & -u for _, u in bonds)
        if sum(abs(u) for _, u in bonds) > (2**53) * quantum:
            raise ValueError("unsafe cut dynamic range after parallel folding")
    folded = np.zeros_like(w)
    for pos, units in bonds:
        folded[pos] = units / scale
    return folded
