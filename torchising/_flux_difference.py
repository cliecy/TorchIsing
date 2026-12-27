"""Certify a strict FM ordering using only changed entries and a bounded projection."""

from math import isfinite


def interval(a, w, x, y, projection, radius):
    """Integer lo, hi and denominator for E(x) - E(y), or None for dense changes.

    projection approximates A.T @ y to absolute error <= radius in each
    component. Costs do not include the common offset. Inputs come from Audit.
    """
    ids = (x != y).nonzero().flatten()
    if ids.numel() * a.size(1) > 8192 or not isfinite(radius):
        return None
    # A common denominator avoids both cancellation and repeated rescaling.
    factors = a.index_select(0, ids).cpu().flatten().tolist()
    values = (
        factors + w.index_select(0, ids).cpu().tolist() + projection.tolist() + [radius]
    )
    ratios = [q.as_integer_ratio() for q in values]
    unit = max(den for _, den in ratios)
    scaled = [num * (unit // den) for num, den in ratios]
    k = a.size(1)
    delta = [0] * k
    total = 0
    for i, bit in enumerate(x.index_select(0, ids).tolist()):
        sign = 1 if bit else -1
        total += sign * 2 * unit * scaled[len(factors) + i]
        for j in range(k):
            v = scaled[i * k + j]
            delta[j] += sign * v
            total -= sign * v * v
    # 2(E_x-E_y) = 2w.d - diag.d + (A.T d).(2 A.T y + A.T d).
    for h, z in zip(delta, scaled[-k - 1 : -1]):
        total += h * (2 * z + h)
    error = 2 * scaled[-1] * sum(map(abs, delta))
    return total - error, total + error, 2 * unit * unit


def strict_winner(a, w, choices, projection, mass, depth):
    # Binary64 reduction of binary-selected entries has at most depth
    # additions along each path. Use an absolute floor for underflow and
    # a factor of eight for rounding the positive mass and the bound.
    radius = max(1.0, mass) * (8 * depth * 2.0**-52)
    for x in choices[1:]:
        bounds = interval(a, w, x, choices[0], projection, radius)
        if bounds is None or bounds[0] <= 0:
            return False
    return True
