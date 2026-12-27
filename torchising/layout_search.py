"""Experimental transfer search for binary designs on aligned square grids.

Assumes a common row-major mapping and approximately rotation/reflection
invariant source statistics. This is direct maximization, without an FM
or Ising solver. For modest grids only (dense cubic linear algebra).
"""

from dataclasses import dataclass
from math import isqrt

import numpy as np


def _grid(n):
    side = isqrt(n)
    if side < 2 or side**2 != n:
        raise ValueError("expected a square grid of at least 2 by 2")
    xy = np.indices((side, side)).reshape(2, n).T
    return ((xy[:, None] - xy) ** 2).sum(2)


def _features(x, d2):
    x = x.astype(float)
    n = x.sum(1)
    columns = [np.ones(len(x)), n, n * n / (x.shape[1] / 2)]
    for width in (0.6, 1.0, 1.8):
        w = np.exp(-0.5 * d2 / width**2)
        crowd = x @ w
        other = crowd - x
        columns.extend(
            [
                np.exp(-crowd).sum(1),
                np.log1p(crowd).sum(1),
                (x * other).sum(1),
                (x / (1 + other)).sum(1),
                (x * w.sum(1)).sum(1),
                (x * np.exp(-other)).sum(1),
            ]
        )
    return np.column_stack(columns)


@dataclass(frozen=True)
class LayoutPrior:
    """A source winner and geometry coefficients. Contains no target data."""

    template: tuple[int, ...]
    coefficients: tuple[float, ...]


def fit_layout(designs, responses):
    """Fit from independent binary source designs and their scalar rewards.

    Accepts a (samples, sites) binary array and one response per row or a
    (samples, sources) matrix on a common scale. Each site is one grid cell.
    """
    x = np.asarray(designs)
    y = np.asarray(responses, dtype=float)
    if x.ndim != 2 or not len(x) or not np.isin(x, [0, 1]).all():
        raise ValueError("expected nonempty binary design matrix")
    if (
        y.ndim not in (1, 2)
        or len(y) != len(x)
        or not y.size
        or not np.isfinite(y).all()
    ):
        raise ValueError("expected finite responses matching the designs")
    if y.ndim == 2:
        y = y.mean(1)
    phi = _features(x, _grid(x.shape[1]))
    coef = np.linalg.solve(phi.T @ phi + 1e-4 * np.eye(phi.shape[1]), phi.T @ y)
    if not np.isfinite(coef).all():
        raise ValueError("nonfinite fitted prior")
    return LayoutPrior(tuple(map(int, x[y.argmax()])), tuple(map(float, coef)))


def _edits(x, y, coef, d2, beam):
    n = x.shape[1]
    best = x[y.argmax()]
    residual = y - _features(x, d2) @ coef
    delta = x - best
    scale = np.sqrt(1 + 0.15 * np.count_nonzero(delta, axis=1))
    a = delta / scale[:, None]
    target = (residual - residual[y.argmax()]) / scale
    cov = np.linalg.inv(0.25 * np.eye(n) + a.T @ a)
    slope = cov @ a.T @ target
    # Heuristic uncertainty bonus, not a calibrated predictive interval.
    sd = np.sqrt(cov.diagonal() * np.mean((a @ slope - target) ** 2))
    eye = np.eye(n, dtype=int)
    i, j = np.where((d2 <= 5) & (best[:, None] > best))
    options = np.vstack([best ^ eye, best ^ eye[i] ^ eye[j]])
    moves = options - best
    predicted = _features(options, d2) @ coef + moves @ slope
    merit = predicted + np.abs(moves) @ sd
    if beam:
        # Combine pairs of disjoint edits from two shortlists. Recompute
        # nonlinear coverage and joint uncertainty on each combined mask.
        candidates = [options]
        for ranking in (predicted, merit):
            top = moves[np.argsort(-ranking)[:14]]
            left, right = np.triu_indices(len(top), 1)
            pairs = top[left] + top[right]
            candidates.append(best + pairs[np.abs(pairs).max(axis=1) == 1])
        options = np.unique(np.vstack(candidates), axis=0)
        moves = options - best
        joint = np.sqrt(np.maximum(0, ((moves @ cov) * moves).sum(1)))
        merit = (
            _features(options, d2) @ coef + moves @ slope + 0.4 * np.median(sd) * joint
        )
    return options[np.argsort(-merit)]


def optimize_layout(objective, prior, *, seed=0, initial=24, rounds=10, beam=False):
    """Maximize a finite scalar callback with initial + 4*rounds unique calls.

    Initial points are uniform. Two batches try distinct grid symmetries.
    The remaining batches search individual edits and short exchanges.
    With beam=True also rescore paired edits from two shortlists.
    Every batch is fixed before its first evaluation. The prior requires
    separately paid source data. Only target calls are in the return count.
    """
    n = len(prior.template)
    d2 = _grid(n)
    side = isqrt(n)
    if (
        any(type(v) is not int or v < 1 for v in (initial, rounds))
        or initial + 4 * rounds > 2**n
    ):
        raise ValueError("positive budgets must fit the binary domain")
    z = np.asarray(prior.template)
    coef = np.asarray(prior.coefficients, float)
    if (
        z.shape != (n,)
        or not np.isin(z, [0, 1]).all()
        or coef.shape != (21,)
        or not np.isfinite(coef).all()
    ):
        raise ValueError("invalid prior")
    grid = z.astype(int).reshape(side, side)
    pool = [np.rot90(g, k).ravel() for k in range(4) for g in (grid, grid.T)]
    init, rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    data = {}

    def measure(key):
        value = float(objective(np.array(key)))
        if not np.isfinite(value):
            raise ValueError("nonfinite objective")
        data[key] = value

    while len(data) < initial:
        key = tuple(init.integers(2, size=n).tolist())
        if key not in data:
            measure(key)
    for step in range(rounds):
        x = np.array(list(data))
        y = np.array(list(data.values()))
        batch = []

        def offer(row, batch=batch):
            k = tuple(row.tolist())
            if k not in data and k not in batch and len(batch) < 4:
                batch.append(k)

        if step < 2:
            for row in pool:
                offer(row)
            options = x[y.argmax()] ^ np.eye(n, dtype=int)[rng.permutation(n)]
        else:
            k = y[:-4].argmax()
            mask = x[-4:] ^ x[k]
            good = (mask.sum(1) == 1) & (y[-4:] > y[k])
            if good.sum() > 1:
                offer(x[k] ^ np.any(mask[good], axis=0))
            options = _edits(x, y, coef, d2, beam)
        for row in options:
            if len(batch) == 4:
                break
            offer(row)
        while len(batch) < 4:
            offer(rng.integers(2, size=n))
        for key in batch:
            measure(key)
    best = max(data, key=data.get)
    return {"best": list(best), "value": data[best], "calls": len(data)}


def train_layout(sources, side=8, *, random_masks=2048, seed=90714):
    """Build a common training bank and return (prior, true source calls).

    Up to 1 + n(n+1)/2 + 3 n(n+1)/2 + random_masks designs per
    source for n sites. To use existing observations directly call
    fit_layout(designs, responses).
    """
    if (
        not sources
        or type(side) is not int
        or side < 2
        or type(random_masks) is not int
        or random_masks < 0
    ):
        raise ValueError("invalid sources, grid or budget")
    cache = {}

    def value(x):
        key = tuple(x.tolist())
        if key not in cache:
            scores = [float(f(x.copy())) for f in sources]
            if not np.isfinite(scores).all():
                raise ValueError("invalid source reward")
            cache[key] = scores
        return np.mean(cache[key])

    n = side**2
    eye = np.eye(n, dtype=int)
    x = np.zeros(n, int)
    chain = [x]
    value(x)
    for _ in range(n):
        pool = x ^ eye[x == 0]
        x = pool[np.argmax(list(map(value, pool)))]
        chain.append(x)
    anchor = chain[np.argmax(list(map(value, chain)))]
    for _ in range(3):
        candidates = [anchor]
        for i in range(n):
            z = anchor ^ eye[i]
            candidates.extend([z, *list(z ^ eye[i + 1 :])])
        best = candidates[np.argmax(list(map(value, candidates)))]
        if np.array_equal(best, anchor):
            break
        anchor = best
    rng = np.random.default_rng(seed)
    for _ in range(random_masks):
        value((rng.random(n) < rng.uniform(0.2, 0.7)).astype(int))
    return fit_layout(list(cache), list(cache.values())), len(cache) * len(sources)
