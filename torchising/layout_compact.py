"""Optional two-stage search with source prototypes and paid local corrections."""

from dataclasses import dataclass
from math import isqrt

import numpy as np

from .fmqa_ridge import LocalRidge
from .layout_guard import _agreement, _geometry
from .layout_search import _grid


@dataclass(frozen=True)
class CompactPrior:
    """Source regression coefficients and row-major grid prototypes."""

    coefficients: tuple[float, ...]
    prototypes: tuple[tuple[int, ...], ...]


def _spread(d, rng, k):
    w = np.exp(-d / 2)
    gain = 1 - np.exp(-w)
    covered = np.zeros(len(d))
    x = np.zeros(len(d), int)
    for _ in range(k):
        benefit = (np.exp(-covered) @ gain) * rng.uniform(0.85, 1.15, len(d))
        benefit[x > 0] = -np.inf
        i = benefit.argmax()
        x[i] = 1
        covered += w[i]
    return x


def source_designs(side=8, count=1000, *, seed=13713):
    """Generate unique independent masks without consulting a target."""
    if (
        type(side) is not int
        or side < 3
        or type(count) is not int
        or not 1 <= count <= 2 ** (side**2)
    ):
        raise ValueError(
            "need a square grid of side at least three and a feasible budget"
        )
    n = side**2
    d = _grid(n)
    rng = np.random.default_rng(seed)
    rows = {}
    attempts = 0
    while len(rows) < count:
        if attempts > 10 * count:
            row = rng.integers(2, size=n)
        elif len(rows) % 2:
            row = rng.random(n) < rng.uniform(0.2, 0.7)
        else:
            row = _spread(d, rng, rng.integers(n // 4, 2 * n // 3))
        rows[tuple(row)] = None
        attempts += 1
    return np.asarray(list(rows), int)


def _neighbors(best, d):
    eye = np.eye(len(best), dtype=int)
    i, j = np.where((d <= 5) & (best[:, None] > best))
    return np.vstack([best ^ eye, best ^ eye[i] ^ eye[j]])


def fit_compact_layout(designs, rewards):
    """Fit from independent binary rows and comparable scalar rewards.

    Accept one value per row or a matrix with a column per source.
    A compact prior stores only the fit and a short sequence of proposals.
    """
    x = np.asarray(designs)
    y = np.asarray(rewards, dtype=float)
    if (
        x.ndim != 2
        or not len(x)
        or not np.isin(x, [0, 1]).all()
        or y.ndim not in (1, 2)
        or len(x) != len(y)
        or not y.size
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid source designs or rewards")
    n = x.shape[1]
    d = _grid(n)
    x = x.astype(int)
    y = y.reshape(len(x), -1).mean(1)
    phi = np.vstack([_geometry(v, d) for v in np.array_split(x, 1 + len(x) // 256)])
    c = np.linalg.solve(phi.T @ phi + 0.002 * np.eye(phi.shape[1]), phi.T @ y)
    if not np.isfinite(c).all():
        raise ValueError("invalid fit")
    rng = np.random.default_rng(29711)
    anchor = x[y.argmax()]
    sizes = np.rint(np.arange(9, 22) * n / 32).astype(int)
    elite = {}
    for row in [anchor, *[_spread(d, rng, k) for k in sizes]]:
        for _ in range(14):
            opts = np.vstack([row, _neighbors(row, d)])
            score = _geometry(opts, d) @ c
            i = score.argmax()
            row = opts[i]
            if not i:
                break
        elite[tuple(row)] = score[i]
    pool = sorted(elite, key=elite.get, reverse=True)[:8]
    side = isqrt(n)
    g = anchor.reshape(side, side)
    pool.extend(tuple(np.rot90(a, k).ravel()) for k in range(4) for a in (g, g.T))
    return CompactPrior(
        tuple(map(float, c)), tuple(tuple(map(int, z)) for z in dict.fromkeys(pool))
    )


def _posterior(x, y, d, c):
    w = np.exp(-d / 2)

    def embed(rows):
        return rows / (0.2 + rows @ w)

    z = embed(x)
    mean = z.mean(0)
    z = z - mean
    residual = y - _geometry(x, d) @ c
    kernel = z @ z.T
    scale = kernel.trace() / len(x)
    kernel /= scale
    root = np.linalg.cholesky(kernel + 0.08 * np.eye(len(x)))
    white = np.linalg.solve(root, z / np.sqrt(scale))
    slope = white.T @ np.linalg.solve(root, residual - residual.mean())

    def score(rows):
        r = (embed(rows) - mean) / np.sqrt(scale)
        m = _geometry(rows, d) @ c + r @ slope
        t = r @ white.T
        return m, np.maximum(0, (r * r).sum(1) - (t * t).sum(1)), r, t

    return score, np.std(residual)


def _choices(x, y, d, c, late):
    best = x[y.argmax()]
    score, noise = _posterior(x, y, d, c)
    options = _neighbors(best, d)
    m, v, _, _ = score(options)
    paths = []
    for merit in (m, m + noise * np.sqrt(v)):
        edits = options[np.argsort(-merit)[:16]] ^ best
        for first in range(min(8, len(edits))):
            used = edits[first].copy()
            for row in edits:
                if not np.any(row & used):
                    used |= row
                    paths.append(best ^ used)
                    if used.sum() >= 6:
                        break
    options = np.unique(np.vstack([options, *paths]), axis=0)
    # Re-score follow-up moves conditional on a virtual improvement.
    for _ in range(2):
        m, var, _, _ = score(options)
        center = options[np.argmax(m + 0.35 * noise * np.sqrt(var))]
        options = np.unique(np.vstack([options, _neighbors(center, d)]), axis=0)
    m, var, r, t = score(options)
    seen = set(map(tuple, x))
    valid = np.array([tuple(row) not in seen for row in options])
    picks = []
    updates = []
    for k in range(min(4, int(valid.sum()))):
        bonus = (0.03 + 0.38 * k) * (0.35 if late else 1)
        merit = m + noise * bonus * np.sqrt(np.maximum(0, var))
        merit[~valid] = -np.inf
        i = merit.argmax()
        picks.append(options[i])
        valid[i] = False
        col = r @ r[i] - t @ t[i]
        for u in updates:
            col -= u * u[i]
        u = col / np.sqrt(0.035 + var[i])
        var -= u * u
        updates.append(u)
    return picks


def _pooled(data, buy, rounds):
    # Independent local search, sharing evidence about additions/removals.
    n = len(next(iter(data)))
    model = LocalRidge(np.array(list(data)), np.array(list(data.values())))
    visited = np.zeros(n, bool)
    a = np.full(2, 2.0)
    b = a.copy()
    eye = np.eye(n, dtype=int)
    carry = None
    for step in range(rounds):
        key = max(data, key=data.get)
        best = np.array(key)
        gain = model.theta * (1.0 - 2 * best)
        rate = a / (a + b)
        if abs(rate[0] - rate[1]) > np.sqrt(np.sum(rate * (1 - rate) / (a + b + 1))):
            gain += gain.std() * 6 * rate[best]
        if not step:
            carry = best.copy()
            carry[np.argsort(-gain)[:8]] ^= 1
        choices = [] if carry is None else [carry]
        choices.extend(best ^ eye[np.lexsort((-gain, visited))])
        selected = buy(choices)
        delta = selected - best
        diff = np.array([data[tuple(z)] - data[key] for z in selected])
        for row, gain in zip(delta, diff, strict=True):
            idx = np.flatnonzero(row)
            if len(idx) == 1:
                visited[idx[0]] = True
                counts = a if gain > 0 else b
                counts[best[idx[0]]] += 1
        model.update(delta, diff)
        effect = np.linalg.lstsq(delta, diff, rcond=None)[0]
        good = (1 - 2 * best) * effect > 1e-10
        carry = best ^ good if good.sum() > 1 else None


def optimize_compact_layout(
    objective, prior, *, seed=0, aligned=False, initial=24, rounds=10
):
    """Maximize a finite scalar objective using initial + 4*rounds paid calls.

    Use aligned=True only with confirmed common row-major coordinates.
    Otherwise the initial responses decide whether to trust this mapping.
    Only the measured incumbent is returned. Source costs are separate.
    """
    pool = np.asarray(prior.prototypes)
    c = np.asarray(prior.coefficients, dtype=float)
    if (
        pool.ndim != 2
        or not len(pool)
        or not np.isin(pool, [0, 1]).all()
        or c.shape != (61,)
        or not np.isfinite(c).all()
    ):
        raise ValueError("invalid compact prior")
    n = pool.shape[1]
    d = _grid(n)
    if (
        type(aligned) is not bool
        or type(initial) is not int
        or type(rounds) is not int
        or initial < 6
        or rounds < 1
        or initial + 4 * rounds > 2**n
    ):
        raise ValueError("invalid budget or alignment flag")
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    data = {}

    def buy(rows, size=4):
        pending = {}
        for row in rows:
            key = tuple(row)
            if key not in data:
                pending[key] = None
            if len(pending) == size:
                break
        while len(pending) < size:
            key = tuple(rng.integers(2, size=n))
            if key not in data:
                pending[key] = None
        for key in pending:
            value = float(objective(np.array(key)))
            if not np.isfinite(value):
                raise ValueError("nonfinite reward")
            data[key] = value
        return np.asarray(list(pending))

    x = buy([], initial)
    rho = _agreement(x, np.array(list(data.values())), _geometry(x, d) @ c)
    if aligned or rho >= 0.66:
        for j in range(rounds):
            if j < 2:
                buy(pool.astype(int))
            else:
                buy(
                    _choices(
                        np.array(list(data)),
                        np.array(list(data.values())),
                        d,
                        c,
                        j >= rounds - 2,
                    )
                )
    else:
        _pooled(data, buy, rounds)
    key = max(data, key=data.get)
    return {
        "best": list(map(int, key)),
        "value": data[key],
        "calls": len(data),
        "agreement": rho,
        "transfer": aligned or rho >= 0.66,
    }
