"""Experimental CPU binary maximization proposals. Only input is paid history."""

from time import perf_counter
import numpy as np
import torch
import torchising


def kernel(dot, n, rho):
    return (1 - rho) * dot / n + rho * (dot**2 - n) / (n * (n - 1))


def fit(spin, y):
    # REML comparison with a free constant and unknown signal scale.
    n = spin.shape[1]
    dot = spin @ spin.T
    best = np.inf
    for rho in (0.0, 0.08, 0.3, 0.7, 1.0):
        for noise in (1.0e-6, 0.04):
            k = kernel(dot, n, rho) + noise * np.eye(len(y))
            inv = np.linalg.inv(k)
            u = inv.sum(0)
            bias = u @ y / u.sum()
            alpha = inv @ (y - bias)
            scale = max((y - bias) @ alpha / (len(y) - 1), 1.0e-14)
            loss = (
                np.linalg.slogdet(k)[1] + np.log(u.sum()) + (len(y) - 1) * np.log(scale)
            )
            if loss < best:
                best = loss
                model = (rho, noise, inv, bias, alpha, scale)
    return model


def coefficients(spin, alpha, rho):
    n = spin.shape[1]
    h = (1 - rho) / n * (alpha @ spin)
    j = (spin.T * alpha) @ spin * (rho / (n * (n - 1)))
    np.fill_diagonal(j, 0.0)
    return h, j


def qubo(h, j, bias):
    # s=2x-1. j is symmetric with zero diagonal.
    return 4 * j + np.diag(2 * h - 4 * j.sum(1)), bias - h.sum() + j.sum()


def directions(s, y, model, rng):
    n = s.shape[1]
    rho, noise, inv, bias, alpha, scale = model
    h, j = coefficients(s, alpha, rho)
    field = h + 2 * j @ s[y.argmax()]
    penalty = np.median(abs(field))
    pools = [qubo(h, j, bias), qubo(h + penalty * s[y.argmax()], j, bias - penalty * n)]
    # Conditional Gaussian coefficient draws via prior simulation and
    # a correction in observation space, intercept projected out.
    for _ in range(3):
        a = rng.normal(size=n) * np.sqrt(scale * (1 - rho) / n)
        tri = np.triu(rng.normal(size=(n, n)), 1) * np.sqrt(
            scale * rho / (2 * n * (n - 1))
        )
        b = tri + tri.T
        sim = (
            s @ a
            + (s @ b * s).sum(1)
            + rng.normal(size=len(s)) * np.sqrt(scale * noise)
        )
        intercept = inv.sum(0) @ sim / inv.sum()
        dh, dj = coefficients(s, inv @ (sim - intercept), rho)
        pools.append(qubo(h + a - dh, j + b - dj, bias - intercept))
    return np.stack([q for q, _ in pools]), np.array([b for _, b in pools])


def solve_pool(q, offset, rng):
    out = torchising.solve(
        q,
        offset=offset,
        device="cpu",
        dtype=torch.float64,
        maximize=True,
        num_replicas=6,
        steps=q.shape[-1] * 8,
        polish=4,
        seed=int(rng.integers(2**31)),
    )
    raw = out.solutions.numpy()
    if raw.shape != (len(q), 6, q.shape[-1]) or not np.isin(raw, [0, 1]).all():
        raise ValueError("invalid solver output")
    return raw.astype(np.int8)


def unique(pool, seen):
    def code(z):
        return np.packbits(z, axis=1).view("V" + str((z.shape[1] + 7) // 8)).ravel()

    keys, idx = np.unique(code(pool), return_index=True)
    return pool[idx[~np.isin(keys, code(seen))]]


def select(z, k, g, inv, var, cross, *, fantasy=False):
    from scipy.special import ndtr

    u = inv.sum(0)
    a = (1 - k @ u) / np.sqrt(u.sum())
    ki = k @ inv
    s2 = 1 - np.einsum("ij,ij->i", ki, k) + a * a
    selected = []
    cols = []
    for _ in range(4):
        sd = np.sqrt(var * np.maximum(s2, 1.0e-14))
        t = g / sd
        ei = g * ndtr(t) + sd * np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi)
        ei[selected] = -np.inf
        i = ei.argmax()
        cov = cross(z @ z[i]) - ki @ k[i] + a * a[i]
        for c in cols:
            cov -= c * c[i]
        c = cov / np.sqrt(max(s2[i], 0) + 1.0e-9)
        s2 -= c * c
        selected.append(i)
        cols.append(c)
        if fantasy:
            g = g - max(g[i], 0)
    return selected


def pair_gain(h, j, s, i, k):
    gain = -2 * s * (h + 2 * j @ s)
    return gain[i] + gain[k] + 8 * j[i, k] * s[i] * s[k]


def propose(
    x, y, *, rng, include_solver=True, fantasy=False, shortlist=False, profile=None
):
    """Select four distinct unpaid binary masks. Maximize the scalar reward."""
    x = np.asarray(x)
    y = np.asarray(y, dtype=float)
    if (
        x.ndim != 2
        or len(x) < 2
        or y.shape != (len(x),)
        or not np.isfinite(y).all()
        or not np.isin(x, [0, 1]).all()
        or x.shape[1] < 3
        or x.shape[1] > 256
    ):
        raise ValueError("expected binary history of width 3..256 and finite rewards")
    x = x.astype(np.int8)
    y = y / max(1.0, abs(y).max())
    y = (y - y.mean()) / max(y.std(), 1.0e-15)
    t0 = perf_counter()
    s = 2.0 * x - 1
    model = fit(s, y)
    tfit = perf_counter()
    rho, noise, inv, bias, alpha, scale = model
    n = x.shape[1]
    p = x[y.argmax()]
    eye = np.eye(n, dtype=np.int8)
    i, j = np.triu_indices(n, 1)
    if shortlist and len(i) > 4 * n:
        h, matrix = coefficients(s, alpha, rho)
        gain = pair_gain(h, matrix, s[y.argmax()], i, j)
        keep = np.argpartition(-gain, 4 * n - 1)[: 4 * n]
        i, j = i[keep], j[keep]
    pairs = np.tile(p, (len(i), 1))
    pairs[np.arange(len(i)), i] ^= 1
    pairs[np.arange(len(i)), j] ^= 1
    linear = (alpha @ s > 0).astype(np.int8)
    base = np.vstack([p ^ eye, pairs, linear, linear ^ eye])
    t1 = perf_counter()
    if include_solver:
        extra = solve_pool(*directions(s, y, model, rng), rng)
        pool = np.vstack(
            [base, extra.reshape(-1, n), (extra[:2, 0, None, :] ^ eye).reshape(-1, n)]
        )
    else:
        pool = base
    t2 = perf_counter()
    pool = unique(pool, x)
    if len(pool) < 4:
        raise ValueError("fewer than four unobserved local candidates")
    z = 2.0 * pool - 1

    def cross(dot):
        return kernel(dot, n, rho)

    k = cross(z @ s.T)
    g = k @ alpha + bias - y.max()
    chosen = select(z, k, g, inv, scale, cross, fantasy=fantasy)
    out = pool[chosen]
    if profile is not None:
        profile.append(
            [tfit - t0, t2 - t1, perf_counter() - t2 + (t1 - tfit), rho, len(pool)]
        )
        profile[-1].append(int(sum(not any((row == base).all(1)) for row in out)))
    return out.astype(int)
