"""Opt-in search on ordered binary vectors with a short-period prior."""

import numpy as np


def _predict(x, y, candidates):
    """Combine two overlap kernels by leave-one-out residual error."""
    z = 2.0 * x - 1.0
    q = 2.0 * candidates - 1.0
    u = z @ z.T / x.shape[1]
    v = q @ z.T / x.shape[1]
    weights, scores = [], []
    for gram, cross in (
        (0.5 * u + 0.5 * u * u, 0.5 * v + 0.5 * v * v),
        (u * u, v * v),
    ):
        inv = np.linalg.inv(gram + 1 + np.eye(len(x)) * 0.035)
        coef = inv @ (y - y.mean())
        residual = coef / inv.diagonal()
        weights.append(1 / (0.03 * y.var() + np.mean(residual**2) + 1e-18) ** 2)
        scores.append((cross + 1) @ coef)
    return np.average(scores, axis=0, weights=weights)


def _neighbors(x, y, initial):
    # Merge disjoint improving edits from the last completed batch.
    parent = x[:-4][y[:-4].argmax()]
    edits = x[-4:] ^ parent
    gains = y[-4:] - y[:-4].max()
    union = np.zeros(x.shape[1], int)
    for i in np.argsort(-gains):
        if gains[i] > 0 and not (edits[i] & union).any():
            union |= edits[i]
    merged = parent ^ union
    pending = union.any() and not np.any(np.all(x == merged, axis=1))
    root = merged if pending else x[y.argmax()]
    candidates = root ^ np.eye(x.shape[1], dtype=int)
    scores = _predict(x, y, candidates)
    touched = np.zeros(x.shape[1], bool)
    for k in range(initial, len(x), 4):
        delta = x[k : k + 4] ^ x[:k][y[:k].argmax()]
        touched |= delta[delta.sum(1) <= 2].any(0)
    rank = np.lexsort((-scores, touched))
    if pending:
        yield merged
    yield from candidates[rank]


def optimize_periodic(objective, n, *, seed=0, initial=24, rounds=10):
    """Maximize finite scalar rewards when nearby bits have a meaningful order.

    Queries are distinct one-dimensional integer arrays. The first three
    four-query rounds try alternating runs of lengths one to six in both
    orientations. Later rounds use measured improvements and kernel-ranked
    one-bit neighbors. Only observed scores can win, with earliest ties.

    The cost is initial + 4*rounds calls. Each batch is fixed before scoring.
    Short budgets can spend all rounds on periodic masks. Unordered problems
    can lose substantially. Intended for modest dimensions and budgets due
    to quadratic storage and a dense inverse over the observation history.
    """
    if any(type(k) is not int or k < 1 for k in (n, initial, rounds)):
        raise ValueError("positive integer dimensions and budgets required")
    if initial + 4 * rounds > 2**n:
        raise ValueError("budget exceeds binary domain")
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    data = {}

    def buy(rows, count=4):
        batch = {}
        for row in rows:
            key = tuple(row)
            if key not in data:
                batch[key] = None
            if len(batch) == count:
                break
        while len(batch) < count:
            key = tuple(rng.integers(2, size=n))
            if key not in data:
                batch[key] = None
        for key in batch:
            value = float(objective(np.array(key)))
            if not np.isfinite(value):
                raise ValueError("nonfinite objective")
            data[key] = value

    buy((), initial)
    motifs = [((np.arange(n) + d) // k) % 2 for k in range(1, 7) for d in (0, k)]
    for step in range(rounds):
        if step < 3:
            buy(motifs)
        else:
            buy(
                _neighbors(np.array(list(data)), np.array(list(data.values())), initial)
            )
    best = max(data, key=data.get)
    return dict(best=list(map(int, best)), value=data[best], calls=len(data))
