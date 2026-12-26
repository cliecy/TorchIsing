"""Experimental, objective-blind recursive ridge acquisition."""

import numpy as np

from .fmqa import _select


class LocalRidge:
    """Bayesian linear increments around visited parents, unit length rows.

    Conditional uncertainty uses the inverse precision diagonal for an
    individual bit. This is an acquisition heuristic, not calibrated variance.
    """

    def __init__(self, x, y):
        n = x.shape[1]
        self.inverse = np.eye(n) * 4.0
        self.theta = np.zeros(n)
        self.noise = 0.0
        self.count = 0
        self.update(x - x.mean(0), y - y.mean())

    def update(self, deltas, differences):
        for row, response in zip(deltas, differences):
            length = max(1.0, np.linalg.norm(row))
            d = row / length
            r = response / length
            v = self.inverse @ d
            leverage = 1 + d @ v
            residual = r - d @ self.theta
            self.theta += v * (residual / leverage)
            self.inverse -= np.outer(v, v) / leverage
            self.noise += residual**2 / leverage
            self.count += 1

    def order(self, x, exploration):
        gain = self.theta * (1 - 2 * x)
        sd = np.sqrt(self.inverse.diagonal().clip(min=0) * self.noise / self.count)
        return np.argsort(-(gain + exploration * sd))


def optimize_ridge(
    objective, n, *, seed=0, initial=24, rounds=10, queries=4, exploration=5.0, width=8
):
    """Maximize a finite binary black-box score with recursive linear regression.

    The callback receives one 1-D binary NumPy array at a time. The return
    dictionary contains best (a list of bits), value and calls. All designs
    within a batch are chosen before querying that batch. Set exploration
    to zero for mean-only ranking and width to one to skip the group probe.
    This optional alternative to FMQA uses O(n**2) memory for covariance
    and O(n) storage per observation. Use for modest binary dimensions.
    """
    if any(type(k) is not int or k < 1 for k in (n, initial, rounds, queries, width)):
        raise ValueError("positive integer dimensions and budgets required")
    if (
        initial + rounds * queries > 2**n
        or exploration < 0
        or not np.isfinite(exploration)
    ):
        raise ValueError("budget exceeds domain or invalid exploration")

    def score(x):
        value = float(objective(x))
        if not np.isfinite(value):
            raise ValueError("nonfinite objective")
        return value

    init, rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    data = {}
    for key in _select(init, np.empty((0, n)), data, initial, False)[0]:
        data[key] = score(np.asarray(key))
    model = LocalRidge(np.array(list(data)), np.array(list(data.values())))
    combo = None
    for _ in range(rounds):
        best = max(data, key=data.get)
        parent = np.array(best)
        keys = []

        def offer(trial, keys=keys):
            key = tuple(trial.tolist())
            if key not in data and key not in keys:
                keys.append(key)

        if combo is not None:
            offer(combo)
        indices = model.order(parent, exploration)
        available = []
        for i in indices:
            trial = parent.copy()
            trial[i] ^= 1
            if tuple(trial) not in data:
                available.append(i)
                if len(available) >= max(width, queries + 1):
                    break
        if width > 1 and len(available) > 1:
            trial = parent.copy()
            trial[available[:width]] ^= 1
            offer(trial)
        for i in available:
            trial = parent.copy()
            trial[i] ^= 1
            offer(trial)
        pool = np.asarray(keys).reshape(-1, n)
        batch, _ = _select(rng, pool, data, queries, False)
        for key in batch:
            data[key] = score(np.asarray(key))
        deltas = np.asarray(batch) - parent
        gains = np.array([data[key] - data[best] for key in batch])
        model.update(deltas, gains)
        improved = (gains > 0) & (np.count_nonzero(deltas, axis=1) == 1)
        combo = (
            parent ^ np.any(deltas[improved], axis=0) if improved.sum() > 1 else None
        )
    best = max(data, key=data.get)
    return {"best": list(best), "value": data[best], "calls": len(data)}
