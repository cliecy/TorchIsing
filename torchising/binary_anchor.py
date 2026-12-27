"""Local binary search with paid joint proposals and direction-specific credit."""

import numpy as np

from .fmqa_ridge import LocalRidge


def optimize_anchor(objective, n, *, seed=0, initial=24, rounds=10):
    """Maximize a finite deterministic scalar reward over n binary decisions.

    Example
    -------
    >>> result = optimize_anchor(lambda x: float(x.sum()), 12, seed=4)
    >>> result["calls"]
    64

    A callback receives a fresh one-dimensional integer array. Pay for
    initial distinct random points then rounds batches of four unseen masks.
    All four are chosen before scoring. Return the first measured maximum.
    The local ridge requires quadratic storage. The merge threshold has a
    1e-10 absolute floor. Index order breaks ties. No optimality guarantee.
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
                raise ValueError("nonfinite reward")
            data[key] = value
        return np.asarray(list(batch))

    starts = buy((), initial)
    model = LocalRidge(starts, np.array(list(data.values())))
    eye = np.eye(n, dtype=int)
    visits = np.zeros(n)
    credit = np.zeros(2)
    attempts = np.zeros(2)
    pending = None
    for _ in range(rounds):
        incumbent = np.array(max(data, key=data.get))
        base = incumbent if pending is None else pending
        gain = model.theta * (1 - 2 * base)
        # Zero selects additions, one selects removals.
        rate = (credit + 0.1 * sum(credit)) / (attempts + 2)
        gain += 4 * gain.std() * rate[base] / (sum(rate) + 1e-15)
        order = np.lexsort((-gain, visits))
        batch = buy([base, *(base ^ eye[order])])
        value = data[tuple(base)]
        dy = np.array([data[tuple(row)] - value for row in batch])
        dx = batch - base
        if (incumbent != base).any():
            model.update([base - incumbent], [value - data[tuple(incumbent)]])
        model.update(dx, dy)
        np.add.at(credit, base, abs(dx).T @ np.maximum(0, dy))
        np.add.at(attempts, base, abs(dx).sum(0))
        visits += abs(dx).sum(0)
        # A predicted improvement reserves a slot, never an unmeasured win.
        edits = dy > max(dy.max() * 0.25, 1e-10)
        pending = None
        if edits.sum() > 1 and value + dy[edits].sum() > max(data.values()):
            pending = base ^ np.any(dx[edits], axis=0)
    best = max(data, key=data.get)
    return dict(best=list(map(int, best)), value=data[best], calls=len(data))
