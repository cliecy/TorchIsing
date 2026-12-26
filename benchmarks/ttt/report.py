"""Support for self-contained regression tests."""


import collections


import math

import numpy as np


def interval(records):
    """Paired mean with a percentile bootstrap over independent instances."""
    if not records:
        return None
    groups = collections.defaultdict(list)
    for seed, delta in records:
        groups[seed].append(delta)
    means = np.array([np.mean(v) for v in groups.values()])
    draws = np.random.default_rng(94).choice(means, (4000, len(means))).mean(axis=1)
    return [float(means.mean()), *np.quantile(draws, [0.025, 0.975]).tolist()]


def quantile(values, p):
    # Unconditional event quantile. No interpolation over right censoring.
    if not values:
        return None
    x = sorted(v for v in values if v is not None)
    index = math.ceil(len(values) * p)
    return x[index - 1] if len(x) >= index else None
