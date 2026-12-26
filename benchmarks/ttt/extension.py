"""Confirmation panel and higher-cost robust objective."""

import numpy as np

def robust(seed, n):
    d = np.random.default_rng(seed).uniform(45, 125, n)
    grid = np.linspace(450, 850, 81)

    def phases(stream, waves):
        errors = np.random.default_rng([seed, stream]).normal(0, 0.03, (n, 32))
        return 4j * np.pi * d[:, None, None] * (1 + errors[..., None]) / waves

    train = phases(123, grid)
    held_out = phases(456, (grid[1:] + grid[:-1]) / 2)

    def score(x, audit=False):
        indices = np.r_[1.0, np.where(x, 2.3, 1.45), 1.52]
        angles = held_out if audit else train
        r = 0.0
        for j in range(n, -1, -1):
            a, b = indices[j : j + 2]
            interface = (a - b) / (a + b)
            if j < n:
                r = r * np.exp(b * angles[j])
            r = (interface + r) / (1 + interface * r)
        return float(np.mean(np.abs(r) ** 2))

    return score
