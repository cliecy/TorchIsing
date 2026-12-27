"""Self-contained source training and target search on independent grids."""

import numpy as np

from torchising.layout_compact import (
    fit_compact_layout,
    optimize_compact_layout,
    source_designs,
)


def train(sources, side=8, count=1000):
    """Each source must accept one binary row and return a finite reward."""
    masks = source_designs(side, count)
    values = np.array([[f(row.copy()) for f in sources] for row in masks])
    return fit_compact_layout(masks, values), values.size


if __name__ == "__main__":
    pos = np.indices((6, 6)).reshape(2, -1).T
    w = np.exp(-((pos[:, None] - pos) ** 2).sum(2) / 2)

    def field(seed):
        weights = np.random.default_rng(seed).uniform(0.8, 1.2, 36)

        def score(mask):
            return weights @ (1 - np.exp(-mask @ w)) - 0.6 * mask.sum()

        return score

    prior, calls = train([field(i) for i in range(4)], side=6, count=200)
    print("Source calls", calls)
    print(optimize_compact_layout(field(54), prior, seed=2, aligned=True))
