"""Reusable training from independent callables. Charge every source evaluation."""

import numpy as np

from torchising.layout_search import optimize_layout, train_layout


if __name__ == "__main__":
    # Small self-contained example with independent synthetic demand fields.
    def field(seed):
        xy = np.indices((4, 4)).reshape(2, 16).T
        coverage = np.exp(-((xy[:, None] - xy) ** 2).sum(2) / 2)
        demand = np.random.default_rng(seed).uniform(0.5, 1.5, 16)

        def reward(mask):
            return (demand * (1 - np.exp(-mask @ coverage))).mean() - 0.5 * mask.mean()

        return reward

    prior, cost = train_layout([field(i) for i in range(3)], 4, random_masks=64)
    print("Source calls", cost)
    print(optimize_layout(field(42), prior, seed=7))
