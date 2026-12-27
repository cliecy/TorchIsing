"""Training and use of a layout prior with observed agreement checking."""

import numpy as np

from torchising.layout_guard import optimize_guarded_layout, train_guarded_layout


if __name__ == "__main__":
    coords = np.indices((4, 4)).reshape(2, -1).T
    w = np.exp(-((coords[:, None] - coords) ** 2).sum(2) / 2)

    def field(seed):
        demand = np.random.default_rng(seed).uniform(0.85, 1.15, 16)

        def score(mask):
            return (demand * (1 - np.exp(-mask @ w))).mean() - 0.55 * mask.mean()

        return score

    prior, calls = train_guarded_layout(
        [field(i) for i in range(3)], 4, random_masks=128
    )
    print("Independent source calls", calls)
    print(optimize_guarded_layout(field(999), prior, seed=2))
