"""Digit witness diagnostic. This module never runs in online trials."""


import numpy as np
from sklearn.datasets import load_digits


def independent(seed):
    data, labels = load_digits(return_X_y=True)
    perm = np.random.default_rng(seed).permutation(len(labels))

    def check(bits, audit=False):
        # Select the exact pixel coordinates first. Include and penalize the bias.
        use = np.flatnonzero(bits)
        a = np.column_stack((data[perm][:, use] / 16, np.ones(len(labels))))
        onehot = (labels[perm, None] == np.arange(10)).astype(float)
        m = len(use) + 1
        train = np.vstack([a[:900], np.eye(m) * np.sqrt(2)])
        target = np.vstack([onehot[:900], np.zeros((m, 10))])
        weights = np.linalg.lstsq(train, target, rcond=None)[0]
        test = slice(1350, None) if audit else slice(900, 1350)
        return (
            1
            - np.linalg.norm(a[test] @ weights - onehot[test]) ** 2 / len(a[test])
            - 0.24 * len(use) / 64
        )

    return check
