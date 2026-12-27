"""Optimize a synthetic cyclic on/off schedule with a switching penalty."""

import numpy as np

from torchising.binary_periodic import optimize_periodic


def reward(x):
    demand = np.sin(np.arange(len(x)) * 0.8)
    return float(demand @ x - 0.3 * np.sum(x != np.roll(x, 1)))


if __name__ == "__main__":
    print(optimize_periodic(reward, 32, seed=7))
