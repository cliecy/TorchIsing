"""Generate a signed graph on CPU. Pass --cuda to run IslandCut."""

import argparse

import numpy as np

from torchising.cut_islands import IslandCut


def main(cuda):
    rng = np.random.default_rng(31)
    n = 4096
    i, j = rng.integers(n, size=(2, 6 * n))
    w = rng.integers(-3, 5, len(i))

    def score(x):
        assert x.shape == (n,) and np.isin(x, [0, 1]).all()
        return int(w[x[i] != x[j]].sum())

    print("Alternating baseline", score(np.arange(n) % 2))
    if not cuda:
        print("CPU graph check only. Use --cuda for IslandCut.")
        return
    job = IslandCut((i, j), w, n=n)
    previous = -np.inf
    for seed in range(3):
        result = job.step(seed)
        value = score(result.best_solution.numpy())
        assert value == result.best_energy.item() and value >= previous
        print("IslandCut", seed, value)
        previous = value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    main(parser.parse_args().cuda)
