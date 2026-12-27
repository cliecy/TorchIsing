"""Run after installation with python -I examples/binary_anchor.py."""

from torchising.binary_anchor import optimize_anchor


def reward(x):
    return float(x.sum() - 2 * (x[1:] @ x[:-1]))


if __name__ == "__main__":
    import numpy as np

    out = optimize_anchor(reward, 12, seed=4)
    assert out["calls"] == 64
    assert out["value"] == reward(np.array(out["best"]))
    print(out)
