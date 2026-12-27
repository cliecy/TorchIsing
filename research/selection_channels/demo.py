"""Small synthetic demonstration of a checked two-response replacement."""
from io import BytesIO
from itertools import product

import numpy as np
from research.selection_bound import moments
from . import verify_overlay


def demo():
    x = np.array([[0, 2], [1, 3], [4, 1], [3, 0], [0, 1], [4, 0]])
    labels = np.array([0, 0, 1, 1, 0, 1])
    raw = moments(x[:4], labels[:4], x[4:], labels[4:], 2)
    # Split feature 0. Both leaves have one free row. Original payload
    # has D,E,lambda and two entries each for y and v.
    old = np.array([.05, .01, .1, 0., 0., 0., 0.], "<f8")
    tree = b"B\x00" + 2*(b"L"+old.tobytes())
    alternative = np.array([[.06, .01, .2, .03, .02, .12, 0., 0., 0., 0.]])
    bound, nodes = verify_overlay(BytesIO(tree), raw, .125,
                                  lambda i: (2, alternative) if i == 0 else None)
    upper = np.nextafter(bound/2, np.inf)

    # Check all four subsets by an independent augmented least squares fit.
    a = np.column_stack([x/16., np.ones(len(x))])
    t = np.eye(2)[labels]
    scores = []
    for choices in product((0, 1), repeat=2):
        ids = np.flatnonzero(choices+(1,))
        design = np.vstack((a[:4, ids], np.sqrt(2)*np.eye(len(ids))))
        rhs = np.vstack((t[:4], np.zeros((len(ids), 2))))
        w = np.linalg.lstsq(design, rhs, rcond=None)[0]
        loss = np.square(a[4:, ids]@w-t[4:]).sum()+.125*sum(choices)
        scores.append(1-loss/2)
    if nodes != 3 or upper < max(scores):
        raise RuntimeError("bound or coverage mismatch")
    print(f"nodes={nodes} subsets={len(scores)} best={max(scores):.8f} upper={upper:.8f}")


if __name__ == "__main__":
    demo()
