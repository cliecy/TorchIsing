"""Run from the source root as python -m gpq.test_suggest."""

from itertools import product
import numpy as np


def main():
    from .suggest import coefficients, fit, kernel, propose, qubo, pair_gain

    rng = np.random.default_rng(10202)
    for n in (3, 5, 9):
        all_x = np.array(list(product([0, 1], repeat=n)))
        x = all_x[rng.choice(len(all_x), min(24, len(all_x) - 4), replace=False)]
        spin = 2.0 * x - 1
        y = rng.normal(size=len(x))
        z = 2.0 * all_x - 1
        rho, _, _, bias, alpha, _ = fit(spin, y)
        for r in (0.0, 0.3, 1.0, rho):
            h, j = coefficients(spin, alpha, r)
            q, b = qubo(h, j, bias)
            i, k = np.triu_indices(n, 1)
            anchor = x[0]
            flipped = np.tile(anchor, (len(i), 1))
            flipped[np.arange(len(i)), i] ^= 1
            flipped[np.arange(len(i)), k] ^= 1
            np.testing.assert_allclose(
                pair_gain(h, j, spin[0], i, k),
                (flipped @ q * flipped).sum(1) - anchor @ q @ anchor,
                atol=1e-9,
            )
            expected = bias + kernel(z @ spin.T, n, r) @ alpha
            np.testing.assert_allclose(
                expected, (all_x @ q * all_x).sum(1) + b, rtol=1.0e-9, atol=1.0e-9
            )
        for v in (y, y * 0):
            a = propose(x, v, rng=np.random.default_rng(90))
            assert a.shape == (4, n) and np.isin(a, [0, 1]).all()
            assert len(set(map(tuple, np.vstack([x, a])))) == len(x) + 4
            assert np.array_equal(a, propose(x, v, rng=np.random.default_rng(90)))
    for t, u in ((x * 2, y), (x, y * np.nan)):
        try:
            propose(t, u, rng=rng)
        except ValueError:
            pass
        else:
            raise AssertionError("bad history accepted")
    print("passed exhaustive posterior checks and proposal controls")


if __name__ == "__main__":
    main()
