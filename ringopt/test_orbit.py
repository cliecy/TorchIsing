import unittest, itertools
from unittest.mock import patch
import numpy as np
from .orbit import Orbit, correlation
from fractions import Fraction


class Tests(unittest.TestCase):
    def test_counts(self):
        rng = np.random.default_rng(93208)
        for n in (1, 2, 3, 31, 63, 64, 65, 127, 128, 257, 1023, 4095, 4096, 4097):
            x = rng.choice([-1, 1], size=n)
            c = correlation(x)
            with patch("ringopt.orbit._native", None):
                np.testing.assert_array_equal(c, correlation(x))
            for d in (0, 1, n // 2, n - 1):
                self.assertEqual(c[d % n], x @ np.roll(x, d))

    def test_original(self):
        r = np.random.default_rng(942053)
        for n in (1, 2, 5, 8, 9):
            i = np.arange(n)
            a = r.normal(size=n)[np.minimum(i, n - i)]
            full = np.stack([np.roll(a, j) for j in i])
            for layout, q in [("upper", np.triu(full)), ("full", full)]:
                h = r.normal(size=n) * 1e-8

                def energy(x):
                    return sum(
                        (
                            Fraction(float(q[j, k])) * int(x[j] * x[k])
                            for j, k in np.ndindex(q.shape)
                        ),
                        Fraction(0.75),
                    ) + sum(Fraction(float(v)) * int(s) for v, s in zip(h, x))

                for sign in (1, -1):
                    m = Orbit.from_matrix(
                        q.copy(),
                        model="ising",
                        field=h.copy(),
                        offset=0.75,
                        layout=layout,
                        maximize=sign < 0,
                    )
                    opt = min(
                        itertools.product((-1, 1), repeat=n),
                        key=lambda x: sign * energy(x),
                    )
                    for warm in (opt, tuple(r.choice([-1, 1], n))):
                        prev = energy(warm)
                        for x, y in m.run(warm_start=warm):
                            self.assertAlmostEqual(float(energy(x)), y, delta=0)
                            self.assertLessEqual(sign * energy(x), sign * prev)
                            prev = energy(x)
                            x.fill(3)

    def test_phase(self):
        rng = np.random.default_rng(9123)
        for n in (31, 32, 97):
            h = rng.integers(-100, 101, n).astype(float) * 2**-32
            x = rng.choice([-1.0, 1.0], n)
            m = Orbit(np.zeros(n), model="ising", field=h)
            y, e = m._orient(x)
            self.assertEqual(float(e), h @ y)
            self.assertEqual(
                float(e),
                -max(abs(h @ np.roll(z, i)) for z in (x, x[::-1]) for i in range(n)),
            )

    def test_rejection(self):
        q = np.eye(9)
        h = np.arange(9, dtype=float)
        m = Orbit.from_matrix(q, model="ising", field=h)
        q[2, 3] = 1e-20
        h.fill(0)
        self.assertEqual(list(m.run())[-1][1], 9 - 36)
        with self.assertRaises(ValueError):
            Orbit.from_matrix(q, model="ising")
        with self.assertRaises(ValueError):
            Orbit(np.zeros(9), model="ising", field=np.ones(8))
        with self.assertRaises(ValueError):
            Orbit(np.zeros(9), model="ising", field=np.full(9, np.nan))

    def test_field_conversion_and_limits(self):
        for h in ([2**53 + 1, 0.], [np.array(-2**53 - 1), 0.],
                  np.ma.array([1., 0.], mask=[False, True])):
            with self.assertRaises(ValueError):
                Orbit(np.zeros(2), model="ising", field=h)
        with self.assertRaises(ValueError):
            correlation(np.ma.array([1., -1.], mask=True))
        with self.assertRaises(ValueError):
            Orbit(np.zeros(65537), model="ising")
        with self.assertRaises(ValueError):
            Orbit(np.zeros(2), model="qubo")
        s = Orbit(np.zeros(2), model="ising", field=np.array([2.**50, 0.25]),
                  offset=2.**50)
        for x, value in s.run(warm_start=[-1, -1]):
            self.assertEqual(value, -0.25)
