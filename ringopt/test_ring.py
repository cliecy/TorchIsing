import unittest
from fractions import Fraction
import numpy as np
import ringopt


def original(q, x, h, offset):
    return sum(
        (
            Fraction(float(q[i, j])) * int(x[i]) * int(x[j])
            for i, j in np.ndindex(q.shape)
        ),
        Fraction(offset),
    ) + Fraction(h) * int(x.sum())


class TestRing(unittest.TestCase):
    def test_models(self):
        rng = np.random.default_rng(832900)
        for n in (1, 2, 3, 6, 13, 24):
            for dtype in (np.float32, np.float64):
                a = rng.normal(size=n).astype(dtype)
                a = a[np.minimum(np.arange(n), n - np.arange(n))]
                mat = np.stack([np.roll(a, i) for i in range(n)])
                for layout, q in (("upper", np.triu(mat)), ("full", mat)):
                    for model in ("ising", "qubo"):
                        for maximize in (True, False):
                            kw = dict(
                                model=model,
                                layout=layout,
                                field=-0.3,
                                offset=0.2,
                                maximize=maximize,
                            )
                            s = ringopt.PreparedRing.from_matrix(q, **kw)
                            t = ringopt.PreparedRing(a, **kw)
                            start = rng.choice(
                                [1, -1 if model == "ising" else 0], size=n
                            )
                            prev = original(q, start, -0.3, 0.2)
                            it = s.run(warm_start=start)
                            ref = list(t.run(warm_start=start))
                            for (x, v), (y, w) in zip(it, ref, strict=True):
                                self.assertEqual(w, v)
                                np.testing.assert_array_equal(x, y)
                                f = original(q, x, -0.3, 0.2)
                                self.assertEqual(float(f), v)
                                self.assertGreaterEqual(
                                    (f - prev) * (1 if maximize else -1), 0
                                )
                                prev = f
                                x.fill(7)
                            for x in (start, start[::-1], np.roll(start, 2)):
                                self.assertEqual(
                                    s._score(x), original(q, start, -0.3, 0.2)
                                )

    def test_reject(self):
        q = np.eye(6)
        s = ringopt.PreparedRing.from_matrix(q, model="ising")
        q[4, 5] = 1e-180
        for v in (q, q.T, np.array([[np.nan]]), np.ones((2, 3))):
            with self.assertRaises(ValueError):
                ringopt.PreparedRing.from_matrix(v, model="ising")
        with self.assertRaises(ValueError):
            next(s.run(warm_start=np.zeros(6)))
        self.assertEqual(next(s.run())[1], 6.0)

    def test_offset(self):
        s = ringopt.PreparedRing(np.array([0.0, 1.0]), model="ising", offset=2.0**80)
        x, v = next(s.run(warm_start=[1, 1]))
        self.assertEqual(x.prod(), -1)
        self.assertEqual(v, 2.0**80)

    def test_input_boundaries(self):
        for v in (2**53 + 1, -(2**53 + 1), 2**4096):
            with self.assertRaises(ValueError):
                ringopt.PreparedRing([0., v], model="qubo")
            with self.assertRaises(ValueError):
                ringopt.PreparedRing(np.ones(2), model="qubo", offset=v)
        with self.assertRaises(ValueError):
            ringopt.PreparedRing(np.ma.array([0., 1.], mask=[0, 1]), model="ising")
        s = ringopt.PreparedRing(np.array([0., 1.]), model="qubo", offset=2**53)
        with self.assertRaises(ValueError):
            next(s.run(warm_start=np.ma.array([1, 1], mask=[0, 1])))
        for kw in (dict(steps=2**32), dict(modes=0), dict(pairs=-1)):
            with self.assertRaises(ValueError):
                next(s.run(**kw))

    def test_cancellation(self):
        for sign in (-1, 1):
            row = np.array([sign * 2.**50, sign * 0.125])
            q = np.triu(np.stack([row, row[::-1]]))
            offset = -sign * 2.**51
            s = ringopt.PreparedRing(row, model="ising", maximize=sign > 0,
                                     offset=offset)
            for x, score in s.run(warm_start=[1, 1]):
                self.assertEqual(score, float(original(q, x, 0., offset)))
                self.assertEqual(score, sign * 0.125)
