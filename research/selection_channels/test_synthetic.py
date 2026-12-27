import io
import itertools
import unittest

import numpy as np

from research.selection_bound import moments
from . import verify_overlay


class TestGrouped(unittest.TestCase):
    def test_complete_and_partial(self):
        for seed in range(5):
            rng = np.random.default_rng(seed)
            pixels = rng.integers(17, size=(60, 6))
            pixels[:, 1] = pixels[:, 3]
            pixels[:, 4] = 0
            labels = rng.integers(4, size=60)
            raw = moments(pixels[:40], labels[:40], pixels[40:], labels[40:], 4)
            x = np.column_stack([pixels/16, np.ones(60)])
            t = np.eye(4)[labels]
            exact = []
            for support in itertools.product((1, 0), repeat=6):
                ids = np.flatnonzero(support + (1,))
                a = np.vstack([x[:40, ids], np.sqrt(2)*np.eye(len(ids))])
                rhs = np.vstack([t[:40], np.zeros((len(ids), 4))])
                w = np.linalg.lstsq(a, rhs, rcond=None)[0]
                exact.append(20 - np.square(x[40:, ids]@w-t[40:]).sum() - .125*sum(support))

            for depth in (0, 2, 6):
                def tree(j):
                    if j == depth:
                        row = np.zeros((6-j, 11))
                        row[:, :3] = [.02, .001, .2]
                        return b"L"+row.astype("<f8").tobytes()
                    return b"B"+bytes([j])+2*tree(j+1)

                def replace(i):
                    if i%3 == 2:
                        return None
                    g = 2 if i%3 == 0 else 4
                    cert = rng.uniform(-.1, .1, (6-depth, 3*g+8))
                    cert[:, :3*g] = np.tile([.02, .001, .2], g)
                    cert[:, :3*g] *= rng.uniform(.99, 1.01, (6-depth, 3*g))
                    if depth == 6:
                        return g, cert
                    # A Householder reflection of the four responses.
                    return g, cert, (4*np.eye(4)-2).astype(np.int8)

                bound, count = verify_overlay(io.BytesIO(tree(0)), raw, .125, replace)
                self.assertEqual(count, 2**(depth+1)-1)
                self.assertGreaterEqual(bound, max(exact))
                if depth == 6:
                    self.assertLess(bound-max(exact), 1e-7)

    def test_reject(self):
        x = np.array([[0, 1], [1, 2]])
        y = np.array([0, 1])
        raw = moments(x, y, x, y, 2)
        leaf = b"L"+bytes(2*7*8)
        good = np.tile([.1, .01, 1., .1, .01, 1., 0., 0., 0., 0.], (2, 1))

        def check(data, g, cert):
            return verify_overlay(io.BytesIO(data), raw, 1., lambda i: (g, cert))

        check(leaf, 2, good)
        for basis in (np.eye(2,dtype=np.int8), np.zeros((2,2)), np.zeros((3,3),np.int8)):
            with self.assertRaises(ValueError):
                verify_overlay(io.BytesIO(leaf), raw, 1., lambda _: (2, good, basis))
        for data in (b"", leaf[:-1], leaf+b"L", b"B", b"B\x02LL", b"B\x01B\x01LLL"):
            with self.assertRaises(ValueError):
                check(data, 2, good)
        for j, value in [(0, 0.), (4, -1.), (5, np.nan), (9, np.inf)]:
            bad = good.copy()
            bad[0, j] = value
            with self.assertRaises(ValueError):
                check(leaf, 2, bad)
        for g, cert in [(3, good), (2, good[:, :-1]), (2, good.astype("f4"))]:
            with self.assertRaises(ValueError):
                check(leaf, g, cert)
