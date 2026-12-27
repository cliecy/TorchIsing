import io
import itertools
import unittest

import numpy as np

from . import moments, score_upper


def partition(free, selected, width, depth, rng):
    if not free or not depth:
        # Independently made dual suggestions. There is no requirement
        # that the multipliers are optimal, or that the score is tight.
        a = rng.uniform(-.02, .02, (len(free), 3+2*width))
        a[:, 0] = .05
        a[:, 1] = .001
        a[:, 2] = .5
        return b'L' + a.astype('<f8').tobytes()
    j = free[-1]
    return (b'B' + bytes([j])
            + partition(free[:-1], selected+[j], width, depth-1, rng)
            + partition(free[:-1], selected, width, depth-1, rng))


class Tests(unittest.TestCase):
    def test_exhaustive(self):
        for seed in range(5):
            rng = np.random.default_rng(seed)
            x = rng.integers(0, 17, (48, 6))
            x[:, 0] = 0
            x[:, 2] = x[:, 3]
            y = rng.integers(0, 3, 48)
            args = x[:32], y[:32], x[32:], y[32:], 3
            raw = moments(*args)
            best = -np.inf
            for mask in itertools.product(range(2), repeat=6):
                s = np.flatnonzero(mask + (1,))
                a = np.column_stack((x / 16, np.ones(len(x))))[:, s]
                rhs = np.eye(3)[y]
                beta = np.linalg.lstsq(
                    np.vstack((a[:32], np.sqrt(2)*np.eye(len(s)))),
                    np.vstack((rhs[:32], np.zeros((len(s), 3)))), rcond=None)[0]
                loss = np.sum((a[32:] @ beta-rhs[32:])**2) + .125*sum(mask)
                best = max(best, 1-loss/16)
            for depth in (0, 2, 6):
                tree = partition(list(range(6)), [], 3, depth, rng)
                bound, nodes = score_upper(io.BytesIO(tree), *args, cost=.125)
                self.assertEqual(nodes, 2**(depth+1)-1)
                self.assertGreaterEqual(bound, best)
                if depth == 6:
                    self.assertLess(bound-best, 1e-7)
            with self.assertRaises(ValueError):
                moments(*args[:3], y[32:]+10, 3)

    def test_tampering(self):
        x = np.array([[2], [3]])
        y = np.array([0, 1])
        leaf = b'L' + np.array([.1,.01,1.,0.,0.,0.,0.], '<f8').tobytes()
        intact = b'B\x00LL'
        for tree in [leaf, intact]:
            score_upper(io.BytesIO(tree), x,y,x,y,2)
        for tree in [b'', intact[:-1], intact+b'L', b'B\x01LL',
                     b'B\x00B\x00LLL', leaf[:-2], b'L'+bytes(8)+leaf[9:],
                     b'L'+np.array([np.nan], '<f8').tobytes()+leaf[9:]]:
            with self.assertRaises(ValueError):
                score_upper(io.BytesIO(tree), x,y,x,y,2)
        with self.assertRaises(ValueError):
            score_upper(io.BytesIO(intact), x,y,x,y,2,limit=2)


if __name__ == '__main__':
    unittest.main()
