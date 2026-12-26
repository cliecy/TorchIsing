import importlib.util
import unittest

import numpy as np
import torch

from torchising.cut_islands import IslandCut


class TestIslands(unittest.TestCase):
    def test_invalid(self):
        for weight in (0.5, 2**51, np.nan):
            with self.assertRaises(ValueError):
                IslandCut(([1], [0]), [weight], n=2)
        with self.assertRaises(ValueError):
            IslandCut(([1], [0]), [1], n=2, mode="unknown")
        with self.assertRaises(ValueError):
            IslandCut(([1], [-1]), [1], n=2)

    def test_alignment(self):
        obj = IslandCut.__new__(IslandCut)
        obj._strength = np.array([10.0, 1.0, 1.0, 1.0])
        obj._pool = [
            (4, np.array([0, 0, 0, 0], dtype=np.uint8)),
            (3, np.array([1, 0, 0, 0], dtype=np.uint8)),
        ]
        aligned = obj._parents(np.random.default_rng(7))
        self.assertEqual(aligned[0, 0], aligned[1, 0])
        self.assertEqual(obj._pool[1][1][0], 1)

    @unittest.skipUnless(
        torch.cuda.is_available() and importlib.util.find_spec("cupy"), "CUDA needed"
    )
    def test_search(self):
        for n in (1, 3):
            s = IslandCut(([0], [0]), [7], n=n)
            self.assertEqual(s.step(1).best_energy.item(), 0)
        s = IslandCut(([0, 1, 0, 1], [1, 0, 1, 1]), [5, -2, 1, 9], n=2)
        self.assertEqual(s.step(2).best_energy.item(), 4)
        rng = np.random.default_rng(943)
        i, j = rng.integers(420, size=(2, 2300))
        w = rng.integers(-2, 4, len(i))
        for mode in ("deep", "drift", "swell", "wide"):
            values = w.copy()
            s = IslandCut((i, j), values, n=420, mode=mode)
            values[:] = 0
            best = -np.inf
            for k in range(8):
                r = s.step(k)
                b = r.best_solution.numpy()
                self.assertTrue(np.isin(b, [0, 1]).all())
                q = w[b[i] != b[j]].sum()
                self.assertEqual(q, r.best_energy.item())
                self.assertGreaterEqual(q, best)
                best = q
                r.best_solution.zero_()


if __name__ == "__main__":
    unittest.main()
