import importlib.util
import unittest

import numpy as np
import torch

from torchising.cut_mosaic import MosaicCut


class TestMosaic(unittest.TestCase):
    def test_archive_across_restart_cpu(self):
        # Stub only graph upload and population generation. Keep the real
        # IslandCut archive, original-edge verifier and MosaicCut policy.
        from unittest.mock import patch

        def population(job, rng, seed, parents):
            x = np.array([0, int(job._mode == "swell")], dtype=np.uint8)
            return [x], [3 * int(x[1])]

        with patch("torchising.cut_islands.QuickCut") as upload, patch(
            "torchising.cut_islands.IslandCut._population", population
        ):
            upload.return_value._device = "cpu"
            p = MosaicCut(([0, 1, 1], [1, 0, 1]), [4, -1, 7], n=2)
            for i in range(9):
                ans = p.step(i)
                self.assertEqual(ans.best_energy.item(), 3)
                self.assertNotEqual(*ans.best_solution.tolist())
                ans.best_solution.zero_()
            self.assertEqual(p.last_move, "wide")
            self.assertEqual(p._live._pool[0][0], 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            MosaicCut(([0], [1]), [0.25], n=2)

    @unittest.skipUnless(
        torch.cuda.is_available() and importlib.util.find_spec("cupy"), "CUDA needed"
    )
    def test_restart(self):
        p = MosaicCut(([0, 1, 1, 1], [1, 0, 0, 1]), [4, -3, 2, 7], n=2)
        for k in range(10):
            ans = p.step(k)
            self.assertEqual(ans.best_energy.item(), 3)
            self.assertNotEqual(*ans.best_solution.tolist())
            ans.best_solution.zero_()
        self.assertEqual(p.last_move, "wide")

    @unittest.skipUnless(
        torch.cuda.is_available() and importlib.util.find_spec("cupy"), "CUDA needed"
    )
    def test_monotone(self):
        rng = np.random.default_rng(502)
        i, j = rng.integers(900, size=(2, 5100))
        w = rng.integers(-4, 5, size=len(i))
        p = MosaicCut((i, j), w, n=900)
        best = -np.inf
        for k in range(14):
            ans = p.step(k)
            b = ans.best_solution.numpy()
            q = w[b[i] != b[j]].sum()
            self.assertEqual(q, ans.best_energy.item())
            self.assertGreaterEqual(q, best)
            best = q
            b[:] = 0


if __name__ == "__main__":
    unittest.main()
