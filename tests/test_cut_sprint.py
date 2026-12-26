import importlib.util
import unittest

import numpy as np
import torch

from torchising.cut_sprint import SprintCut


def brute(n, i, j, w):
    b = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    return ((b[:, i] ^ b[:, j]) @ w).max()


@unittest.skipUnless(
    importlib.util.find_spec("torchising._sprint"), "build native extension"
)
class TestPaths(unittest.TestCase):
    def test_general_cpu_opening(self):
        # A fractional graph forces the general route without requiring CUDA.
        p = SprintCut(([1, 0, 1, 2], [0, 1, 2, 2]), [1.5, -1, -1, 7], n=3)
        r = p.step(3)
        a, b, c = r.best_solution.tolist()
        self.assertEqual(r.best_energy.item(), 0.5 * (a != b) - (b != c))
        self.assertFalse(p.complete)

    def test_oracle(self):
        rng = np.random.default_rng(81)
        for n in range(1, 11):
            for _ in range(30):
                a = np.arange(n)
                i = np.r_[a, a]
                j = np.r_[np.roll(a, 1), rng.integers(n, size=n)]
                w = rng.integers(-5, 6, len(i))
                mask = rng.random(len(i)) < 0.82
                try:
                    p = SprintCut((i, j), w, n=n, device="cpu", mask=mask)
                except ValueError as e:
                    self.assertIn("CPU path solver unavailable", str(e))
                    continue
                while not p.complete:
                    r = p.step(81)
                bits = r.best_solution.numpy()
                v = w[mask & (bits[i] != bits[j])].sum()
                self.assertEqual(v, r.best_energy.item())
                self.assertEqual(v, brute(n, i[mask], j[mask], w[mask]))

    def test_cycle_and_parallel(self):
        i = np.array([0, 1, 2, 3, 4, 5, 6])
        j = np.array([1, 2, 0, 4, 3, 5, 7])
        w = np.array([2, -4, 3, -2, 5, 30, 7])
        p = SprintCut((i, j), w, n=9, device="cpu")
        expected = brute(9, i, j, w)
        w[:] = 0
        r = p.step()
        self.assertTrue(p.complete)
        r.best_solution.zero_()
        self.assertEqual(p.step().best_energy.item(), expected)
        self.assertTrue(p.step().best_solution.any())

    def test_multiple_batches(self):
        i, j = np.triu_indices(10, 1)
        w = np.arange(len(i)) % 5 + 1
        p = SprintCut((i, j), w, n=10, device="cpu")
        p.step(-1)
        self.assertFalse(p.complete)
        r = p.step(2)
        self.assertTrue(p.complete)
        self.assertEqual(r.best_energy.item(), brute(10, i, j, w))

    def test_reject(self):
        for w in ([0.5], [2**29], [np.nan]):
            with self.assertRaises(ValueError):
                SprintCut(([0], [1]), w, n=2, device="cpu")
        with self.assertRaises(ValueError):
            SprintCut(([0], [2]), [1], n=2, device="cpu")

    @unittest.skipUnless(
        torch.cuda.is_available() and importlib.util.find_spec("cupy"), "CUDA required"
    )
    def test_handoff_and_fallback(self):
        i, j = np.triu_indices(10, 1)
        i = np.r_[i, 0]
        j = np.r_[j, 10]
        w = np.arange(len(i)) % 5 + 1
        p = SprintCut((i, j), w, n=11)
        p.step(1)
        self.assertFalse(p.complete)
        self.assertEqual(p.step(2).best_energy.item(), brute(11, i, j, w))
        self.assertTrue(p.complete)
        p = SprintCut((i, j), w * 0.25, n=11)
        for seed in range(3):
            r = p.step(seed)
            b = r.best_solution.numpy()
            self.assertEqual(r.best_energy.item(), w[b[i] != b[j]].sum() * 0.25)
            self.assertFalse(p.complete)


if __name__ == "__main__":
    unittest.main()
