import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import torch

from torchising.cut_flash import FlashCut


class TestFlash(unittest.TestCase):
    def test_invalid(self):
        for i, w in [([1], [np.inf]), ([2], [1]), ([-1], [0])]:
            with self.assertRaises(ValueError):
                FlashCut((i, [0]), w, n=2)

    @unittest.skipUnless(
        importlib.util.find_spec("torchising._flash"), "native extension"
    )
    def test_signed(self):
        rng = np.random.default_rng(833)
        for n in range(1, 11):
            allbits = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
            for seed in range(20):
                i, j = rng.integers(n, size=(2, 8 * n))
                w = rng.integers(-4, 5, size=len(i))
                mask = rng.random(len(i)) < 0.9
                p = FlashCut((i, j), w, n=n, mask=mask)
                # Exercise the general opening even on tiny path-eligible cases.
                p._start(seed)
                score = (allbits[:, i] ^ allbits[:, j]) @ (w * mask)
                code = int(p._best @ (1 << np.arange(n)))
                self.assertEqual(p._score, score[code])
                if p._paths is not None:
                    q = FlashCut((i, j), w, n=n, mask=mask, device="cpu")
                    while not q.complete:
                        r = q.step(seed)
                    self.assertEqual(r.best_energy.item(), score.max())

    def test_fallback(self):
        for z in [0.5, 2**29]:
            p = FlashCut(([0, 0, 1], [1, 0, 0]), [z, 3, -1], n=2)
            if not importlib.util.find_spec("torchising._opening"):
                with self.assertRaisesRegex(RuntimeError, "_opening"):
                    p.step(8)
                continue
            r = p.step(8)
            x = r.best_solution.tolist()
            self.assertEqual(r.best_energy.item(), (z - 1) * (x[0] != x[1]))

    def test_opening(self):
        i, j = np.triu_indices(37, 1)
        w = np.ones(len(i))
        p = FlashCut((i, j), w, n=37)
        w[:] = 0
        with patch("torch.cuda.current_device", side_effect=AssertionError):
            if not any(importlib.util.find_spec("torchising." + k)
                       for k in ("_flash", "_opening")):
                with self.assertRaisesRegex(RuntimeError, "_opening"):
                    p.step(-1)
                return
            r = p.step(-1)
        b = r.best_solution.numpy()
        self.assertEqual(r.best_energy.item(), (b[i] != b[j]).sum())
        self.assertFalse(p.complete)
        self.assertIsNone(p._quick)
        b[:] = 0
        self.assertTrue(p._best.any())

    @unittest.skipUnless(
        torch.cuda.is_available() and importlib.util.find_spec("cupy"), "CUDA required"
    )
    def test_handoff(self):
        rng = np.random.default_rng(145)
        i, j = rng.integers(720, size=(2, 5000))
        w = rng.integers(-4, 6, len(i))
        p = FlashCut((i, j), w, n=720)
        best = -np.inf
        for k in range(6):
            r = p.step(k)
            x = r.best_solution.numpy()
            v = w[x[i] != x[j]].sum()
            self.assertEqual(v, r.best_energy.item())
            self.assertGreaterEqual(v, best)
            best = v
            x[:] = 0


if __name__ == "__main__":
    unittest.main()
