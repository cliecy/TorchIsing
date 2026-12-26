"""Independent dense expansion, input ownership, cold path and numerical checks."""

import unittest

import numpy as np
import torch

from torchising.low_rank_azimuth import PreparedAzimuth, solve_low_rank_azimuth


def energy(v, w, x, o):
    return (
        np.array(
            [
                float(
                    y @ np.triu(a.astype("d") @ a.astype("d").T, 1) @ y
                    + y @ u.astype("d")
                )
                for a, u, y in zip(v, w, x)
            ]
        )
        + o
    )


class TestAzimuth(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(812834)
        self.v = g.normal(size=(5, 128, 8)).astype("f")
        self.w = g.normal(size=(5, 128)).astype("f")
        self.v[0] = 0
        self.v[1, 1::2] = -self.v[1, ::2]
        self.v[2, :, -1] = self.v[2, :, 0]
        self.v[3] += 3
        self.w[2] = 0.5 * ((self.v[2] ** 2).sum(1) - self.v[2] @ self.v[2].sum(0))
        self.offset = np.arange(5.0) - 2

    def check_steps(self, device):
        v, w, o = self.v, self.w, self.offset
        x = (w < 0).astype("B")
        a, b, c, d = [np.copy(t) for t in (v, w, o, x)]
        p = PreparedAzimuth(
            torch.from_numpy(a), b, offset=c, warm_start=d, seed=3, refine_device=device
        )
        for t in (a, b, c, d):
            t.fill(0)
        best = energy(v, w, x, o)
        for j, r in enumerate(p.run(4)):
            self.assertEqual(r.solver_metadata["backend"], device if j else "cpu")
            y = r.best_solution.numpy()
            self.assertTrue(((y == 0) | (y == 1)).all())
            actual = energy(v, w, y, o)
            np.testing.assert_allclose(
                actual, r.best_energy.numpy(), rtol=1e-12, atol=1e-10
            )
            self.assertTrue((actual <= best + 1.0e-9).all())
            best = actual
            r.best_solution.fill_(17)
            r.best_energy.fill_(float("nan"))

    def test_cpu(self):
        self.check_steps("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        self.check_steps("cuda")

    def test_single(self):
        a = solve_low_rank_azimuth(self.v[4], self.w[4], offset=2.0)
        self.assertEqual(a.best_solution.shape, (128,))
        self.assertEqual(a.best_energy.ndim, 0)
        b = PreparedAzimuth(
            self.v[4], self.w[4], offset=2.0, refine_device="cuda"
        ).step()
        self.assertTrue(torch.equal(a.best_solution, b.best_solution))

    def test_offset_cancellation(self):
        v = np.ones((32, 1)) * 512.0
        w = np.ones(32)
        w[4] = -(2.0**-42)
        result = solve_low_rank_azimuth(v, w, offset=2.0**-43)
        self.assertEqual(result.best_energy.item(), -(2.0**-43))
        self.assertEqual(result.best_solution.sum().item(), 1)

    def test_reject(self):
        for args in (
            {"seed": True},
            {"warm_start": self.w},
            {"offset": np.nan},
            {"offset": self.offset[:1]},
        ):
            with self.assertRaises(ValueError):
                PreparedAzimuth(self.v, self.w, **args)
        for bad in (self.v.astype("i"), self.v[:1], self.v + np.inf):
            with self.assertRaises(ValueError):
                PreparedAzimuth(bad, self.w)
        with self.assertRaises(ValueError):
            list(PreparedAzimuth(self.v, self.w).run(0))
