"""Independent expanded binary scoring and session ownership tests."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from torchising.low_rank_meridian import PreparedMeridian


class MeridianTests(unittest.TestCase):
    def check(self, device, first):
        g = np.random.default_rng(843900)
        a = g.normal(size=(4, 300, 7)).astype("f")
        a[1, :, 6] = a[1, :, 0]
        a[2, ::2] = -a[2, 1::2]
        a[3] = 0
        w = g.normal(size=(4, 300))
        w[1] = 0.5 * ((a[1] ** 2).sum(1) - a[1] @ a[1].sum(0))
        o = g.normal(size=4)
        x = (w < 0).astype("B")
        q = np.triu(a.astype("d") @ a.astype("d").transpose(0, 2, 1), 1)

        def score(bits):
            return np.einsum("bi,bij,bj->b", bits, q, bits) + (bits * w).sum(1) + o

        best = score(x)
        v, c, k, h = [torch.from_numpy(t.copy()) for t in [a, w, o, x]]
        s = PreparedMeridian(
            v, c, offset=k, warm_start=h, device=device, first=first, seed=145
        )
        for t in (v, c, k, h):
            t.zero_()
        for i, r in enumerate(s.run(4)):
            self.assertEqual(r.solver_metadata["backend"], device if i else first)
            self.assertEqual(r.solver_metadata["step"], i + 1)
            z = r.best_solution.numpy()
            self.assertTrue(((z == 0) | (z == 1)).all())
            y = score(z)
            np.testing.assert_allclose(y, r.best_energy.numpy(), rtol=1e-11, atol=1e-10)
            self.assertTrue((y <= best + 1.0e-9).all())
            best = y
            r.best_solution.fill_(9)
            r.best_energy.fill_(float("nan"))
        fresh = PreparedMeridian(v, c, device=device, first=first)
        self.assertTrue(fresh.step().best_energy.eq(0).all())

    def test_cpu(self):
        self.check("cpu", "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        for first in ("cpu", "cuda"):
            self.check("cuda", first)

    def test_lazy(self):
        with patch("torch.cuda.is_available", side_effect=AssertionError):
            p = PreparedMeridian(np.zeros((256, 3)), np.full(256, -1.0), offset=4.0)
            r = p.step()
            self.assertEqual(r.best_energy.item(), -252.0)
            self.assertEqual(r.best_solution.shape, (256,))
            self.assertIsNone(p._bank)

    def test_bounds(self):
        v = np.zeros((128, 2))
        w = np.ones(128)
        for kwargs in [
            {},
            {"device": "cpu", "first": "cuda"},
            {"device": "cpu", "first": "auto"},
            {"device": "cpu", "warm_start": w * 2},
        ]:
            with self.assertRaises(ValueError):
                PreparedMeridian(v, w, **kwargs)
        with self.assertRaises(ValueError):
            list(PreparedMeridian(v, w, device="cpu").run(0))

    def test_offset(self):
        v = np.full((256, 1), 512.0)
        w = np.ones(256)
        w[5] = -(2.0**-42)
        r = PreparedMeridian(v, w, offset=2.0**-43).step()
        self.assertEqual(r.best_energy.item(), -(2.0**-43))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_kernel_costs(self):
        # Check the shortlisted prefix cost before any host-side rerank.
        from torchising._meridian_walk import walk

        rng = np.random.default_rng(2471)
        a = rng.normal(size=(2, 256, 17)).astype("f") / 4
        h = rng.normal(size=(2, 1024, 256)).astype("f")
        x = (rng.random(h.shape) > 0.5).astype("f")
        a[0, 1:32:2] = -a[0, :32:2]
        gram = a @ a.transpose(0, 2, 1)

        def cost(y):
            z = y.astype("d") @ a
            return (y * h).sum(2, dtype="d") + 0.5 * (z * z).sum(2)

        prev = cost(x)
        state = torch.from_numpy(x).cuda()
        val = torch.from_numpy(prev).cuda().float()
        walk[(2 * 1024,)](
            state,
            torch.from_numpy(h + x @ gram).cuda(),
            torch.from_numpy(gram).cuda(),
            val,
            1024,
            36,
            num_warps=1,
            enable_fp_fusion=False,
        )
        y = state.cpu().numpy()
        self.assertTrue(((y == 0) | (y == 1)).all())
        actual = cost(y)
        np.testing.assert_allclose(actual, val.cpu().numpy(), atol=0.002, rtol=1e-5)
        self.assertTrue((actual <= prev + 0.002).all())
