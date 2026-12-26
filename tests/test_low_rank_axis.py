import itertools
import unittest

import numpy as np
import torch

from torchising.low_rank_axis import PreparedAxis, _walk


def audit(v, w, x):
    x = x.double()
    a = v.double() * x[..., None]
    return (x * w.double()).sum(-1) + (a[..., 1:, :] * a.cumsum(-2)[..., :-1, :]).sum(
        (-2, -1)
    )


class AxisTest(unittest.TestCase):
    def test_tiny(self):
        g = torch.Generator().manual_seed(65)
        for n in (1, 7, 10):
            v = torch.randn((2, n, 4), generator=g, dtype=torch.double)
            w = torch.randn((2, n), generator=g, dtype=torch.double)
            if n > 1:
                v[:, 0] = -v[:, 1]
            x = torch.tensor(list(itertools.product([0.0, 1.0], repeat=n)))
            values = audit(v[:, None], w[:, None], x)
            for maximize in (True, False):
                expected = (values.max if maximize else values.min)(1).values
                for offset in (1e30, -3.5):
                    r = PreparedAxis(v, w, offset=offset, maximize=maximize).step()
                    torch.testing.assert_close(audit(v, w, r.best_solution), expected)
                    torch.testing.assert_close(r.best_energy, expected + offset)

    def test_cancellation(self):
        v = np.array([[1e9], [1e-9]])
        w = np.array([-0.3, -0.3])
        for maximize, expected in ((True, 0.4), (False, -0.3)):
            r = PreparedAxis(v, w, maximize=maximize).step()
            self.assertAlmostEqual(r.best_energy.item(), expected)

    def test_validation(self):
        v = np.zeros((16, 3))
        w = np.ones(16)
        for options in (
            {"offset": np.inf},
            {"warm_start": w + 0.2},
            {"seed": -5},
            {"maximize": 1},
        ):
            with self.assertRaises(ValueError):
                PreparedAxis(v, w, **options)
        with self.assertRaises(ValueError):
            PreparedAxis(v, w * np.nan)

    def test_fallback(self):
        v = torch.randn((20, 3))
        w = torch.randn(20)
        for maximize in (True, False):
            r = PreparedAxis(v, w, maximize=maximize, offset=1.5).step()
            torch.testing.assert_close(
                r.best_energy, audit(v, w, r.best_solution) + 1.5
            )

    def check_step(self, device):
        g = torch.Generator().manual_seed(7)
        v = torch.randn((2, 641, 16), generator=g) * 0.25
        v[:, :, 1] = v[:, :, 0]
        v[0, 1:641:2] = -v[0, :640:2]
        w = 0.5 * (
            v.square().sum(2) - (v @ v.sum(1)[:, :, None]).squeeze(2)
        ) + 0.005 * torch.randn((2, 641), generator=g)
        old = v.clone()
        opts = {"device": device, "seed": 91, "offset": np.array([0.5, 3.0])}
        a = PreparedAxis(v, w, **opts)
        b = PreparedAxis(v, w, **opts)
        v.zero_()
        for _ in range(2):
            l, r = a.step(), b.step()
            self.assertEqual(l.solver_metadata["route"], "price")
            self.assertTrue(torch.equal(l.best_solution, r.best_solution))
            torch.testing.assert_close(
                l.best_energy, audit(old, w, l.best_solution) + torch.tensor([0.5, 3.0])
            )
            l.best_solution.zero_()
        ref = r.best_solution.clone()
        t = PreparedAxis(
            old, w, warm_start=ref, seed=101, device=device, offset=1e29
        ).step()
        self.assertTrue(
            (audit(old, w, t.best_solution) <= audit(old, w, ref) + 1e-9).all()
        )

    def test_cpu(self):
        self.check_step("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA disabled")
    def test_cuda(self):
        self.check_step("cuda")

    def test_hops(self):
        gen = torch.Generator().manual_seed(73)
        a = torch.randn((2, 32, 4), generator=gen) * 0.5
        x = torch.randint(2, (2, 6, 32), generator=gen).float()
        w = torch.randn((2, 1, 32), generator=gen)
        gram = a @ a.mT
        h = w + x @ gram

        def score(u):
            return (u * w).sum(-1) + 0.5 * (u @ a).square().sum(-1)

        optimum = score(x)
        anchors = (
            ((2 * x - 1) * h - 0.5 * gram.diagonal(dim1=1, dim2=2)[:, None])
            .topk(3)
            .indices
        )
        for i in anchors.unbind(2):
            z = x.scatter(2, i[:, :, None], 1 - x.gather(2, i[:, :, None]))
            optimum = torch.minimum(optimum, score(z))
            for j in range(32):
                q = z.clone()
                q[:, :, j] = 1 - q[:, :, j]
                optimum = torch.minimum(optimum, score(q))
        for dev in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            for steps in (1, 28):
                out, gain = _walk(
                    x.clone().to(dev), h.clone().to(dev), gram.to(dev), steps, True
                )
                torch.testing.assert_close(
                    score(out.cpu()), score(x) - gain.cpu(), atol=3e-5, rtol=1e-5
                )
                if steps == 1:
                    torch.testing.assert_close(
                        score(out.cpu()), optimum, atol=1e-5, rtol=1e-5
                    )


if __name__ == "__main__":
    unittest.main()
