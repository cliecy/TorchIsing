"""Synthetic checks of Edge on installed TorchIsing."""

import unittest
from unittest.mock import patch

import torch

from torchising.low_rank_flux import Flux
from torchising.low_rank_edge import Edge


def independent(v, w, bits):
    a = v.double() * bits.double().unsqueeze(-1)
    return (a[:, :-1].cumsum(1) * a[:, 1:]).sum((1, 2)) + (bits * w.double()).sum(1)


def sample():
    g = torch.Generator().manual_seed(9121)
    v = torch.randn((2, 8192, 16), generator=g) * 0.25
    w = 0.5 * (v.square().sum(2) - (v @ v.sum(1).unsqueeze(-1)).squeeze(-1))
    w += 0.003 * torch.randn(w.shape, generator=g)
    return v, w


class TestEdge(unittest.TestCase):
    def check_path(self, device):
        v, w = sample()
        baseline = Flux(v, device=device, seed=34)
        job = Edge(v, device=device, seed=34)
        original = v.clone()
        v.zero_()
        base = baseline.step(w)
        y = job.step(w, offset=2.0)
        self.assertEqual(y.solver_metadata["boundary"], "compensate")
        self.assertTrue(((y.best_solution == 0) | (y.best_solution == 1)).all())
        self.assertTrue((y.best_energy - 2.0 <= base.best_energy + 1e-9).all())
        torch.testing.assert_close(
            y.best_energy,
            independent(original, w, y.best_solution) + 2.0,
            atol=1e-9,
            rtol=1e-12,
        )
        old = y.best_solution.clone()
        w0 = w.clone()
        y.best_solution.zero_()
        w.zero_()
        idx = torch.tensor([[3, 5], [1, 4]])
        val = torch.tensor([[-0.1, 1.0], [0.2, -0.5]])
        with self.assertRaises(ValueError):
            job.replace(idx[:, 0:1].expand(-1, 2), val)
        z = job.replace(idx, val, offset=-5.0)
        w0.scatter_(1, idx, val)
        torch.testing.assert_close(
            z.best_energy,
            independent(original, w0, z.best_solution) - 5.0,
            atol=1e-9,
            rtol=1e-12,
        )
        self.assertTrue(
            (z.best_energy <= independent(original, w0, old) - 5.0 + 1e-9).all()
        )

    def test_cpu(self):
        self.check_path("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        self.check_path("cuda")

    def test_recovery_and_offset(self):
        v, w = sample()
        job = Edge(v, device="cpu")
        with (
            patch.object(job._audit._audit, "choose", side_effect=ValueError("test")),
            self.assertRaises(ValueError),
        ):
            job.step(w)
        self.assertIsNone(job._audit.extra)
        self.assertIsNone(job._state)
        a = job.step(w, offset=1e25)
        ref = Edge(v, device="cpu").step(w)
        self.assertTrue(torch.equal(a.best_solution, ref.best_solution))
        b = job.step(w, warm_start=ref.best_solution)
        self.assertLessEqual(float((b.best_energy - ref.best_energy).max()), 1e-9)

    def test_uniform_and_signs(self):
        job = Edge(torch.zeros(512, 3), device="cpu")
        w = torch.arange(512).float() - 301.5
        x = job.step(w, warm_start=(w < 0), offset=3.0)
        self.assertEqual(x.best_energy.item(), w[w < 0].sum().item() + 3.0)
        self.assertTrue(torch.equal(x.best_solution, w < 0))
        self.assertEqual(
            job.step(-w, warm_start=(w > 0)).best_energy.item(), -w[w > 0].sum().item()
        )


if __name__ == "__main__":
    unittest.main()
