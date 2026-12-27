import unittest
from unittest.mock import patch

import torch

from torchising._flux_audit import _exact
from torchising.low_rank_pulse import Pulse
from torchising.low_rank_ridge import Ridge, _Summary


def independent(v, w, bits):
    a = v.double() * bits.double().unsqueeze(-1)
    return (a[:, :-1].cumsum(1) * a[:, 1:]).sum((1, 2)) + (bits * w.double()).sum(1)


def sample():
    g = torch.Generator().manual_seed(9121)
    v = torch.randn((2, 8192, 16), generator=g) * 0.25
    w = 0.5 * (v.square().sum(2) - (v @ v.sum(1).unsqueeze(-1)).squeeze(-1))
    w += 0.003 * torch.randn(w.shape, generator=g)
    return v, w


class RidgeTests(unittest.TestCase):
    def check_sequence(self, device):
        v, w = sample()
        u = v.clone()
        a, b = (Ridge(v, device=device, seed=517) for _ in range(2))
        v.zero_()
        initial = a.step(w)
        self.assertEqual(initial.solver_metadata["boundary"], "cascade")
        ref = b.step(w)
        self.assertTrue(torch.equal(initial.best_solution, ref.best_solution))
        self.assertEqual(initial.solver_metadata["strategy"], "ridge")
        torch.testing.assert_close(
            independent(u, w, initial.best_solution),
            initial.best_energy,
            rtol=1e-11,
            atol=1e-9,
        )
        initial.best_solution.zero_()
        w.fill_(float("nan"))
        state = a._state
        with self.assertRaises(ValueError):
            a.step(w)
        indices = torch.tensor([[1, 5], [2, 6]])
        for j in range(3):
            values = torch.tensor([[4.0, -1.0], [5.0, 3.0]]) + j
            if not j:
                with (
                    patch.object(a._audit._audit, "choose", side_effect=ValueError),
                    self.assertRaises(ValueError),
                ):
                    a.replace(indices, values)
                self.assertIs(a._state, state)
                self.assertIsNone(a._audit.extra)
            x = a.replace(indices, values, offset=2.0**85)
            y = b.replace(indices, values)
            values.fill_(10.0)
            self.assertTrue(torch.equal(x.best_solution, y.best_solution))
        costs = torch.randn(w.shape, generator=torch.Generator().manual_seed(734))
        z = a.step(costs, warm_start=ref.best_solution, offset=-7.0)
        torch.testing.assert_close(
            z.best_energy,
            independent(u, costs, z.best_solution) - 7,
            rtol=1e-11,
            atol=1e-9,
        )
        self.assertTrue(
            (z.best_energy <= independent(u, costs, ref.best_solution) - 7 + 1e-9).all()
        )

    def test_cpu(self):
        self.check_sequence("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gpu(self):
        self.check_sequence("cuda")
        from importlib.util import find_spec
        if find_spec("triton") is None:
            return
        gen = torch.Generator().manual_seed(611)
        for k in (1, 7, 24, 32):
            v = torch.randn(2, 3079, k, generator=gen).cuda()
            s = _Summary(v, True)
            torch.testing.assert_close(
                s.diag, 0.5 * v.double().square().sum(2), rtol=1e-14, atol=0
            )
            torch.testing.assert_close(
                s.mass,
                v.double().abs().sum(1).norm(dim=1, keepdim=True),
                rtol=1e-14,
                atol=0,
            )
            a = Ridge(v)
            x = a.step(torch.randn(v.shape[:2], generator=gen))
            torch.testing.assert_close(
                x.best_energy,
                independent(v.cpu(), a._state[0].cpu(), x.best_solution),
                rtol=1e-10,
                atol=1e-9,
            )

    def test_cancel_and_tie(self):
        # Same FP32 score, even same FP64 total at unit scale.
        v = torch.zeros(1, 512, 2, dtype=torch.double)
        v[0, 0, 0], v[0, 1, 0] = 512.0, -(2.0**-90)
        w = torch.ones(1, 512, dtype=torch.double)
        w[0, 0], w[0, 1] = -1.0, 2.0**-1074
        pool = torch.zeros(1, 2, 512)
        pool[:, :, 0] = 1
        pool[:, 1, 1] = 1
        a = Ridge(v, device="cpu")
        with patch("torchising._flux_audit._exact", wraps=_exact) as exact:
            bits, score = a._audit.choose(w, pool, torch.ones(1, dtype=torch.double))
            self.assertTrue(exact.called)
            self.assertTrue(torch.equal(bits, pool[:, 1]))
            self.assertEqual(score.item(), -(2.0**-81))
        w[0, 1] = 2.0**-81
        bits, _ = a._audit.choose(w, pool, torch.ones(1, dtype=torch.double))
        self.assertTrue(torch.equal(bits, pool[:, 0]))
        for bad in (torch.inf, float("nan"), 2.0**19):
            with self.assertRaises(ValueError):
                a.step(torch.full_like(w, bad))
        with self.assertRaises(ValueError):
            a.step(w, offset=float("inf"))
        self.assertIsNone(a._state)

    def test_portable_fallback(self):
        v, w = sample()
        args = {"device": "cpu", "seed": 17}
        a, b = Ridge(v.double(), **args), Pulse(v.double(), **args)
        for u in [w.double(), -w.double()]:
            self.assertTrue(
                torch.equal(a.step(u).best_solution, b.step(u).best_solution)
            )

    def test_limit_and_absolute_updates(self):
        for dtype in (torch.float32, torch.float64):
            v = torch.zeros(512, 2, dtype=dtype)
            v[0] = torch.tensor([1024, 2**-20])
            with self.assertRaises(ValueError):
                Ridge(v, device="cpu")
            v.zero_()
            job = Ridge(v, device="cpu")
            w = torch.ones(512, dtype=dtype)
            w[0] = -3
            job.step(w, offset=17)
            for cost in (1., -2., -2.):
                r = job.replace(torch.tensor([0]), torch.tensor([cost], dtype=dtype))
                self.assertEqual(r.best_energy.item(), min(0, cost))
                self.assertEqual(r.best_solution[0].item(), int(cost < 0))
