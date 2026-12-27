import unittest
from unittest.mock import patch

import torch

from torchising.low_rank_flux import Flux
from torchising.low_rank_pulse import Pulse


def independent(v, w, bits):
    a = v.double() * bits.double().unsqueeze(-1)
    return (a[:, :-1].cumsum(1) * a[:, 1:]).sum((1, 2)) + (bits * w.double()).sum(1)


def sample():
    g = torch.Generator().manual_seed(9121)
    v = torch.randn((2, 8192, 16), generator=g) * 0.25
    w = 0.5 * (v.square().sum(2) - (v @ v.sum(1).unsqueeze(-1)).squeeze(-1))
    w += 0.003 * torch.randn(w.shape, generator=g)
    return v, w


class PulseTests(unittest.TestCase):
    def test_serial(self):
        for dev in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            v, w = sample()
            raw = v.clone()
            a = Pulse(v, device=dev, seed=24)
            b = Pulse(v, device=dev, seed=24)
            v.zero_()
            ans = a.step(w)
            self.assertEqual(ans.solver_metadata["boundary"], "compensate")
            self.assertTrue(torch.equal(ans.best_solution, b.step(w).best_solution))
            ids = torch.tensor([[4], [7]])
            vals = torch.tensor([[0.1], [0.2]])
            with (
                patch.object(a._audit._audit, "choose", side_effect=ValueError),
                self.assertRaises(ValueError),
            ):
                a.step(-w)
            self.assertIsNone(a._audit.extra)
            for i in range(4):
                vals = vals + 0.01
                x = a.replace(ids, vals, offset=4.0)
                y = b.replace(ids, vals, offset=4.0)
                w.scatter_(1, ids, vals)
                self.assertTrue(torch.equal(x.best_solution, y.best_solution))
                torch.testing.assert_close(
                    x.best_energy,
                    independent(raw, w, x.best_solution) + 4.0,
                    rtol=1e-11,
                    atol=1e-9,
                )
                x.best_solution.zero_()
            g = torch.Generator().manual_seed(861)
            w = torch.randn(w.shape, generator=g)
            z = a.step(w, warm_start=ans.best_solution, offset=-2.0)
            self.assertEqual(z.solver_metadata["boundary"], "flux")
            self.assertTrue(
                (
                    z.best_energy <= independent(raw, w, ans.best_solution) - 2.0 + 1e-9
                ).all()
            )

    def test_price_cache(self):
        v, w = sample()
        a = Pulse(v, device="cpu")
        b = Flux(v, device="cpu")
        for i in range(4):
            a.step(w)
            b.step(w)
            torch.testing.assert_close(
                a._state[1].field, b._state[1].field, rtol=0, atol=0
            )
            w = w + 0.0001

    def test_limits_and_backends(self):
        v = torch.zeros(512, 1)
        w = torch.zeros(512, dtype=torch.double)
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "SM80"):
                Pulse(v, device="cuda")
        with self.assertRaises(ValueError):
            Pulse(v, device="cpu", backend="triton")
        with patch("importlib.util.find_spec", return_value=None):
            job = Pulse(v, device="cpu")
            self.assertFalse(job._compiled)
            self.assertFalse(Flux(v, device="cpu")._audit.sparse_order)
            self.assertEqual(job.step(w).best_energy.item(), 0)
        for bad in (float("nan"), float("inf"), 2**18 + 0.5):
            with self.assertRaises(ValueError):
                job.replace(torch.tensor([1]), torch.tensor([bad], dtype=w.dtype))
        self.assertEqual(job.step(w).solver_metadata["iteration"], 1)
        v[0] = 1025
        with self.assertRaises(ValueError):
            Pulse(v, device="cpu")

    def test_single_row_norm_boundary(self):
        v = torch.zeros(512, 2, dtype=torch.double)
        v[-1, 0] = 1024
        Pulse(v, device="cpu")
        for extra in [2.0**-20, 2.0**-1074, float("nan")]:
            v[-1, 1] = extra
            with self.assertRaises(ValueError):
                Pulse(v, device="cpu")
