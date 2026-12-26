import unittest
from unittest.mock import patch
from importlib.util import find_spec

import torch

from torchising._flux_audit import Audit
from torchising.low_rank_flux import Flux, _pivots


def check(v, w, x):
    z = v.double() * x[..., None]
    return (w.double() * x).sum(-1) + (z[..., 1:, :] * z.cumsum(-2)[..., :-1, :]).sum(
        (-2, -1)
    )


class Tests(unittest.TestCase):
    def run_case(self, dev):
        rng = torch.Generator().manual_seed(446)
        for k in (8, 32):
            v = torch.randn(2, 1051, k, generator=rng) / k**0.5
            w = torch.randn(2, 1051, generator=rng)
            a = Flux(v, seed=11, device=dev)
            b = Flux(v.clone(), seed=11, device=dev)
            original = v.clone()
            v.zero_()
            with self.assertRaises(ValueError):
                a.replace(torch.tensor([[1], [2]]), w[:, :1])
            first = a.step(w)
            copy = b.step(w)
            self.assertTrue(torch.equal(first.best_solution, copy.best_solution))
            first.best_solution.fill_(2)
            first.best_energy.fill_(2)
            prior = w.clone()
            w.fill_(1000)
            idx = torch.tensor([[1, 3, 66], [102, 71, 69]])
            values = torch.ones(2, 3) * -77
            for bad in (idx * 0, idx - 1000, idx + 1051):
                with self.assertRaises(ValueError):
                    a.replace(bad, values)
            for n in range(5):
                vv = values + n
                t = a.replace(idx, vv, offset=0.4)
                u = b.replace(idx, vv, offset=0.4)
                prior.scatter_(1, idx, vv)
                self.assertTrue(torch.equal(t.best_solution, u.best_solution))
                self.assertEqual(t.solver_metadata["iteration"], n + 1)
                if n < 3:
                    self.assertEqual(t.solver_metadata["mode"], "patch")
                torch.testing.assert_close(
                    t.best_energy, check(original, prior, t.best_solution) + 0.4
                )
                self.assertTrue(
                    (
                        t.best_energy
                        <= check(original, prior, copy.best_solution) + 0.4 + 1e-9
                    ).all()
                )
                copy = u
            warm = (prior > 0).float()
            t = a.step(-prior, warm_start=warm, offset=1e30)
            self.assertEqual(t.solver_metadata["mode"], "build")
            self.assertTrue(
                (
                    check(original, -prior, t.best_solution)
                    <= check(original, -prior, warm) + 1e-8
                ).all()
            )
            self.assertTrue((t.best_energy == 1e30).all())

    def test_cpu(self):
        self.run_case("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA disabled")
    def test_cuda(self):
        self.run_case("cuda")

    def test_errors(self):
        v = torch.zeros(513, 2)
        w = torch.arange(513).double() - 200
        job = Flux(v, device="cpu")
        for a in [w * torch.nan, w.int(), w[:-1]]:
            with self.assertRaises(ValueError):
                job.step(a)
        with self.assertRaises(ValueError):
            job.step(w, offset=2j)
        with self.assertRaises(ValueError):
            job.step(w, warm_start=w)
        t = job.step(w, warm_start=(w < 0))
        self.assertAlmostEqual(t.best_energy.item(), w.clamp_max(0).sum().item())
        with self.assertRaises(ValueError):
            Flux(torch.full_like(v, torch.inf), device="cpu")
        e = job.replace(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=w.dtype))
        self.assertEqual(t.best_energy, e.best_energy)

    def test_pivots(self):
        g = torch.Generator().manual_seed(43)
        a = torch.randn(2, 32, 4, generator=g) / 2
        h = torch.randn(2, 1, 32, generator=g)
        x = torch.randint(2, (2, 6, 32), generator=g).float()
        gram = a @ a.mT

        def e(t):
            return 0.5 * (t @ a).square().sum(2) + (h * t).sum(2)

        for d in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            sol, gain = _pivots(
                x.clone().to(d),
                (h + x @ gram).to(d),
                gram.to(d),
                64,
                compiled=find_spec("triton") is not None,
            )
            torch.testing.assert_close(
                e(sol.cpu()), e(x) - gain.cpu(), atol=3e-5, rtol=1e-5
            )

    def test_centered_and_shock(self):
        gen = torch.Generator().manual_seed(541)
        for dev in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            v = torch.randn(1201, 8, generator=gen, dtype=torch.double) * 0.03
            v[:, 0] += 4.0
            w = 0.5 * (v.square().sum(1) - v @ v.sum(0))
            job = Flux(v, device=dev)
            out = job.step(w)
            self.assertTrue(abs(int(out.best_solution.sum()) - 600) < 40)
            torch.testing.assert_close(check(v, w, out.best_solution), out.best_energy)
            with self.assertRaises(ValueError):
                job.replace(torch.tensor([2]), torch.tensor([torch.nan], dtype=w.dtype))
            j = job.step(torch.ones_like(w))
            self.assertEqual(j.best_energy.item(), 0.0)

    def test_line_and_guard(self):
        for dev in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            self.check_leverage(dev)

    def check_leverage(self, dev):
        # Exactly one high-leverage variable, corrupted sparse updates must
        # neither bypass scoring nor carry stale scores into the next step.
        v = torch.zeros(1024, 1)
        v[0] = 100
        w = torch.ones(1024)
        w[0] = 12000.0
        job = Flux(v, device=dev)
        first = job.step(w)
        self.assertEqual(first.best_energy, 0.0)
        r = job.replace(torch.tensor([0]), torch.tensor([-2.0]), offset=1.0)
        self.assertNotEqual(r.solver_metadata["mode"], "patch")
        self.assertEqual(r.best_energy, -1.0)


class Cases(unittest.TestCase):
    def test_replay(self):
        for dev in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            g = torch.Generator().manual_seed(66)
            for n in (1024, 1031, 8193):
                a = torch.randn(2, n, 8, generator=g).double()
                w = torch.randn(2, n, generator=g).double()
                x = torch.randint(2, (2, 4, n), generator=g).float()
                bits, s = Audit(a.to(dev)).choose(
                    w.to(dev), x.to(dev), torch.ones(2, device=dev)
                )
                ref = torch.stack([check(a, w, c) for c in x.unbind(1)], dim=1)
                torch.testing.assert_close(
                    s.cpu(), ref.amin(1) + 1, rtol=1e-11, atol=1e-9
                )
                torch.testing.assert_close(check(a, w, bits.cpu()), s.cpu() - 1)

    def test_dyadic(self):
        for dev in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            a = torch.zeros(1, 1031, 2, device=dev, dtype=torch.float64)
            a[0, 0, 0] = 512.0
            a[0, -1, 0] = -(2.0**-100)
            w = torch.zeros_like(a[..., 0])
            w[0, 0] = -1.0
            bits = torch.zeros((1, 3, 1031), dtype=torch.float32, device=dev)
            bits[0, :2, 0] = 1
            bits[0, 1, -1] = 1
            x, e = Audit(a).choose(
                w, bits, torch.ones(1, device=dev, dtype=torch.double)
            )
            self.assertEqual(e.item(), -(2.0**-91))
            self.assertTrue(torch.equal(x, bits[:, 1]))
            a[0, 0, 0] = 2.0**-500
            a[0, -1, 0] = -(2.0**-500)
            w.zero_()
            x, e = Audit(a).choose(
                w, bits, torch.zeros(1, device=dev, dtype=torch.double)
            )
            self.assertEqual(e.item(), -(2.0**-1000))
            self.assertTrue(torch.equal(x, bits[:, 1]))

    def test_transaction(self):
        g = torch.Generator().manual_seed(3221)
        v = torch.randn(2, 8, 2503, generator=g).transpose(1, 2)
        w = torch.randn(2503, 2, generator=g).T
        a = Flux(v, device="cpu", backend="torch")
        b = Flux(v, device="cpu", backend="torch")
        a.step(w)
        b.step(w)
        idx = torch.tensor([[11, 19], [2, 176]])
        q = torch.zeros(2, 2)
        with (
            patch.object(
                a._audit, "choose", side_effect=ValueError("simulated failure")
            ),
            self.assertRaises(ValueError),
        ):
            a.replace(idx, q)
        with self.assertRaises(ValueError):
            a.step(w, offset=2**53 + 1)
        for i in range(12):
            rows = idx + i
            values = q + i
            r = a.replace(rows, values)
            t = b.replace(rows, values)
            w.scatter_(1, rows, values)
            values.fill_(1234)
            rows.fill_(-1)
            self.assertEqual(r.solver_metadata["iteration"], i + 1)
            torch.testing.assert_close(r.best_solution, t.best_solution)
            torch.testing.assert_close(r.best_energy, check(v, w, t.best_solution))
            region = a._state[1]
            torch.testing.assert_close(
                region.z, (region.fixed.double()[:, None] @ v.double()).squeeze(1)
            )
            r.best_solution.fill_(1)
            r.best_energy.fill_(22)
