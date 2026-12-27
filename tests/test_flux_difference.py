import unittest
from fractions import Fraction as F
from unittest.mock import patch

import torch

from torchising._flux_audit import Audit
from torchising._flux_difference import interval, strict_winner


def score(v, w, x):
    ids = x.nonzero().flatten().tolist()
    return sum(F(w[i].item()) for i in ids) + sum(
        F(a) * F(b)
        for i in ids
        for j in ids
        if j < i
        for a, b in zip(v[i].tolist(), v[j].tolist())
    )


class Difference(unittest.TestCase):
    def test_bounds(self):
        g = torch.Generator().manual_seed(3903)
        for t in range(25):
            v = torch.randn(9, 4, dtype=torch.double, generator=g)
            w = torch.randn(9, dtype=torch.double, generator=g)
            if t % 3 == 0:
                v[0, 0], v[2, 0], w[1] = 512.0, -(2.0**-1023), 2.0**-1074
            x, y = torch.randint(2, (2, 9), generator=g).float()
            z = y.double() @ v
            delta = score(v, w, x) - score(v, w, y)
            a, b, c = interval(v, w, x, y, z, 2.0**-35)
            self.assertLessEqual(F(a, c), delta)
            self.assertLessEqual(delta, F(b, c))
            if strict_winner(v, w, [y, x], z, v.abs().sum().item(), 520):
                self.assertGreater(delta, 0)

    def test_certify_and_tie(self):
        v = torch.ones(1, 2048, 1, dtype=torch.double)
        x = torch.ones(1, 2, 2048)
        x[0, 0, 0] = x[0, 1, 1] = 0
        w = torch.zeros_like(v[..., 0])
        w[0, 1] = -(2.0**-40)
        audit = Audit(v)
        audit.sparse_order = True
        offset = torch.tensor([2.0**90], dtype=torch.double)
        with patch("torchising._flux_audit._exact", side_effect=AssertionError):
            b, _ = audit.choose(w, x, offset)
        self.assertTrue(torch.equal(b, x[:, 0]))
        w.zero_()
        b, _ = audit.choose(w, x, offset)
        self.assertTrue(torch.equal(b, x[:, 0]))
        w[0, 1] = 2.0**-1074
        b, _ = audit.choose(w, x, offset)
        self.assertTrue(torch.equal(b, x[:, 1]))

    def test_cancel(self):
        v = torch.tensor([[[512.0], [-(2.0**-100)]]], dtype=torch.double)
        w = torch.tensor([[-1.0, 0.0]], dtype=torch.double)
        x = torch.tensor([[[1.0, 0.0], [1.0, 1.0]]])
        audit = Audit(v)
        audit.sparse_order = True
        b, e = audit.choose(w, x, torch.ones(1, dtype=torch.double))
        self.assertTrue(torch.equal(b, x[:, 1]))
        self.assertEqual(e.item(), -(2.0**-91))

    def test_dense_fallback_and_identical_rows(self):
        v = torch.zeros(8193, 1, dtype=torch.double)
        w = torch.ones(8193, dtype=torch.double)
        x = torch.ones(8193)
        y = torch.zeros_like(x)
        self.assertIsNone(interval(v, w, x, y, v[0], 0.0))
        self.assertIsNotNone(interval(v[:-1], w[:-1], x[:-1], y[:-1], v[0], 0.0))
        audit = Audit(v[None])
        audit.sparse_order = True
        pool = torch.stack([x, x, y])[None]
        bits, score = audit.choose(w[None], pool, torch.zeros(1))
        self.assertTrue(torch.equal(bits[0], y))
        self.assertEqual(score.item(), 0)

    def test_against_exact_pool_order(self):
        g = torch.Generator().manual_seed(764)
        for _ in range(12):
            v = torch.randint(-2, 3, (8, 2), generator=g).double()
            w = torch.randint(-2, 3, (8,), generator=g).double()
            w[0] += 2**-47
            pool = torch.randint(2, (6, 8), generator=g).float()
            expected = min(pool, key=lambda x: score(v, w, x))
            audit = Audit(v[None])
            audit.sparse_order = True
            bits, _ = audit.choose(w[None], pool[None], torch.zeros(1))
            self.assertTrue(torch.equal(bits[0], expected))
