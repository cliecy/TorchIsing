import unittest

import torch

from torchising.low_rank_flux import Flux
from torchising._flux_audit import Audit
from torchising._flux_stream import Blocked, StreamingAudit


class Fast(Blocked, Flux):
    pass


class TestStream(unittest.TestCase):
    def test_capacity(self):
        g = torch.Generator().manual_seed(2022)
        for dev in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            for n, k in [(8197, 9), (12805, 24), (10240, 32)]:
                a = torch.randn(2, n, k, generator=g).to(dev)
                j = Fast(a, device=dev)
                audit = j._audit
                self.assertIsInstance(audit, StreamingAudit)
                ref = Audit(a, audit.compiled)
                v = a.double()
                torch.testing.assert_close(
                    j._covariance().double(), v.mT @ v, atol=0.08, rtol=1e-4
                )
                for r in range(1, 7):
                    x = torch.randint(2, (2, r, n), generator=g).float().to(dev)
                    torch.testing.assert_close(
                        audit.project(x), ref.project(x), rtol=1e-14, atol=1e-12
                    )
