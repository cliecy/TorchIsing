"""Shared implementation for opt-in fixed-factor trackers."""

import torch

from ._flux_audit import Audit


class StreamingAudit(Audit):
    sparse_order = True

    def project(self, bits):
        if not self.compiled:
            return super().project(bits)

        import triton

        from ._flux_project import partial

        b, r, n = bits.shape
        k = self.v.size(-1)
        proj = torch.empty(
            (b, r, self.groups, k), device=bits.device, dtype=torch.float64
        )
        with torch.cuda.device(bits.device):
            partial[(b * self.groups,)](
                self.v,
                bits.contiguous(),
                proj,
                n,
                k,
                triton.next_power_of_2(k),
                self.tile,
                self.groups,
                r,
            )
        return proj.sum(2)


class Blocked:
    """Split a tall, skinny Gram product along its long reduction dimension."""

    _audit_type = StreamingAudit

    def _covariance(self):
        a = self._a
        b, n, k = a.shape
        tile = 1024
        cut = n - n % tile
        if cut < 2 * tile or not a.is_cuda:
            return a.mT @ a
        x = a[:, :cut].view(b, cut // tile, tile, k)
        gram = (x.mT @ x).sum(1)
        if cut < n:
            tail = a[:, cut:]
            gram += tail.mT @ tail
        return gram
