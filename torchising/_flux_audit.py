"""Blockwise binary64 evaluation and exact fallback for close comparisons."""

from fractions import Fraction

import torch


def _exact(a, w, bits, offset):
    """Exact prefix sum. A common dyadic grid covers every input double."""
    z = [0] * a.size(1)
    total = 0

    def fixed(x):
        num, denom = float(x).as_integer_ratio()
        return num << (1075 - denom.bit_length())

    ids = bits.nonzero().flatten()
    for v, c in zip(a[ids].tolist(), w[ids].tolist()):
        total += fixed(c) << 1074
        for j, f in enumerate(v):
            t = fixed(f)
            total += t * z[j]
            z[j] += t
    return total, Fraction(total + (fixed(offset) << 1074), 1 << 2148)


class Audit:
    """The fixed V and its diagonal are shared between rounds, never the costs."""

    sparse_order = False

    def __init__(self, v, compiled=False):
        self.compiled = compiled
        self.v = v if compiled else v.double()
        self.diag = self.v.double().square().sum(2) * 0.5
        self.mass = self.v.abs().sum(1, dtype=torch.double).norm(dim=1, keepdim=True)
        n = v.size(1)
        self.tile = 128 if compiled else 512
        self.groups = (n + self.tile - 1) // self.tile
        self.padding = self.groups * self.tile - n
        self.padded = (
            torch.nn.functional.pad(self.v, (0, 0, 0, self.padding))
            if self.padding and not compiled
            else self.v
        )

    def project(self, bits):
        b, r, n = bits.shape
        k = self.v.size(-1)
        if self.compiled:
            import triton

            from ._flux_pivots import partial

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
        x = bits.double()
        if self.padding:
            x = torch.nn.functional.pad(x, (0, self.padding))
        x = x.reshape(b, r, self.groups, self.tile).transpose(1, 2)
        z = x @ self.padded.view(b, self.groups, self.tile, k)
        return z.sum(1)

    def choose(self, raw, pool, offset, center=None):
        # Split the product into short reductions, bounding the effect of
        # projection error with the column absolute mass and the computed norm.
        b, r, _n = pool.shape
        k = self.v.size(-1)
        rows = torch.arange(b, device=pool.device)
        w = raw.double()
        z = original_z = self.project(pool)
        adjustment = 0.0
        extra = 0.0
        linear = w - self.diag
        if center is not None:
            # Treat the computed anchor as fixed. Rank without its common
            # constant, and account separately for rounding of each row dot.
            y, field = center
            z = z - y[:, None]
            linear = linear + field
            adjustment = 0.5 * y.square().sum(1)
            extra = (
                4
                * (k + 3)
                * torch.finfo(torch.double).eps
                * (
                    (self.diag + w.abs()).sum(1, keepdim=True)
                    + self.mass * y.norm(dim=1, keepdim=True)
                )
            )
        norm = z.norm(dim=2)
        term = pool.double() * linear[:, None]
        if self.padding:
            term = torch.nn.functional.pad(term, (0, self.padding))
        term = term.reshape(b, r, self.groups, self.tile)
        scores = 0.5 * z.square().sum(2) + term.sum(3).sum(2)
        gamma = 8 * torch.finfo(torch.double).eps * (self.tile + self.groups + k + 4)
        err = extra + gamma * (
            self.mass * (norm + gamma * self.mass)
            + (linear.abs() if center is not None else self.diag + w.abs()).sum(
                1, keepdim=True
            )
            + 1e-270
        )
        low, best = scores.min(1)
        maxerr = err.amax(1)
        value = low - adjustment
        if (
            (scores.topk(2, largest=False).values[:, 1] - low > 2 * maxerr)
            & (value.abs() > 4096 * maxerr)
            & ((value + offset).abs() > offset.abs() * 2**-10)
        ).all():
            return pool[rows, best], value + offset
        bits = pool[rows, best]
        low = scores[rows, best]
        near = scores - err <= (low + err[rows, best])[:, None]
        near[rows, best] = False
        risk = (value.abs() <= 4096 * err[rows, best]) | (
            (value + offset).abs() <= offset.abs() * 2**-10
        )
        result = value + offset
        remaining = 8_000_000
        for i in (risk | near.any(1)).nonzero().flatten().tolist():
            ids = [best[i].item(), *near[i].nonzero().flatten().tolist()]
            if self.sparse_order and not risk[i]:
                from ._flux_difference import strict_winner

                if strict_winner(
                    self.v[i],
                    w[i],
                    pool[i, ids],
                    original_z[i, best[i]],
                    self.mass[i, 0].item(),
                    self.tile + self.groups + 4,
                ):
                    continue
            if self.sparse_order:
                # True ties retain original order even when estimates disagree.
                ids.sort()
            distinct = []
            for j in ids:
                if not any(torch.equal(pool[i, j], p) for p in distinct):
                    distinct.append(pool[i, j])
            choices = torch.stack(distinct)
            if len(choices) == 1 and not risk[i]:
                continue
            remaining -= int(choices.sum().item()) * k
            if remaining < 0:
                raise ValueError("ambiguous scores exceed exact verification workspace")
            _, val, idx = min(
                (*_exact(self.v[i], w[i], x, offset[i]), j)
                for j, x in enumerate(choices)
            )
            bits[i] = choices[idx]
            result[i] = float(val)
        return bits, result
