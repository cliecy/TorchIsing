"""Opt-in minimizer for sequential, fixed-factor binary problems."""

import torch

from .low_rank_flux import Flux, _dot, _pivots
from .low_rank_pulse import Pulse, _PulseAudit


class _Summary(_PulseAudit):
    def __init__(self, v, compiled=False):
        if not compiled or v.dtype != torch.float32:
            super().__init__(v, compiled)
            return
        from triton import next_power_of_2

        from ._flux_moments import diag_mass

        self.compiled = True
        self.v = v
        self.tile = 128
        b, n, k = v.shape
        g = self.groups = (n + 127) // 128
        self.padding = 128 * g - n
        self.padded = v
        self.diag = torch.empty((b, n), device=v.device, dtype=torch.double)
        mass = self.diag.new_empty(b, g, k)
        with torch.cuda.device(v.device):
            diag_mass[(b * g,)](v, self.diag, mass, n, g, k, next_power_of_2(k), 128)
        self.mass = mass.sum(1).norm(dim=1, keepdim=True)
        self._check_norm(v)


class Ridge(Pulse):
    """Pulse-compatible minimizer with two disjoint banks of compensating moves."""

    _audit_type = _Summary

    def _solve(self, raw, *args):
        self._regular = (
            raw.dtype == self._v.dtype == torch.float32
            and not self._spiky
            and self._common is None
        )
        ans = super()._solve(raw, *args)
        ans.solver_metadata["strategy"] = "ridge"
        return ans

    def _price(self, w, y, steps):
        if not self._compiled or not self._regular:
            return super()._price(w, y, steps)
        import triton

        from ._flux_moments import moments

        b, n, k = self._a.shape
        g = (n + 127) // 128
        c = w - 0.5 * self._d
        scale = (w.abs().mean(1, keepdim=True) + self._norm).clamp_min(1e-20)
        if (scale > 4 * self._norm).any():
            centered = (c + self._field(self._center)).abs().mean(1, keepdim=True)
            mask = centered < 0.25 * scale
            if (mask & (centered < 0.0001 * scale)).any():
                return super()._price(w, y, steps)
            scale = torch.where(mask, centered.clamp_min(0.0001 * self._norm), scale)
            if steps == self._passes:
                y = torch.where(mask, self._center, y)
            if steps > 2 and mask.any():
                steps += 3
        end = max(0.00045, min(0.003, 6 * k / n))
        # Stream V once per price update, reducing both moments in the same tile.
        s = w.new_empty((b, g, k))
        u = w.new_empty((b, g))
        with torch.cuda.device(w.device):
            for t in range(steps):
                temp = (
                    scale.clamp_min(1e-20)
                    * end
                    * (0.08 / end) ** ((steps - t - 1) / max(1, self._passes - 1))
                )
                moments[(b * g,)](
                    self._a,
                    self._d,
                    c,
                    y,
                    s,
                    u,
                    temp,
                    n,
                    g,
                    k,
                    triton.next_power_of_2(k),
                    128,
                )
                stiffness = u.sum(1, keepdim=True) / (k * temp)
                rhs = s.sum(1) - y
                if self._basis:
                    vec, val = self._basis
                    dy = _dot(_dot(rhs, vec) / (1 + stiffness * val), vec.mT)
                else:
                    dy = rhs / (1 + stiffness)
                y = y + 0.84 * dy
        return y, self._field(y)

    def _round(self, reg, raw, seed):
        levels = (self._penalty, 10 * self._penalty)
        w = self._width
        v, y = reg.a, reg.price.double()
        if (
            not self._regular
            or reg.age
            or reg.field.dtype == torch.double
            or raw.shape[1] < (1 + len(levels)) * self._width
        ):
            return super()._round(reg, raw, seed)
        m = raw.gather(1, reg.ids).double() - 0.5 * v.square().sum(2) + _dot(y, v.mT)
        if not (m.abs().mean(1) < self._threshold * self._norm[:, 0]).any():
            return Flux._round(self, reg, raw, seed)
        gen = torch.Generator(device=v.device).manual_seed(seed)
        sol, res, cost = self._walk(reg, m, y, gen, -2, -0.4, True)
        rows = torch.arange(len(v), device=v.device)
        primary = reg.fixed.scatter(1, reg.ids, sol[rows, cost.argmin(1)])
        margin = (raw.float() - 0.5 * self._d + reg.field).abs()
        margin.scatter_(1, reg.ids, torch.inf)
        # Start near the price boundary. As the residual shrinks, favor
        # shorter correction vectors. Every stage excludes all previous IDs.
        stages = [(reg.ids, sol)]
        for level in levels:
            ids = (
                (margin + level * self._d).topk(w, largest=False, sorted=False).indices
            )
            margin.scatter_(1, ids, torch.inf)
            a = self._v.gather(1, ids[:, :, None].expand(-1, -1, v.size(2))).double()
            price = (
                raw.gather(1, ids).double() - 0.5 * a.square().sum(2) + _dot(y, a.mT)
            )
            base = reg.fixed.gather(1, ids)
            x = base[:, None].expand_as(sol).contiguous()
            h = price.float()[:, None] + res.float() @ a.float().mT
            nxt, gain = _pivots(
                x, h, (a @ a.mT).float(), self._secondary_steps, self._compiled
            )
            stages.append((ids, nxt))
            if len(stages) <= len(levels):
                res = res.float() + (nxt - base[:, None]) @ a.float()
            # Approximate gains nominate a challenger only. Do not rank it
            # against the primary, warm start or incumbent until the full audit.
            cost = cost - gain.double()
        idx = cost.argmin(1)
        extra = reg.fixed.clone()
        for ids, x in stages:
            extra.scatter_(1, ids, x[rows, idx])
        if not (
            ((primary == 0) | (primary == 1)) & ((extra == 0) | (extra == 1))
        ).all():
            raise ValueError("domain")
        self._audit.extra = extra
        self._route = "cascade"
        return primary
