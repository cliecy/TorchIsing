"""Optional residual-conditioned boundary walks for Flux."""

import torch

from .low_rank_flux import Flux, _dot, _pivots


class _Finalists:
    """Attach at most one more proposal to the existing full audit."""

    def __init__(self, audit):
        self._audit = audit
        self.v = audit.v
        self.project = audit.project
        self.extra = None

    def choose(self, raw, pool, offset, center=None):
        if self.extra is not None:
            pool = torch.cat((pool, self.extra[:, None]), 1)
        return self._audit.choose(raw, pool, offset, center)


class Edge(Flux):
    """Fixed-factor minimization. The constructor and updates follow Flux."""

    _threshold = 0.00035
    _penalty = 0.008
    _trigger = 0.16
    _soft_only = False
    _secondary_steps = None

    def __init__(self, V, *, seed=0, device="cuda", backend="auto"):
        super().__init__(V, seed=seed, device=device, backend=backend)
        self._audit = _Finalists(self._audit)

    def _walk(self, reg, m, y, gen, low, high, include_sign):
        v = reg.a
        scale = m.abs().mean(1, keepdim=True).clamp_min(1e-20)
        temp = scale * torch.logspace(
            low, high, self._replicas, device=v.device, dtype=torch.float32
        )
        p = torch.sigmoid(-m.float()[:, None] / temp.float()[:, :, None])
        x = (
            torch.rand(p.shape, device=v.device, generator=gen, dtype=torch.float32) < p
        ).float()
        if include_sign:
            x[:, 0] = (m < 0).float()
        z = (reg.z - y).float()[:, None] + x @ v.float()
        h = m.float()[:, None] + z @ v.float().mT
        sol, _ = _pivots(x, h, reg.gram, self._steps, self._compiled)
        res = (reg.z - y)[:, None] + sol.double() @ v
        cost = 0.5 * res.square().sum(2) + (sol * m[:, None]).sum(2)
        return sol, res, cost

    def _round(self, reg, raw, seed):
        # A cached boundary already uses Flux's displacement correction.
        if reg.age or raw.size(1) < 2 * self._width or reg.field.dtype == torch.double:
            return super()._round(reg, raw, seed)
        v, y = reg.a, reg.price.double()
        m = raw.gather(1, reg.ids).double() - 0.5 * v.square().sum(2) + _dot(y, v.mT)
        soft = m.abs().mean(1) < self._threshold * self._norm[:, 0]
        if self._soft_only and not soft.any():
            return super()._round(reg, raw, seed)
        gen = torch.Generator(device=v.device).manual_seed(seed)
        sol, res, cost = self._walk(reg, m, y, gen, -2, -0.4, True)
        rows = torch.arange(len(y), device=y.device)
        best = cost.argmin(1)
        primary = reg.fixed.scatter(1, reg.ids, sol[rows, best])
        # Residual and squared row norms have the same units.
        tension = 0.5 * res[rows, best].square().sum(1)
        retry = tension > self._trigger * self._norm[:, 0]
        if self._soft_only or soft.any():
            # All selected columns here are outside the first support.
            priority = (
                raw.float() - 0.5 * self._d + reg.field
            ).abs() + self._penalty * self._d
            priority.scatter_(1, reg.ids, torch.inf)
            ids = priority.topk(self._width, largest=False, sorted=False).indices
            a = self._v.gather(1, ids[:, :, None].expand(-1, -1, v.size(2))).double()
            margin = (
                raw.gather(1, ids).double() - 0.5 * a.square().sum(2) + _dot(y, a.mT)
            )
            base = reg.fixed.gather(1, ids)
            x = base[:, None].expand_as(sol).contiguous()
            grad = margin.float()[:, None] + res.float() @ a.float().mT
            next_sol, _ = _pivots(
                x,
                grad,
                (a @ a.mT).float(),
                self._secondary_steps or self._steps,
                self._compiled,
            )
            delta = (next_sol - base[:, None]).double()
            after = res + delta @ a
            score = (
                cost
                + 0.5 * (after.square() - res.square()).sum(2)
                + (delta * margin[:, None]).sum(2)
            )
            j = score.argmin(1)
            extra = reg.fixed.scatter(1, reg.ids, sol[rows, j]).scatter_(
                1, ids, next_sol[rows, j]
            )
            route = "compensate"
        elif (
            self._compiled
            and retry.any()
            and (
                self._state is None
                or (
                    (
                        (raw.float() - self._state[0].float()).abs().mean(1)
                        > 0.05 * self._norm[:, 0]
                    )
                    | (tension > 0.25 * self._norm[:, 0])
                ).any()
            )
        ):
            # For stronger fields, pay fewer sign changes on a fresh bank.
            nxt, _, score = self._walk(reg, m, y, gen, -1.6, -0.6, False)
            extra = reg.fixed.scatter(1, reg.ids, nxt[rows, score.argmin(1)])
            route = "resample"
        else:
            extra = None
            route = "single"

        self._route = route
        if not ((primary == 0) | (primary == 1)).all():
            raise ValueError("nonbinary proposal")
        if extra is None:
            return primary
        if not ((extra == 0) | (extra == 1)).all():
            raise ValueError("nonbinary proposal")
        self._audit.extra = extra
        return primary

    def _solve(self, *args):
        self._route = "flux"
        try:
            answer = super()._solve(*args)
        finally:
            self._audit.extra = None
        answer.solver_metadata.update(strategy="edge", boundary=self._route)
        return answer
