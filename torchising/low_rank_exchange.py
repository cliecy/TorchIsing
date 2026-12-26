"""Opt-in screened two-flip descent on original, uncentered FM factors."""

import torch

from .low_rank_portfolio import PreparedPortfolio


def _moves(v, w, x, width):
    # For a single flip i, s_i=1-2x_i. The pair correction is
    # s_i s_j <v_i,v_j>, including all mean/residual cross terms.
    s = 1 - 2 * x
    cost = s * (w[:, None] + (x @ v) @ v.mT - x * v.square().sum(2)[:, None])
    a, idx = cost.topk(width, largest=False, sorted=False)
    rows = torch.arange(len(v), device=v.device)[:, None, None]
    signed = v[rows, idx] * s.gather(2, idx)[..., None]
    pair = signed @ signed.mT
    pair += a[..., None] + a[..., None, :]
    pair.diagonal(dim1=-2, dim2=-1).copy_(a)
    return idx, pair


def _descend(v, w, x, steps):
    x = x.to(v.dtype, copy=True)
    width = min(x.size(-1), 48)
    for _ in range(steps):
        ids, pair = _moves(v, w, x, width)
        delta, pick = pair.flatten(2).min(2, keepdim=True)
        indices = ids.gather(2, torch.cat((pick // width, pick % width), 2))
        old = x.gather(2, indices)
        # Diagonal means a single flip. Both writes then have the same value.
        x.scatter_(2, indices, torch.where(delta < 0, 1 - old, old))
    return x.float()


class PreparedExchange(PreparedPortfolio):
    """Explicit portfolio with joint one/two-bit descent on shifted GPU batches.

    Same constructor, step and run as PreparedPortfolio. CPU and out-of-scope
    models retain the parent implementation. No fixed wall-time guarantee.
    """

    def _search_pool(self, solutions, meta):
        pool = super()._search_pool(solutions, meta)
        if self.iteration == 1:
            # Complement of the diffuse-mean test in _routes. On a mixed
            # batch the other rows can also block delivery, so polish all
            # replicas in one batched operation. No per-instance targets.
            shifted = self.v.mean(1).square().sum(1) >= 0.02 * self.scale
            self.shift_rows = shifted.nonzero().flatten().tolist()
        meta["shift_rows"] = self.shift_rows.copy()
        if not self.shift_rows:
            return pool
        # Keep the incumbent and every unmodified search replica in the
        # original FP64 comparison, even on ill-conditioned coordinates.
        meta["exchange_rows"] = list(range(len(pool)))
        return torch.cat((pool, _descend(self.v, self.w, pool, 12)), 1)

    def step(self):
        result = super().step()
        meta = result.solver_metadata
        meta["requested_strategy"] = "exchange"
        meta.setdefault("exchange_rows", [])
        return result
