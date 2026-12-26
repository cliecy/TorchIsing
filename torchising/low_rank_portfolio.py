"""Explicit adaptive FM portfolio. The default recommender is unchanged."""
from time import perf_counter

import torch

from .low_rank_adaptive import _winner
from .low_rank_radial import PreparedRadial
from .low_rank_search import solve_low_rank_search
from .verification import _extreme, _offset_scores


def _small_support(v, w):
    """FP64 multistart addition and best exchange, with a dummy zero row."""
    b, n, k = v.shape
    width = min(16, n)
    starts = w.topk(width, largest=False).indices
    batch = torch.arange(b, device=v.device)[:, None]
    rows = torch.nn.functional.pad(v, (0, 0, 0, 1))
    x = w.new_zeros(b, width, n + 1)
    x.scatter_(2, starts[..., None], 1)
    total = rows[batch, starts]
    for _ in range(width - 1):
        cost = w[:, None] + total @ v.mT
        val, idx = cost.masked_fill_(x[..., :n].bool(), torch.inf).min(2)
        idx = torch.where(val < 0, idx, n)
        total += rows[batch, idx]
        x.scatter_(2, idx[..., None], 1)
    x[..., n] = 0
    for _ in range(5):
        selected = x.topk(width, dim=2)
        idx = selected.indices.masked_fill(selected.values == 0, n)
        take = rows[batch[..., None], idx]
        rest = (total[:, :, None] - take).flatten(1, 2)
        # Deleting i saves w_i + v_i·(total - v_i). Adding j after
        # deletion costs w_j + v_j·(total - v_i), including the cross term.
        gain = (take * rest.view_as(take)).sum(-1)
        gain += torch.nn.functional.pad(w, (0, 1))[batch[..., None], idx]
        cost = (rest @ v.mT).view(b, width, width, n)
        cost += w[:, None, None]
        cost.masked_fill_(x[:, :, None, :n].bool(), torch.inf)
        val, add = cost.min(3)
        add.masked_fill_(val >= 0, n)
        delta, slot = (val.clamp_max(0) - gain).min(2, keepdim=True)
        drop = idx.gather(2, slot).masked_fill(delta >= 0, n)
        put = add.gather(2, slot).masked_fill(delta >= 0, n)
        x.scatter_(2, drop, 0).scatter_(2, put, 1)
        total = x[..., :n] @ v
    return x[..., :n].contiguous().float()


class PreparedPortfolio(PreparedRadial):
    """One stateful run. Use step() or iterate run(rounds=3).

    Keep coefficients unchanged. The same arguments and CPU return convention
    as PreparedRadial apply. Independent starts need separate objects.
    """

    @torch.no_grad()
    def __init__(self, V, w, *, seed=0, offset=0., warm_start=None,
                 maximize=False, device="auto"):
        start = perf_counter()
        super().__init__(V, w, seed=seed, offset=offset, warm_start=warm_start,
                         maximize=maximize, device=device)
        self.small = []
        self.race = False
        if self._delegate is None and self.v.size(1) <= 2048:
            q = self.scale
            mean = self.v.mean(1).square().sum(1)
            safe = (q >= 2**-16) & (q <= 2**16)
            if not _extreme(self.v, self.w):
                self.small = (safe & (mean > 0.08 * q)).nonzero().flatten().tolist()
                self.race = self.v.is_cuda and bool(safe.all())
        self.setup_time = perf_counter() - start

    def _search_pool(self, solutions, meta):
        return torch.cat((self.x[:, None], solutions), 1)

    @torch.no_grad()
    def step(self):
        start = perf_counter()
        result = super().step()
        meta = result.solver_metadata
        meta.update(requested_strategy="portfolio", support_rows=self.small.copy(),
                    search_race=self.race)
        if not self.race and (not self.small or self.iteration > 1):
            return result
        with torch.autocast(device_type=self.device.type, enabled=False):
            if self.small and self.iteration == 1:
                ix = self.small
                v, w = self.v[ix], self.w[ix]
                pool = _small_support(v, w)
                self.x[ix], self.e[ix] = _winner(
                    v, w, torch.cat((self.x[ix, None], pool), 1)
                )
            if self.race:
                trial = solve_low_rank_search(
                    self.v, self.w, device=self.device, seed=meta["seed"],
                    num_replicas=16, steps=8192, init_rounds=0,
                )
                self.x, self.e = _winner(
                    self.v, self.w, self._search_pool(trial.solutions, meta)
                )
            scores = _offset_scores(
                self.v, self.w, self.x[:, None], self.e[:, None], self.bias[:, None]
            ).flatten()
            if not scores.isfinite().all():
                raise ValueError("energy overflow")
            bits = self.x.to("cpu", copy=True)
            scores = scores.to("cpu", copy=True)
            result.best_solution = bits[0] if self.single else bits
            result.best_energy = scores[0] if self.single else scores
            result.runtime = perf_counter() - start
            return result

    def run(self, rounds=3):
        if type(rounds) is not int or rounds < 1:
            raise ValueError("expected a positive round count")
        for _ in range(rounds):
            if not self.race and self._delegate is None and not self.pending:
                break
            yield self.step()
