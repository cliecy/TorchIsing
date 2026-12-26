"""Explicit adaptive variant with full-space ranking of guided proposals."""
from importlib.util import find_spec
from time import perf_counter

import torch

from .low_rank_active import _best_prefix, _dual, _project, _subproblem
from .low_rank_adaptive import PreparedLowRank, _repair, _winner
from .low_rank_fit import _anneal
from .verification import _extreme


def _proposals(v, w, seed, prefix):
    """One guided block. Return the start and every replica, never reduced energies."""
    from ._low_rank_moves import run

    a, c = (v, w) if prefix else (v.float(), w.float())
    b, n, k = a.shape
    diag = a.square().sum(2)
    h = c - 0.5 * diag
    scale = (diag + c.abs()).mean(1, keepdim=True).clamp_min(1e-30)
    margin, _ = _dual(a, h, diag, scale, 8, precise_w=w if prefix else None)
    if prefix:
        start = _best_prefix(v, w, margin)
        rank = (1 - 2 * start) * (h + _project(_project(start, a), a.mT)) + 0.5 * diag
    else:
        start = (margin < 0).float()
        rank = margin.abs()
    width = min(n, max(256, 16 * k))
    ids = rank.topk(width, largest=False).indices
    factors, costs, initial = _subproblem(a, c, start, ids)
    factors, costs = factors.float(), costs.float()
    replicas, length = 8, 2 * width
    # Match the stock cyclic guided proposal stream, including its initial draw.
    generator = torch.Generator(device=v.device).manual_seed(seed)
    rng = dict(device=v.device, generator=generator)
    x = torch.randint(2, (b, replicas, width), dtype=torch.float32, **rng)
    x.copy_(initial[:, None])
    picks = torch.randint(width, (b, replicas, length, 2), dtype=torch.int32, **rng)
    picks[..., 0] = (picks[:, :, :1, 0] + torch.arange(
        length, device=v.device, dtype=torch.int32)).remainder_(width)
    u = torch.rand((b, replicas, length), dtype=torch.float32, **rng)
    t = torch.arange(length, device=v.device, dtype=torch.float32) / (length - 1)
    rate = (factors.square().sum(2) + costs.abs()).mean(1, keepdim=True)
    floor = torch.finfo(torch.float32).tiny
    rate = rate.clamp_min(floor)[..., None] * (0.25 * torch.exp(-6 * t))
    u.clamp_min_(floor).log_().mul_(rate)
    with torch.cuda.device(v.device):
        run(x, x @ factors, factors, costs, picks, u, -1, 8)
    pool = start.float()[:, None].expand(-1, replicas + 1, -1).contiguous()
    pool[:, 1:].scatter_(2, ids[:, None].expand(-1, replicas, -1), x)
    return pool


class PreparedRadial(PreparedLowRank):
    """PreparedLowRank contract, with optional native CPU acceleration."""
    _requires_native = False
    # The base class shares active initialization. Here radial uses guided
    # proposals instead, so it must never change an active row's initializer.
    _initial_groups = {"aligned": "walk", "tail": "curvature"}

    def _initial(self, ids, v, w, old, seed):
        route = self.plan[ids[0]]
        if route == "radial":
            self.paths.append("full-space guided")
            return _proposals(v, w, seed, False)
        if route == "active":
            self.paths.append("solve_low_rank_active")
        native = find_spec("torchising._native") is not None
        if route != "guard" and (native or route not in ("tail", "curvature")):
            return super()._initial(ids, v, w, old, seed)
        # Do not send unsafe magnitudes to a reduced FP32 walk.
        if route == "guard" and (_extreme(v, w) or (v == v[:, :1]).all()):
            self.paths.append("original guard")
            return super()._initial(ids, v, w, old, seed)
        if v.is_cuda:
            pool = _proposals(v, w, seed, True)
            self.paths.append("FP64 prefix + guided")
        else:
            diag = v.square().sum(2)
            scale = (diag + w.abs()).mean(1, keepdim=True).clamp_min(1e-150)
            margin, _ = _dual(v, w - 0.5 * diag, diag, scale, 8, precise_w=w)
            pool = _best_prefix(v, w, margin)[:, None].float()
            self.paths.append("FP64 prefix")
        single = torch.zeros_like(old).scatter_(1, w.argmin(1, keepdim=True), 1)
        extras = [pool, single[:, None]]
        if native:
            extras.append(_anneal(v.cpu(), w.cpu(), seed).to(old)[:, None])
            self.paths.append("native 8N")
        candidates = torch.cat(extras, 1)
        if v.is_cuda:
            # Only repair dispersed directions with highly unequal lengths.
            # Normalize rows for diagnosis, never for evaluating the objective.
            q = self.scale[ids, None]
            norm = v.square().sum(2)
            unit = v / norm.clamp_min(1e-100).sqrt()[..., None]
            gram = unit.mT @ unit / v.size(1)
            diffuse = v.size(2) * gram.square().sum((1, 2)) < 1 / 0.72
            tail = (norm / q).square().mean(1) >= 2.5
            eligible = diffuse & tail & (q[:, 0] >= 2**-16) & (q[:, 0] <= 2**16)
            rows = eligible.nonzero().flatten()
            if len(rows):
                inc, _ = _winner(v, w, torch.cat((old[:, None], candidates), 1))
                trial = _repair(
                    (v[rows] / q[rows, :, None].sqrt()).float(),
                    (self.field[ids][rows] / q[rows]).float(),
                    inc[rows], seed,
                )
                inc[rows], _ = _winner(v[rows], w[rows], torch.cat(
                    (inc[rows, None], trial), 1))
                candidates = torch.cat((candidates, inc[:, None]), 1)
                self.paths.append("directional tail repair")
        return candidates

    def step(self):
        self.paths = []
        result = super().step()
        result.solver_metadata.update(
            requested_strategy="radial", proposal_paths=self.paths
        )
        return result


def solve_low_rank_radial(V, w, *, seed=0, offset=0., warm_start=None,
                          maximize=False, device="auto"):
    """Run one synchronous step, including setup."""
    start = perf_counter()
    result = PreparedRadial(V, w, seed=seed, offset=offset, warm_start=warm_start,
                            maximize=maximize, device=device).step()
    result.runtime = perf_counter() - start
    return result
