"""Opt-in FM minimization for medium, high-rank, weak-field or radial batches."""

from math import prod
from time import perf_counter

import numpy as np
import torch

from .low_rank_active import _scores, solve_low_rank_active
from .recommend import Answer, _cuda_problem, _real, solve
from .verification import _candidates, _offset_scores


def _scope(V, w):
    if not all(isinstance(a, (np.ndarray, torch.Tensor)) for a in (V, w)):
        return False
    if V.ndim not in (2, 3):
        return False
    n, k = V.shape[-2:]
    b = 1 if V.ndim == 2 else V.shape[0]
    # Check sizes before transfers, Gram products or sorting.
    return (
        1 <= b <= 8
        and 512 <= n <= 2048
        and 16 <= k <= 48
        and n >= 16 * k
        and w.shape == V.shape[:-1]
        and all(
            torch.as_tensor(a).dtype in (torch.float32, torch.float64) for a in (V, w)
        )
    )


def _classify(V, w, dev):
    n, k = V.shape[-2:]
    v = (
        torch.as_tensor(V, dtype=torch.float64, device=dev)
        .reshape(-1, n, k)
        .contiguous()
    )
    c = torch.as_tensor(w, dtype=torch.float64, device=dev).reshape(-1, n).contiguous()
    if not (v.isfinite().all() & c.isfinite().all()):
        raise ValueError("nonfinite coefficients")
    diag = v.square().sum(2)
    scale = diag.mean(1)
    total = v.sum(1)
    field = c + 0.5 * ((v @ total.unsqueeze(-1)).squeeze(-1) - diag)
    eta = field.square().mean(1).sqrt() / scale
    peak = field.abs().amax(1) / scale
    gram = (v.mT @ v) / (scale[:, None, None] * n)
    spread = 1 / (k * gram.square().sum((1, 2)))
    # One near-copy among many independent columns can have high effective
    # rank. Bound individual absolute column cosines as well.
    mass = gram.diagonal(dim1=1, dim2=2)
    cross = gram.square()
    cross.diagonal(dim1=1, dim2=2).zero_()
    separated = (cross <= 0.25 * mass[:, :, None] * mass[:, None, :]).all((1, 2))
    # Reject exact repeated rows and their negatives, conservatively
    # rejecting distinct rows with the same scalar projection too.
    sorted_proj = v.sum(-1).abs().sort(1).values
    distinct = (sorted_proj.diff(dim=1) > 0).all(1)
    energy = diag / scale[:, None]
    kurtosis = energy.square().mean(1)
    safe = (
        distinct
        & separated
        & (scale >= 2**-16)
        & (scale <= 2**16)
        & (spread >= 0.8)
        & (total.square().sum(1) <= 0.02 * scale * n * n)
        & (energy.amin(1) > 0.001)
        & (energy.amax(1) < 56)
        & (mass.amin(1) * k > 0.4)
    )
    weak = safe & (k >= 20) & (eta <= 0.05) & (peak <= 0.32) & (kurtosis <= 1.5)
    radial = (
        safe
        & (kurtosis >= 2.5)
        & (kurtosis <= 12)
        & (eta >= 0.1)
        & (c.square().mean(1).sqrt() <= 2.5 * scale)
    )
    flags = torch.stack((weak & (eta <= 0.002), radial | (weak & (eta >= 0.0007))), 1)
    routes = tuple(
        ("auto", "active", "walk", "both")[2 * x + y] for x, y in flags.tolist()
    )
    return routes, v, c, field, scale


@torch.no_grad()
def highrank_routes(V, w):
    """Return a tuple of per-row hints, or () outside the size/type envelope.

    If any hint is 'auto', the solver delegates the entire batch unchanged.
    """
    if not _scope(V, w):
        return ()
    return _classify(V, w, torch.device("cpu"))[0]


@torch.no_grad()
def solve_low_rank_highrank(
    V,
    w,
    *,
    seed=0,
    offset=0.0,
    warm_start=None,
    device="auto",
    replicas=256,
    steps=80,
    rounds=2,
    tenure=4,
):
    """Opt-in minimization returning recommend.Answer on CPU.

    Requires CUDA SM80+ with Triton for the walk. Unsupported geometries,
    types or devices delegate to recommend.solve. Warm starts match w.
    Set tenure=0 for greedy descent, rounds=0 to skip projection seeding.
    Steps counts visited states, including the initial state. The number
    of starts and steps applies only to rows using the walk.
    """
    start = perf_counter()
    if (
        type(seed) is not int
        or not 0 <= seed < 2**63
        or any(
            type(t) is not int or not lo <= t <= hi
            for t, lo, hi in (
                (replicas, 1, 512),
                (steps, 1, 256),
                (rounds, 0, 8),
                (tenure, 0, 32),
            )
        )
    ):
        raise ValueError("invalid high-rank settings")

    def original(reason):
        ans = solve(
            V=V,
            linear=w,
            seed=seed,
            offset=offset,
            warm_start=warm_start,
            device=device,
        )
        ans.solver_metadata.update(
            requested_strategy="highrank",
            requested_device=str(device),
            fallback_reason=reason,
        )
        ans.runtime = perf_counter() - start
        return ans

    if not _scope(V, w):
        return original("unsupported shape or dtype")
    dev = torch.device("cuda" if str(device) == "auto" else device)
    if dev.type != "cuda":
        return original("highrank requires CUDA")
    reason = _cuda_problem(dev, max(prod(V.shape), prod(w.shape) * replicas))
    if reason:
        return original(reason)
    with torch.cuda.device(dev), torch.autocast(device_type="cuda", enabled=False):
        routes, v, c, field, scale = _classify(V, w, dev)
        if "auto" in routes:
            return original("unrecognized or unsafe batch geometry")
        single = V.ndim == 2
        b, n, _ = v.shape
        bias = _real(offset)
        if bias.shape not in ((), w.shape[:-1]):
            raise ValueError("invalid offset shape")
        bias = bias.to(dev).expand(b)
        pool = [
            torch.zeros_like(c, dtype=torch.float32),
            torch.ones_like(c, dtype=torch.float32),
        ]
        if warm_start is not None:
            warm = _candidates(warm_start).to(dev)
            if (
                warm.shape != w.shape
                or warm.is_complex()
                or not ((warm == 0) | (warm == 1)).all()
            ):
                raise ValueError("invalid warm start")
            pool.append(warm.reshape(b, n).float())
        aids = [j for j, s in enumerate(routes) if s in ("active", "both")]
        wids = [j for j, s in enumerate(routes) if s in ("walk", "both")]
        all_active = len(aids) == b
        all_walk = len(wids) == b
        if aids:
            active_rows = slice(None) if all_active else torch.tensor(aids, device=dev)
            x = solve_low_rank_active(
                v[active_rows], c[active_rows], seed=seed, device=dev, return_fp64=True
            ).best_solution
            if all_active:
                pool.append(x)
            else:
                extra = torch.zeros_like(pool[0])
                extra[active_rows] = x
                pool.append(extra)
        if wids:
            from ._high_rank_walk import walk

            rows = slice(None) if all_walk else torch.tensor(wids, device=dev)
            a = v[rows] / scale[rows, None, None].sqrt()
            f = field[rows] / scale[rows, None]
            cand = walk(a.float(), f.float(), seed, replicas, rounds, steps, tenure)
            if not all_walk:
                extra = cand.new_zeros(b, cand.size(1), n)
                extra[rows] = cand
                cand = extra
            pool.extend(cand.unbind(1))
        bits = torch.stack(pool, 1)
        if not ((bits == 0) | (bits == 1)).all():
            raise ValueError("invalid highrank candidate")
        winners = {}
        scores = _scores(v, c, bits, best_only=False, winners=winners)
        if not scores.isfinite().all():
            raise ValueError("nonfinite highrank scores")
        _, slot = scores.min(1)
        for row, winner in winners.items():
            slot[row] = winner
        best = scores.gather(1, slot[:, None]).flatten()
        x = bits[torch.arange(b, device=dev), slot]
        e = _offset_scores(v, c, x[:, None], best[:, None], bias[:, None]).flatten()
        if not e.isfinite().all():
            raise ValueError("energy overflow")
        x, e = x.cpu(), e.cpu()
        info = {
            "strategy": "highrank",
            "device": str(v.device),
            "objective": "V",
            "reason": "explicit highrank with geometry guard",
            "shape": list(w.shape),
            "verification": "cuda-fp64",
            "candidates": bits.size(1),
            "maximize": False,
            "budget": "short",
            "routes": list(routes),
            "backend": "triton",
            "seed": seed,
            "replicas": replicas,
            "steps": steps,
            "rounds": rounds,
            "tenure": tenure,
        }
        return Answer(
            x[0] if single else x, e[0] if single else e, info, perf_counter() - start
        )
