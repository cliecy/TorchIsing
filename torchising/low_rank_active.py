"""Low-dimensional relaxation and restricted FM optimization for N much larger than K."""

import math
from importlib.util import find_spec
from time import perf_counter

import torch

from . import Result
from .verification import (
    _check_integers,
    _candidates,
    _exact_factor_scores,
    _extreme,
    _guard_scores,
)
from .dispatch import resolve, sync
from .low_rank_search import solve_low_rank_search


def _project(x, v):
    return torch.bmm(x[:, None], v).squeeze(1)


def _dual(v, h, diag, scale, rounds, *, precise_w=None, precise_v=None):
    """Smoothed box dual. Use the mean Hessian eigenvalue as a scalar preconditioner."""
    y = v.new_zeros(v.shape[0], v.shape[2])
    for t in range(rounds):
        temp = scale * (0.2 * math.exp(-4 * t / max(1, rounds - 1)))
        p = torch.sigmoid(-(h + _project(y, v.mT)) / temp)
        curvature = 1 + (diag * p * (1 - p)).sum(1, keepdim=True) / (v.size(2) * temp)
        y = y + 0.85 * (_project(p, v) - y) / curvature
    if precise_w is None:
        margin = h + _project(y, v.mT)
    else:
        # Adding a large common projected field in FP32 can erase the
        # ordering of nearly tied bits before the prefix scan.
        factors = (precise_v if precise_v is not None else v).double()
        corrected = precise_w.double() - 0.5 * factors.square().sum(2)
        margin = corrected + _project(y.double(), factors.mT)
    lower = margin.clamp_max(0).sum(1) - 0.5 * y.square().sum(1)
    return margin, lower


def _best_prefix(v, w, margin):
    """Evaluate all threshold cuts in a single ordered projection scan."""
    order = margin.argsort(1)
    sorted_v = v.gather(1, order[:, :, None].expand(-1, -1, v.size(2))).double()
    costs = w.double().gather(1, order)
    previous = sorted_v.cumsum(1)[:, :-1]
    costs[:, 1:] += (sorted_v[:, 1:] * previous).sum(-1)
    costs = costs.cumsum(1)
    best, last = costs.min(1, keepdim=True)
    take = (torch.arange(v.size(1), device=v.device) <= last) & (best < 0)
    return torch.zeros_like(w).scatter(1, order, take.to(w.dtype))


def _slices(size, rows):
    for first in range(0, size, rows):
        yield slice(first, min(size, first + rows))


def _portable_scores(v, w, bits):
    # Exclusive prefixes count each pair once. Bound temporary memory in N.
    b, r, n = bits.shape
    answer = bits.new_empty((b, r), dtype=torch.float64)
    for replica in range(r):
        total = answer.new_zeros(b)
        prefix = answer.new_zeros((b, v.size(2)))
        for sl in _slices(n, 4096):
            x = bits[:, replica, sl].double()
            vectors = x[:, :, None] * v[:, sl].double()
            running = vectors.cumsum(1)
            total += (x * w[:, sl].double()).sum(1)
            total += (prefix * running[:, -1]).sum(1)
            total += (vectors[:, 1:] * running[:, :-1]).sum((1, 2))
            prefix += running[:, -1]
        answer[:, replica] = total
    return answer


def _scores(v, w, bits, rows=None, *, best_only=None, winners=None):
    """Original-coefficient FP64 objectives, excluding the constant."""
    if rows is not None and len(v) > rows:
        assert winners is None
        return torch.cat(
            [
                _scores(v[sl], w[sl], bits[sl], best_only=best_only, winners=winners)
                for sl in _slices(len(v), rows)
            ]
        )
    if _extreme(v, w):
        return _exact_factor_scores(v, w, bits, best_only=best_only, winners=winners)
    if (
        v.is_cuda
        and v.size(2) <= 64
        and bits.size(2) <= 2**20
        and max(v.numel(), bits.numel()) < 2**31
        and find_spec("triton")
        and torch.cuda.get_device_capability(v.device)[0] >= 8
    ):
        from ._active_score import scores

        result, partials = scores(v.contiguous(), w.contiguous(), bits.contiguous())
        return _guard_scores(
            v, w, bits, result, partials, best_only=best_only, winners=winners
        )
    return _guard_scores(
        v, w, bits, _portable_scores(v, w, bits), best_only=best_only, winners=winners
    )


def _support(v, h, starts, rounds, momentum, original_v, original_w, rows):
    """Rank starts and every checkpoint by the original objective."""
    z = starts @ v
    previous = z
    ids = torch.arange(len(v), device=v.device)
    values = _scores(original_v, original_w, starts, rows)
    best, idx = values.max(1)
    winner = starts[ids, idx]
    for t in range(rounds):
        if rows is None:
            x = ((z @ v.mT) + h[:, None] > 0).to(v.dtype)
        else:
            # Keep the same GEMM shape and random draws. Reuse its output
            # instead of allocating a second full response and a bool mask.
            x = (z @ v.mT).add_(h[:, None]).gt_(0)
        nxt = x @ v
        if t + 1 == rounds or (t + 1) % 8 == 0:
            values = _scores(original_v, original_w, x, rows)
            top, idx = values.max(1)
            winner = torch.where((top > best)[:, None], x[ids, idx], winner)
            best = torch.maximum(best, top)
        if t == 0 or not momentum:
            z = nxt
        else:
            z = nxt + 0.9 * (nxt - previous)
        previous = nxt
        if rows is not None:
            del x
    return winner, best, best - values.median(1).values


def _subproblem(v, w, x, indices):
    """Absorb all cross-terms with frozen bits into the active linear term."""
    rows = v.gather(1, indices[:, :, None].expand(-1, -1, v.shape[-1]))
    fixed = x.scatter(1, indices, 0.0)
    costs = w.gather(1, indices) + _project(_project(fixed, v), rows.mT)
    return rows, costs, x.gather(1, indices)


def _refine(v, w, x, indices, r, seed, sweeps, original_v, original_w, rows):
    a, costs, start = _subproblem(v, w, x, indices)
    result = solve_low_rank_search(
        a,
        costs,
        device=v.device,
        dtype=v.dtype,
        warm_start=start[:, None].expand(-1, r, -1),
        init_rounds=0,
        strategy="guided",
        num_replicas=r,
        steps=indices.size(1) * sweeps,
        refresh=4096,
        seed=seed,
    )
    # The reduced solver ranks in working precision. Reconstruct every
    # returned replica plus the incumbent before choosing on full factors.
    winners = []
    for sl in _slices(len(x), rows or len(x)):
        pool = x[sl, None].expand(-1, r + 1, -1).contiguous()
        pool[:, 1:].scatter_(
            2, indices[sl, None].expand(-1, r, -1), result.solutions[sl]
        )
        values = _scores(original_v[sl], original_w[sl], pool, best_only=False)
        slot = values.argmin(1)
        winners.append(pool[torch.arange(len(pool), device=x.device), slot])
        del pool
    return torch.cat(winners), result


@torch.no_grad()
def solve_low_rank_active(
    V,
    w,
    *,
    maximize=False,
    offset=0.0,
    device="auto",
    dtype=torch.float32,
    num_replicas=None,
    seed=0,
    warm_start=None,
    rounds=None,
    active_size=None,
    sweeps=2,
    refinements=None,
    allocation="adaptive",
    momentum=True,
    prefix=False,
    memory_rows=None,
    return_fp64=False,
):
    """Optimize a binary FM and return one winner per instance in Result.

    The replica count controls internal search width. Binary warm starts
    match w. Refinements rescan all bits and re-solve a restricted problem
    for min, or restart support iterations for max. Allocation 'adaptive'
    spends each extra pass on half the rows with largest residual scores.
    For minimization, prefix=True scans all cuts of the ordered margins
    before local search. This costs a sort and several O(BNK) buffers.
    Set memory_rows to a positive integer to limit the batch dimension of
    large temporary tensors. All inputs stay on device. Random starts,
    active moves and adaptive restart selection remain batch-wide.
    Rank retained candidates using original coefficients in FP64, then add
    the offset and convert the selected score to the requested dtype.
    Set return_fp64=True to retain the original FP64 score.
    """
    start = perf_counter()
    dev = resolve(device, dtype)
    if dev.type == "mps" and str(device) == "auto":
        dev = torch.device("cpu")
    if rounds is None:
        rounds = 32 if maximize else 8
    if num_replicas is None:
        num_replicas = 16 if maximize else 8
    auto_refine = refinements is None
    if auto_refine:
        refinements = 0
    if (
        dev.type not in ("cpu", "cuda")
        or dtype not in (torch.float32, torch.float64)
        or allocation not in ("adaptive", "all", "uniform")
        or any(
            type(i) is not int or i < 0
            for i in (num_replicas, rounds, sweeps, refinements)
        )
        or not num_replicas
        or (maximize and not rounds)
        or (
            active_size is not None
            and (type(active_size) is not int or active_size <= 0)
        )
        or (
            memory_rows is not None
            and (type(memory_rows) is not int or memory_rows < 1)
        )
        or (prefix and maximize)
        or w is None
    ):
        raise ValueError("invalid active search settings")
    with torch.autocast(device_type=dev.type, enabled=False):

        def original(t):
            _check_integers(t)
            if torch.as_tensor(t).is_complex():
                raise ValueError("expected real coefficients")
            # Do not infer Python floating sequences at the default FP32.
            if isinstance(t, torch.Tensor) and t.dtype in (
                torch.float32,
                torch.float64,
            ):
                return t.to(dev).contiguous()
            return torch.as_tensor(t, dtype=torch.float64, device=dev).contiguous()

        orig_v = original(V)
        v = orig_v.to(dtype)
        single = v.ndim == 2
        if single:
            v = v[None]
            orig_v = orig_v[None]
        if v.ndim != 3 or not v.numel():
            raise ValueError("expected nonempty FM")
        b, n, k = v.shape
        r = num_replicas
        if auto_refine and maximize and b > 1:
            refinements = 1
        orig_w = original(w)
        w = orig_w.to(dtype)
        shape = (n,) if single else (b, n)
        if w.shape != shape:
            raise ValueError("linear term shape mismatch")
        w = w.reshape(b, n)
        orig_w = orig_w.reshape(b, n)
        bias = original(offset).expand(b)
        if n == 1:
            v = v * 0.0
            orig_v = v
        if memory_rows is None:
            diag = v.square().sum(2)
        else:
            diag = torch.cat([v[sl].square().sum(2) for sl in _slices(b, memory_rows)])
        h = w - 0.5 * diag
        if not (h.isfinite().all() & bias.isfinite().all()):
            raise ValueError("nonfinite FM")
        scale = (
            (diag + w.abs())
            .mean(1, keepdim=True)
            .clamp_min(math.sqrt(torch.finfo(dtype).tiny))
        )
        g = torch.Generator(device=dev).manual_seed(seed)
        warm = None
        if warm_start is not None:
            raw = _candidates(warm_start).to(dev)
            if (
                raw.shape != shape
                or raw.is_complex()
                or not ((raw == 0) | (raw == 1)).all()
            ):
                raise ValueError("invalid binary warm_start")
            warm = raw.to(dtype).reshape(b, n)
        width = min(n, active_size or max(256, 16 * k))
        ids = torch.arange(b, device=dev)
        accepted = attempted = 0
        priority = None
        allocations = []
        if not maximize:
            if prefix and memory_rows is not None:
                pieces = []
                bounds = []
                for sl in _slices(b, memory_rows):
                    cuts, bound = _dual(
                        v[sl],
                        h[sl],
                        diag[sl],
                        scale[sl],
                        rounds,
                        precise_w=orig_w[sl],
                        precise_v=orig_v[sl],
                    )
                    pieces.append(_best_prefix(orig_v[sl], orig_w[sl], cuts))
                    bounds.append(bound)
                x, lower = torch.cat(pieces), torch.cat(bounds)
                del pieces, cuts
            else:
                margin, lower = _dual(
                    v,
                    h,
                    diag,
                    scale,
                    rounds,
                    precise_w=orig_w if prefix else None,
                    precise_v=orig_v,
                )
                x = (
                    _best_prefix(orig_v, orig_w, margin)
                    if prefix
                    else (margin < 0).to(dtype)
                )
            x = x.to(dtype)

        sync(dev)
        prep = perf_counter() - start
        for stage in range(refinements + 1):
            if stage:
                count = (b + 1) // 2
                if allocation == "uniform":
                    ids = (
                        torch.arange(count, device=dev) + seed % b + stage * count
                    ) % b
                elif allocation == "adaptive":
                    assert priority is not None
                    ids = priority.topk(count).indices
                allocations.append(ids)
            full = not stage or allocation == "all"
            a, c = (v, h) if full else (v[ids], h[ids])
            source_v = (
                orig_v if full else (a if orig_v.dtype == v.dtype else orig_v[ids])
            )
            source_w = orig_w if full else orig_w[ids]
            if maximize:
                starts = torch.randint(
                    2, (a.size(0), r, n), device=dev, dtype=dtype, generator=g
                )
                if stage:
                    starts[:, 0] = x[ids]
                elif warm is not None:
                    starts[:, 0] = warm
                candidate, score, spread = _support(
                    a, c, starts, rounds, momentum, source_v, source_w, memory_rows
                )
                if memory_rows is not None:
                    del starts
                if not stage:
                    x, energy = candidate, score
                    priority = spread / (score.abs() + scale.flatten())
                else:
                    better = score > energy[ids]
                    x[ids] = torch.where(better[:, None], candidate, x[ids])
                    energy[ids] = torch.maximum(score, energy[ids])
                    priority[ids] = spread / (score.abs() + scale[ids, 0])
            else:
                base = x if full else x[ids]
                if not stage and not prefix:
                    rank = margin.abs()
                else:
                    # Reopen the best improving or cheapest exact flips globally.
                    grad = c + _project(_project(base, a), a.mT)
                    rank = (1 - 2 * base) * grad + 0.5 * diag[ids]
                indices = rank.topk(width, largest=False).indices
                if sweeps:
                    candidate, result = _refine(
                        a,
                        w if full else w[ids],
                        base,
                        indices,
                        r,
                        seed + stage,
                        sweeps,
                        source_v,
                        source_w,
                        memory_rows,
                    )
                    accepted += result.accepted_moves
                    attempted += result.attempted_moves
                else:
                    candidate = base.clone()
                x[ids] = candidate
                if stage < refinements:
                    score = _scores(
                        source_v, source_w, candidate[:, None], memory_rows
                    ).flatten()
                    gap = (score - lower[ids]) / scale[ids, 0]
                    if not stage:
                        priority = gap
                    else:
                        priority[ids] = gap

        # Adding an offset before ranking can round away real differences.
        if warm is None:
            e = _scores(orig_v, orig_w, x[:, None], memory_rows).flatten()
        else:
            e, original_energy = _scores(
                orig_v,
                orig_w,
                torch.stack((x, warm), 1),
                memory_rows,
                best_only=maximize,
            ).unbind(1)
            restore = original_energy > e if maximize else original_energy < e
            x = torch.where(restore[:, None], warm, x)
            e = torch.where(restore, original_energy, e)
        e = (e + bias.double()).to(torch.float64 if return_fp64 else dtype)
        if not e.isfinite().all():
            raise ValueError("energy overflow")
        output = x[:, None]
        scores = e[:, None]
        if single:
            output, scores = output[0], scores[0]
        selected = [part.tolist() for part in allocations]
        sync(dev)
        return Result(
            output[..., 0, :],
            scores[..., 0],
            output,
            scores,
            perf_counter() - start,
            prep,
            accepted,
            attempted,
            seed,
            dict(
                strategy="active",
                backend="hybrid",
                device=str(dev),
                maximize=maximize,
                rounds=rounds,
                prefix=prefix,
                active_size=width,
                allocated_rows=selected,
                optimizer=True,
                **({"memory_rows": memory_rows} if memory_rows is not None else {}),
            ),
        )
