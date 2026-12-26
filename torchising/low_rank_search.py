"""Matrix-free FM optimization. Proposals are biased, unsuitable for sampling."""

from importlib.util import find_spec
from time import perf_counter

import torch

from . import Result, solve_low_rank
from .dispatch import choose, resolve, sync
from .verification import (
    _check_integers,
    _candidates,
    verify_candidates,
    rerank_candidates,
)


def _initialize(x, v, h, maximize, rounds, initializer):
    """Parallel support maximization or fractional minimization on the box."""
    if maximize:
        for _ in range(rounds):
            x = ((x @ v) @ v.mT + h[:, None] > 0).to(x.dtype)
        return x

    if initializer == "projected":
        # Estimate the largest eigenvalue without either Gram matrix.
        # A slight underestimate is possible, hence the incumbent guard.
        probe = v.sum(1, keepdim=True)
        floor = torch.finfo(v.dtype).tiny
        for _ in range(5):
            probe = probe / probe.norm(dim=2, keepdim=True).clamp_min(floor)
            probe = (probe @ v.mT) @ v
        lipschitz = torch.maximum(
            probe.norm(dim=2, keepdim=True), v.square().sum(2).amax(1)[:, None, None]
        )
        step = 0.8 / lipschitz.clamp_min(floor)
        y = x
        for t in range(rounds):
            gradient = (y @ v) @ v.mT + h[:, None]
            old = x
            x = (y - step * gradient).clamp_(0, 1)
            y = torch.lerp(x, old, -t / (t + 3))
        return x

    # Frank-Wolfe with an exact step along the segment toward the best
    # linearized vertex. Retain fractional mass until randomized rounding.
    for _ in range(rounds):
        gradient = (x @ v) @ v.mT + h[:, None]
        direction = (gradient < 0).to(x.dtype) - x
        slope = (gradient * direction).sum(-1, keepdim=True)
        curvature = (direction @ v).square().sum(-1, keepdim=True)
        alpha = (-slope / curvature.clamp_min(torch.finfo(v.dtype).tiny)).clamp_(0, 1)
        x = x + alpha * direction
    return x


def _torch_moves(x, z, v, w, ids, thresholds, sign, strategy):
    b, r, steps, width = ids.shape
    batch = torch.arange(b, device=x.device)[:, None]
    if strategy == "guided":
        spacing = max(1, x.size(2) // 8)
        offsets = torch.arange(8, device=x.device) * spacing
    score = x.new_zeros(b, r)
    best = score.clone()
    incumbent = x.clone()
    counts = torch.zeros_like(score, dtype=torch.int32)
    for t in range(steps):
        i = ids[:, :, t, 0].long()
        bit = x.gather(2, i[..., None]).squeeze(-1)
        vi = v[batch, i]
        d = 1 - 2 * bit
        gain = sign * d * (w[batch, i] + (vi * (z - bit[..., None] * vi)).sum(-1))
        dz = d[..., None] * vi
        if width > 1:
            pool = ids[:, :, t, 1:].long()
            if strategy == "guided":
                pool = (pool + offsets).remainder_(x.size(2))
            bits = x.gather(2, pool)
            rows = v[batch[..., None], pool]
            # Evaluate partner fields at the projection AFTER the anchor.
            fields = w[batch[..., None], pool] + (
                rows * ((z + dz)[:, :, None] - bits[..., None] * rows)
            ).sum(-1)
            extra = sign * (1 - 2 * bits) * fields
            value, slot = extra.masked_fill(pool == i[..., None], -torch.inf).max(-1)
            pair = value.isfinite() if strategy == "block" else (value > 0)
            j = pool.gather(2, slot[..., None]).squeeze(-1)
            other = x.gather(2, j[..., None]).squeeze(-1)
            change = pair * (1 - 2 * other)
            dz += change[..., None] * v[batch, j]
            gain += torch.where(pair, value, 0)
        ok = gain >= thresholds[:, :, t]
        if width > 1:
            x.scatter_(2, j[..., None], (other + ok * change)[..., None])
        x.scatter_(2, i[..., None], (bit + ok * d)[..., None])
        z += ok[..., None] * dz
        score += ok * gain
        incumbent = torch.where((score > best)[..., None], x, incumbent)
        best = torch.maximum(score, best)
        counts += ok
    return incumbent, counts


@torch.no_grad()
def solve_low_rank_search(
    V,
    w,
    *,
    maximize=False,
    offset=0.0,
    device="auto",
    dtype=torch.float32,
    num_replicas=32,
    steps=256,
    seed=0,
    warm_start=None,
    strategy="auto",
    backend="auto",
    refresh=4096,
    init_rounds=None,
    initializer="auto",
    order="cyclic",
):
    """Optimize w·x + sum_{i<j} <Vi,Vj> xi xj + offset for binary x.

    Inputs [N,K], [N] or [B,N,K], [B,N]. Binary warm starts match w
    or insert a replica axis of length 1..num_replicas before N. Each
    supplied start is retained as a candidate. Returns a sorted Result.
    'single', 'block' (random pair) and 'guided' (best conditional partner
    or anchor alone) count proposals, not bits. Each refresh restarts from
    the block incumbent. Use steps=0 for initialization only and
    init_rounds=0 to disable continuous initialization. CPU/CUDA only.
    A cyclic sweep uses a random phase and spans short refreshes. Optional
    'projected' replaces the default Frank-Wolfe box initialization for
    minimization. Maximization uses support updates, fused on eligible
    Triton shapes when initializer='auto'. On small CPU problems (N<=512)
    with default policy and no warm start, prefer the existing native SA
    if available. Select strategy='guided' to request joint search there.
    Repeatability assumes the same backend, device, dtype and math settings.
    """
    start = perf_counter()
    auto_init = init_rounds is None
    if auto_init:
        init_rounds = 16 if maximize else 8
    if (
        dtype not in (torch.float32, torch.float64)
        or order not in ("random", "cyclic")
        or initializer not in ("auto", "projected", "fw")
        or backend not in ("auto", "torch", "triton")
        or strategy not in ("auto", "single", "block", "guided")
        or any(
            type(n) is not int or n < 0
            for n in (steps, num_replicas, refresh, init_rounds)
        )
        or not num_replicas
        or not refresh
        or w is None
    ):
        raise ValueError("invalid low-rank search configuration")
    dev = resolve(
        "cuda" if backend == "triton" and str(device) == "auto" else device, dtype
    )
    if dev.type == "mps":
        if str(device) != "auto":
            raise ValueError("low-rank search requires CPU or CUDA")
        dev = torch.device("cpu")
    with torch.autocast(device_type=dev.type, enabled=False):

        def cast(a):
            _check_integers(a)
            if torch.is_complex(torch.as_tensor(a)):
                raise ValueError("expected real coefficients")
            return torch.as_tensor(a, device=dev, dtype=dtype).contiguous()

        v = cast(V)
        single = v.ndim == 2
        if single:
            v = v[None]
        if v.ndim != 3 or not v.numel():
            raise ValueError("expected nonempty [N,K] or [B,N,K]")
        b, n, k = v.shape
        r = num_replicas
        raw_w = w
        w = cast(w)
        if w.shape != ((n,) if single else (b, n)):
            raise ValueError("linear term shape mismatch")
        w = w.reshape(b, n)
        _check_integers(offset)
        if torch.as_tensor(offset).is_complex():
            raise ValueError("complex offset")
        bias = torch.as_tensor(offset, dtype=torch.float64, device=dev).expand(b)[
            :, None
        ]

        if n == 1:
            # No pair interaction exists. Preserve tiny w even for huge V.
            v = v * 0.0
        diag = v.square().sum(-1)
        h = w - 0.5 * diag
        if not (h.isfinite().all() & diag.isfinite().all() & bias.isfinite().all()):
            raise ValueError("nonfinite coefficients or factor norm overflow")
        if (
            dev.type == "cpu"
            and backend == "auto"
            and strategy == "auto"
            and warm_start is None
            and steps
            and auto_init
            and initializer == "auto"
            and refresh == 4096
            and n <= 512
            and max(v.numel(), b * r * max(n, k, steps)) < 2**31
            and find_spec("torchising._native")
        ):
            # Stock CPU SA has no warm-start interface. Only dispatch when
            # the caller has not requested specific search operations.
            pre = perf_counter() - start
            result = solve_low_rank(
                v[0] if single else v,
                w[0] if single else w,
                maximize=maximize,
                offset=0.0,
                device="cpu",
                dtype=dtype,
                backend="native",
                steps=steps,
                num_replicas=r,
                order="sequential" if order == "cyclic" else "random",
                seed=seed,
            )
            rank = rerank_candidates(
                result.solutions, V=V, linear=raw_w, maximize=maximize, offset=offset
            )
            result.solutions, result.energies = rank.solutions, rank.energies
            result.best_solution, result.best_energy = (
                rank.best_solution,
                rank.best_energy,
            )
            result.solver_metadata.update(strategy="native_sa", optimizer=True)
            result.preprocessing_time += pre
            result.runtime = perf_counter() - start
            return result
        if strategy == "auto":
            strategy = "single" if maximize and n >= 1024 and k <= 16 else "guided"
            if steps >= 4 * n and strategy == "guided" and auto_init:
                init_rounds = 0
        partners = {"guided": 8, "single": 0, "block": 1}[strategy]
        width = 1 + int(partners > 0)
        size = max(v.numel(), b * r * max(n, k, width * min(refresh, steps)))
        if backend == "auto" and (dev.type != "cuda" or k > 256 or n >= 2**30):
            backend = "torch"
        if backend == "triton" and (k > 256 or n >= 2**30):
            raise ValueError("triton search requires K <= 256 and N < 2**30")
        backend = choose(backend, dev, dtype, k, size)
        generator = torch.Generator(device=dev).manual_seed(seed)
        rng = dict(generator=generator, device=dev)
        sign = 1 if maximize else -1
        x = torch.randint(2, (b, r, n), dtype=dtype, **rng)
        if warm_start is not None:
            warm = _candidates(warm_start).to(dev)
            if single:
                warm = warm[None]
            if warm.ndim == 2:
                warm = warm[:, None]
            if (
                warm.ndim != 3
                or warm.shape[0] != b
                or warm.shape[2] != n
                or not 1 <= warm.shape[1] <= r
                or warm.is_complex()
                or not ((warm == 0) | (warm == 1)).all()
            ):
                raise ValueError("invalid binary warm_start shape or value")
            x[:, : warm.shape[1]] = warm

        # Rescore using fresh projections. Keep bias out of comparisons.
        def energy(bits):
            return 0.5 * (bits @ v).square().sum(-1) + (bits * h[:, None]).sum(-1)

        def retain(old, candidate):
            better = sign * (energy(candidate) - energy(old)) > 0
            return torch.where(better[..., None], candidate, old)

        initial = x if warm_start is not None else None
        fused_support = False
        if init_rounds:
            if (
                initializer == "auto"
                and backend == "triton"
                and maximize
                and 1024 <= n <= 2048
                and k <= 8
            ):
                fused_support = True
                from ._low_rank_moves import support

                with torch.cuda.device(dev):
                    proposal = support(x, v, h, init_rounds)
            else:
                proposal = _initialize(x, v, h, maximize, init_rounds, initializer)
            if not maximize:
                proposal = (proposal > torch.rand(x.shape, dtype=dtype, **rng)).to(
                    dtype
                )
            x = retain(x, proposal)
            del proposal
        counts = torch.zeros((b, r), device=dev, dtype=torch.int64)
        # Scale by the typical active interaction and linear costs.
        scale = (
            (diag + w.abs()).mean(1, keepdim=True).clamp_min(torch.finfo(dtype).tiny)
        )
        base_scale = scale
        sync(dev)
        prep = perf_counter() - start
        for first in range(0, steps, refresh):
            length = min(refresh, steps - first)
            ids = torch.randint(n, (b, r, length, width), dtype=torch.int32, **rng)
            if order == "cyclic":
                # Each replica traverses the full ring from a random phase.
                if not first or refresh >= n:
                    phase = ids[:, :, :1, 0].clone()
                else:
                    phase = (phase + refresh) % n
                ids[:, :, :, 0] = (
                    phase + torch.arange(length, dtype=torch.int32, device=dev)
                ).remainder_(n)
            u = torch.rand((b, r, length), dtype=dtype, **rng)
            fraction = torch.arange(
                first, first + length, device=dev, dtype=dtype
            ) / max(1, steps - 1)
            threshold = u.clamp_min_(torch.finfo(dtype).tiny).log_()
            threshold *= scale[..., None] * (0.25 * torch.exp(-6 * fraction))
            trial = x.clone()
            z = trial @ v
            if backend == "triton":
                from ._low_rank_moves import run

                with torch.cuda.device(dev):
                    accepted = run(trial, z, v, w, ids, threshold, sign, partners)
            else:
                trial, accepted = _torch_moves(
                    trial, z, v, w, ids, threshold, sign, strategy
                )
            x = retain(x, trial)
            del ids, threshold, u, trial, z
            counts += accepted
            # Cool faster in high-acceptance batches and reheat stalled ones.
            if first + length < steps:
                rate = accepted.to(dtype).mean(1, keepdim=True) / length
                scale = torch.minimum(scale * (0.15 - rate).exp(), 4 * base_scale)

        def rescore(bits):
            return verify_candidates(bits, V=V, linear=raw_w)

        if initial is None:
            e = rescore(x)
        else:
            e, original = rescore(torch.cat((x, initial), 1)).chunk(2, dim=1)
            restore = sign * (original - e) > 0
            x = torch.where(restore[..., None], initial, x)
            e = torch.where(restore, original, e)
        e, ranking = e.sort(descending=maximize)
        e = e + bias
        if not e.isfinite().all():
            raise ValueError("energy overflow, rescale inputs")
        x = x.gather(1, ranking[..., None].expand_as(x))
        if single:
            x, e = x[0], e[0]
        total = int(counts.sum())
        sync(dev)
        return Result(
            x[..., 0, :],
            e[..., 0],
            x,
            e,
            perf_counter() - start,
            prep,
            total,
            b * r * steps,
            seed,
            dict(
                backend=backend,
                device=str(dev),
                maximize=maximize,
                strategy=strategy,
                refresh=refresh,
                init_rounds=init_rounds,
                initializer=initializer,
                fused_support=fused_support,
                order=order,
                optimizer=True,
            ),
        )
