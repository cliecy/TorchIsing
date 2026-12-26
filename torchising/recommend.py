"""Opt-in selection for known objectives. Return CPU FP64 scores after host or device verification."""

from dataclasses import dataclass
from importlib.util import find_spec
from time import perf_counter

import numpy as np
import torch

from . import SimulatedAnnealing
from .dense_stream import DenseStream
from .low_rank_active import solve_low_rank_active, _scores
from .low_rank_search import solve_low_rank_search
from .low_rank_balance import balance_eligible, solve_low_rank_balance
from .sparse import solve_sparse
from .sparse_elite import SparseElite
from .verification import (
    _offset_scores,
    _extreme,
    _check_integers,
    _candidates,
    _split_spin,
    rerank_candidates,
)


@dataclass
class Answer:
    best_solution: torch.Tensor
    best_energy: torch.Tensor
    solver_metadata: dict
    runtime: float


def _real(value):
    _check_integers(value)
    if torch.as_tensor(value).is_complex():
        raise ValueError("expected real coefficients")
    a = torch.as_tensor(value, dtype=torch.float64, device="cpu").detach()
    if not torch.isfinite(a).all():
        raise ValueError("nonfinite coefficients")
    return a


def _problem(Q, J, V, indices, values, linear, offset):
    inputs = dict(Q=Q, J=J, V=V, indices=indices)
    keys = [key for key, value in inputs.items() if value is not None]
    if len(keys) != 1 or (indices is None) != (values is None):
        raise ValueError("choose Q, J, V or indices with values")
    key = keys[0]
    if (linear is None) != (key == "Q"):
        raise ValueError("linear required except for Q")
    p = {"offset": _real(offset)}
    if linear is not None:
        p["linear"] = _real(linear)
    if indices is not None:
        v = p["values"] = _real(values)
        w = p["linear"]
        if v.ndim != 1 or w.ndim != 1 or not w.numel():
            raise ValueError("expected vectors")
        i, j = (torch.as_tensor(t, device="cpu") for t in indices)
        for t in (i, j):
            if t.shape != v.shape or (
                t.numel()
                and (
                    t.is_complex()
                    or t.is_floating_point()
                    or t.dtype == torch.bool
                    or t.long().min() < 0
                    or t.long().max() >= len(w)
                )
            ):
                raise ValueError("invalid endpoints")
        i, j = p["indices"] = (i.long(), j.long())
        edges = torch.minimum(i, j) * len(w) + torch.maximum(i, j)
        if (i == j).any() or edges.unique().numel() != len(i):
            raise ValueError("expected unique off-diagonal edges")
        shape = w.shape
    else:
        a = p[key] = _real(inputs[key])
        if (
            a.ndim not in (2, 3)
            or not a.numel()
            or (key != "V" and a.size(-1) != a.size(-2))
        ):
            raise ValueError("invalid matrix shape")
        shape = a.shape[:-1]
        if linear is not None:
            if p["linear"].shape not in (shape, shape[-1:]):
                raise ValueError("invalid linear shape")
            p["linear"] = p["linear"].expand(shape)
    if p["offset"].shape not in ((), shape[:-1]):
        raise ValueError("invalid offset shape")
    return key, p, shape


def _cuda_problem(dev, elements):
    if not torch.cuda.is_available() or (dev.index or 0) >= torch.cuda.device_count():
        return "CUDA unavailable"
    if not find_spec("triton") or torch.cuda.get_device_capability(dev)[0] < 8:
        return "requires Triton and SM80+"
    if torch.cuda.mem_get_info(dev)[0] < 256 * 2**20 + 96 * elements:
        return "insufficient CUDA memory"
    return None


def _select(key, p, shape, budget, device, maximize):
    n = shape[-1]
    if key == "indices":
        m = len(p["values"])
        if budget == "short" and 512 <= n and n <= m <= 32 * n:
            return "elite", "short sparse CPU budget"
        return "baseline", "small, atypical or longer sparse search"
    a = p[key]
    if n <= 10 and a.numel() <= 65536:
        return "enumerate", "small enough for exhaustive ranking"
    if key == "V":
        k = a.size(-1)
        if (a == a[..., :1, :]).all():
            return "cardinality", "identical factor rows"
        if n < 512 or k > 32:
            return "baseline", "native factor search outside active regime"
        # Reject nearly collinear, biased or highly unequal factor columns.
        gram = a.mT @ a
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(-1)
        if (
            (scale <= 0).any()
            or not ((gram / scale[..., None, None] - torch.eye(k)).abs() < 0.25).all()
            or (a.mean(-2).square() * n > 0.04 * scale[..., None]).any()
        ):
            return (
                "baseline" if maximize else "prefix"
            ), "correlated or unbalanced factors"
        if n < 8192 or k < 8 or budget == "long":
            return "baseline", "native factor search outside active regime"
        method = "active"
    elif len(shape) == 1 and 1024 <= n <= 4096 and budget == "short":
        if a.count_nonzero() < a.numel() // 4:
            return "baseline", "low density"
        method = "stream"
    else:
        return "baseline", "general CPU search"
    if device.type == "cpu":
        return "baseline", "CPU requested"
    reason = _cuda_problem(device, a.numel())
    if reason:
        return "baseline", reason
    return method, "large low-rank CUDA" if key == "V" else "short dense CUDA"


def _weak_field(p, V, linear):
    # Limit the host sort to small, diverse panels close to the measured regime.
    v, w = p["V"], p["linear"]
    n, k = v.shape[-2:]
    if not (512 <= n <= 2048 and 4 <= k <= 16 and w.numel() <= 8 * n):
        return False
    if not all(
        isinstance(t, (np.ndarray, torch.Tensor))
        and torch.as_tensor(t).dtype in (torch.float32, torch.float64)
        for t in (V, linear)
    ):
        return False
    scale = v.square().sum(-1).mean(-1)
    if not ((scale >= 2**-20) & (scale <= 2**20)).all():
        return False
    field = w + 0.5 * (
        (v @ v.sum(-2, keepdim=True).mT).squeeze(-1) - v.square().sum(-1)
    )
    if not (field.square().mean(-1).sqrt() <= 0.00021 * scale).all():
        return False
    return balance_eligible(v, w)


def _greedy(p, seed, maximize, budget):
    """Fallback coordinate descent over COO with no dense adjacency."""
    i, j = (a.numpy() for a in p["indices"])
    src, dst = np.r_[i, j], np.r_[j, i]
    order = src.argsort()
    dst = dst[order]
    weights = np.tile(p["values"].numpy(), 2)[order]
    w = p["linear"].numpy()
    ptr = np.r_[0, np.bincount(src, minlength=len(w)).cumsum()]
    bits = np.zeros(len(w), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    for _ in range(2 if budget == "short" else 8):
        changed = False
        for u in rng.permutation(len(w)):
            sl = slice(ptr[u], ptr[u + 1])
            delta = w[u] + weights[sl] @ bits[dst[sl]]
            if (1 - 2 * int(bits[u])) * delta * (1 if maximize else -1) > 0:
                bits[u] ^= 1
                changed = True
        if not changed:
            break
    return torch.from_numpy(bits[None])


def _baseline(key, p, seed, maximize, budget):
    opts = dict(seed=seed, maximize=maximize, offset=p["offset"])
    if key == "indices":
        r = solve_sparse(
            tuple(a.numpy() for a in p["indices"]),
            p["values"].numpy(),
            linear=p["linear"].numpy(),
            num_replicas=8 if budget == "short" else 16,
            sweeps=160 if budget == "short" else 480,
            **opts,
        )
        return r.solutions, r.solver_metadata["backend"]
    sa = SimulatedAnnealing(
        device="cpu",
        dtype=torch.float64,
        seed=seed,
        num_replicas=8 if budget == "short" else 16,
        steps=(2 if budget == "short" else 8) * p[key].size(-2),
    )
    if key == "J" and p[key].ndim == 3:
        batch = [
            sa.solve_ising(j, h, maximize, c)
            for j, h, c in zip(p[key], p["linear"], p["offset"].expand(len(p[key])))
        ]
        return torch.stack([r.solutions for r in batch]), batch[0].solver_metadata[
            "backend"
        ]
    args = (p[key],) if key == "Q" else (p[key], p["linear"])
    method = {"J": sa.solve_ising, "V": sa.solve_low_rank, "Q": sa.solve}[key]
    r = method(*args, maximize=maximize, offset=p["offset"])
    return r.solutions, r.solver_metadata["backend"]


def _geometry(v, w):
    """FP64 row-block checks. Keep the same Gram and bias guards as CPU."""
    k = v.size(-1)
    flags = []
    for a, b in zip(v.split(2), w.split(2)):
        a = a.double()
        # Split the long reduction so a tiny output grid does not serialize K.
        blocks = a.unfold(1, 1024, 1024).transpose(-1, -2)
        gram = (blocks.mT @ blocks).sum(1)
        tail = a[:, blocks.size(1) * 1024 :]
        if tail.size(1):
            gram += tail.mT @ tail
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(-1)
        safe = (scale > 0) & (
            (gram / scale[:, None, None] - torch.eye(k, device=a.device)).abs() < 0.25
        ).all((1, 2))
        total = a.sum(1)
        safe &= (total.square() <= 0.04 * scale[:, None] * a.size(1)).all(1)
        # Spin field is proportional to w + half the off-diagonal row sums.
        coupling = ((a @ total.unsqueeze(-1)).squeeze(-1) - a.square().sum(-1)) * 0.5
        field = b.double() + coupling
        balanced = field.norm(dim=-1) <= 0.001 * (
            b.double().norm(dim=-1) + coupling.norm(dim=-1)
        )
        flags.append(torch.stack((safe, balanced), 1))
    return torch.cat(flags).cpu()


def _accelerate(
    Q, J, V, indices, values, linear, offset, dev, strategy, opts, warm, start
):
    """Stage eligible tensor inputs once. Return None to use the general path."""
    if (
        dev.type != "cuda"
        or strategy not in ("auto", "stream", "active")
        or indices is not None
        or values is not None
    ):
        return
    if sum(a is not None for a in (Q, J, V)) != 1 or (Q is None) != (
        linear is not None
    ):
        return
    fm = V is not None
    key = "V" if fm else "J" if J is not None else "Q"
    a = V if fm else J if J is not None else Q
    if isinstance(a, np.ndarray) and a.dtype in (np.float32, np.float64):
        a = torch.as_tensor(a)
    if (
        not isinstance(a, torch.Tensor)
        or a.dtype not in (torch.float32, torch.float64)
        or a.layout != torch.strided
    ):
        return
    if strategy == "auto" and opts["budget"] != "short":
        return
    if fm:
        if (
            strategy == "stream"
            or a.ndim not in (2, 3)
            or not a.numel()
            or a.size(-2) < 8192
            or not 8 <= a.size(-1) <= 32
        ):
            return
    elif (
        strategy == "active"
        or a.ndim != 2
        or not 1024 <= len(a) <= 4096
        or len(a) != a.size(1)
    ):
        return
    reason = _cuda_problem(dev, a.numel())
    if reason:
        if strategy != "auto" and "memory" in reason:
            raise ValueError(reason)
        return
    shape = a.shape[:-1]
    bias = _real(offset)
    if bias.shape not in ((), shape[:-1]):
        raise ValueError("invalid offset shape")
    w = None
    if linear is not None:
        w = (
            _real(linear)
            if not isinstance(linear, torch.Tensor)
            or linear.dtype not in (torch.float32, torch.float64)
            else linear.detach()
        )
        if w.shape not in (shape, shape[-1:]):
            raise ValueError("invalid linear shape")
        w = w.to(dev).expand(shape)
    a = a.detach().to(dev)
    if not torch.isfinite(a).all() or (w is not None and not torch.isfinite(w).all()):
        raise ValueError("nonfinite coefficients")
    meta = dict(
        device=str(a.device),
        objective=key,
        shape=list(shape),
        verification="cuda-fp64",
        **opts,
    )
    maximize = opts["maximize"]
    short = opts["budget"] == "short"
    if fm:
        v = a.reshape(-1, *a.shape[-2:])
        w = w.reshape(-1, a.size(-2))
        flags = _geometry(v, w)
        if strategy == "auto" and not flags[:, 0].all():
            return
        ids = flags[:, 1].nonzero().flatten().tolist()
        rows = 2 if len(v) > 2 else None
        r = solve_low_rank_active(
            v,
            w,
            device=dev,
            seed=opts["seed"],
            maximize=maximize,
            memory_rows=rows,
            return_fp64=True,
            rounds=64 if maximize and not short else None,
            sweeps=2 if short else 4,
        )
        x = r.best_solution
        e = r.best_energy
        # Preserve the complete active incumbent. Compare alternatives before offset.
        pool = [torch.zeros_like(x), torch.ones_like(x)]
        if warm is not None:
            pool.append(warm.to(dev).reshape_as(x).to(x.dtype))
        if ids and strategy == "auto" and not maximize:
            extra = solve_low_rank_search(
                v[ids],
                w[ids],
                device=dev,
                seed=opts["seed"],
                num_replicas=8,
                steps=min(8192, a.size(-2)),
                strategy="guided",
            )
            candidate = x.clone()
            candidate[ids] = extra.best_solution
            pool.append(candidate)
        if warm is not None:
            # Compare the active winner and warm start in the same score pool.
            pool.append(x)
        other = torch.stack(pool, 1)
        scores = _scores(
            v, w, other, rows, best_only=maximize if warm is not None else None
        )
        if not scores.isfinite().all():
            raise ValueError("nonfinite guard score")
        best, which = scores.max(1) if maximize else scores.min(1)
        if warm is not None:
            e = scores[:, -1]
            pool.pop()
        better = best > e if maximize else best < e
        x = torch.where(
            better[:, None], other[torch.arange(len(v), device=dev), which], x
        )
        e = torch.where(better, best, e).cpu()
        if not (type(offset) in (int, float) and offset == 0):
            e = _offset_scores(
                v, w, x[:, None], e[:, None], bias.expand(shape[:-1]).reshape(-1, 1)
            ).flatten()
        e = e.reshape(shape[:-1])
        x = x.reshape(shape).cpu()
        meta.update(
            strategy="active",
            backend="hybrid",
            memory_rows=rows,
            rounds=r.solver_metadata["rounds"],
            balanced_rows=ids,
            candidates=len(pool) + 1,
            reason="override"
            if strategy != "auto"
            else "near-zero spin field, guided guard"
            if ids and not maximize
            else "large low-rank CUDA",
        )
    else:
        if strategy == "auto" and a.count_nonzero() < a.numel() // 4:
            return
        rounds = 1 if short else 3
        model = DenseStream(
            a, h=w, offset=bias, device=dev, maximize=maximize, low_latency=True
        )
        for result in model.run(seed=opts["seed"], rounds=rounds):
            pass
        x = result.best_solution
        e = torch.tensor(result.best_energy, dtype=torch.float64)
        meta.update(
            strategy="stream",
            backend="triton",
            candidates=rounds,
            reason="override" if strategy != "auto" else "short dense CUDA",
        )
    if not e.isfinite().all():
        raise ValueError("nonfinite objective")
    return Answer(x, e, meta, perf_counter() - start)


def prepare_sparse(
    indices, values, *, linear, offset=0.0, maximize=False, strategy="elite"
):
    """Prepare a reusable CPU search. Keep the context open across step(seed) calls."""
    if strategy == "sparse_plus":
        from .sparse_plus import SparsePlus

        cls = SparsePlus
    elif strategy == "elite":
        cls = SparseElite
    else:
        raise ValueError("choose elite or sparse_plus")
    return cls(indices, values, linear=linear, offset=offset, maximize=maximize)


@torch.no_grad()
def solve(
    Q=None,
    *,
    J=None,
    V=None,
    indices=None,
    values=None,
    linear=None,
    offset=0.0,
    maximize=False,
    seed=0,
    budget="short",
    device="auto",
    strategy="auto",
    warm_start=None,
):
    """Select a search or supply a candidate generator. See docs/integration.md."""
    start = perf_counter()
    if (
        type(seed) is not int
        or not 0 <= seed < 2**63
        or type(maximize) is not bool
        or budget not in ("short", "long")
    ):
        raise ValueError("invalid seed, direction or budget")
    dev = torch.device("cuda" if str(device) == "auto" else device)
    if dev.type not in ("cpu", "cuda"):
        raise ValueError("expected auto, cpu or cuda")
    if strategy == "dense_plus":
        if (
            (Q is None) == (J is None)
            or (linear is None) != (J is None)
            or any(t is not None for t in (V, indices, values, warm_start))
        ):
            raise ValueError("dense_plus requires Q alone or J with a linear field")
        from .dense_plus import solve_dense_plus

        effort = "balanced" if budget == "short" else "quality"
        x, e = solve_dense_plus(
            Q if J is None else J,
            h=linear,
            maximize=maximize,
            seed=seed,
            offset=offset,
            device=dev,
            effort=effort,
        )
        audit = dict(
            strategy=strategy,
            device=str(dev),
            backend="triton",
            reason="override",
            objective="Q" if J is None else "J",
            shape=list(x.shape),
            verification="cuda-fp64",
            seed=seed,
            budget=budget,
            effort=effort,
            maximize=maximize,
            candidates=16,
        )
        return Answer(
            x,
            torch.tensor(e, dtype=torch.double, device="cpu"),
            audit,
            perf_counter() - start,
        )
    if strategy == "highrank":
        if (
            V is None
            or linear is None
            or any(t is not None for t in (Q, J, indices, values))
            or maximize
            or budget != "short"
        ):
            raise ValueError(
                "highrank requires short-budget V minimization with linear costs"
            )
        from .low_rank_highrank import solve_low_rank_highrank

        return solve_low_rank_highrank(
            V, linear, seed=seed, device=device, offset=offset, warm_start=warm_start
        )
    if strategy == "curvature" or callable(strategy):
        from .low_rank_fit import NativeUnavailable, curvature_candidates

        if strategy == "curvature" or strategy is curvature_candidates:
            if (
                V is None
                or linear is None
                or any(t is not None for t in (Q, J, indices, values))
                or maximize
                or (dev.type != "cpu" and str(device) != "auto")
            ):
                raise ValueError(
                    "curvature requires CPU V minimization with linear costs"
                )
            if strategy == "curvature":
                args = dict(
                    V=V,
                    linear=linear,
                    seed=seed,
                    device="cpu",
                    offset=offset,
                    warm_start=warm_start,
                    budget=budget,
                )
                try:
                    ans = solve(strategy=curvature_candidates, **args)
                except NativeUnavailable as exc:
                    ans = solve(**args)
                    ans.solver_metadata["fallback_reason"] = str(exc)
                ans.solver_metadata["requested_strategy"] = "curvature"
                ans.runtime = perf_counter() - start
                return ans
    if strategy == "sparse_plus":
        if any(t is not None for t in (Q, J, V, warm_start)) or any(
            t is None for t in (indices, values, linear)
        ):
            raise ValueError("sparse_plus requires unique binary COO and linear costs")
        with prepare_sparse(
            indices,
            values,
            linear=linear,
            offset=offset,
            maximize=maximize,
            strategy=strategy,
        ) as graph:
            r = graph.run(seed, rounds=1 if budget == "short" else 3)
            audit = dict(
                r.solver_metadata,
                strategy=strategy,
                objective="indices",
                shape=list(r.best_solution.shape),
                seed=seed,
                budget=budget,
                reason="override",
                candidates=1,
                preparation_time=graph.preparation_time,
            )
        return Answer(r.best_solution, r.best_energy, audit, perf_counter() - start)
    warm = None
    if warm_start is not None:
        warm = _candidates(warm_start)
        if (
            V is None
            or warm.shape != torch.as_tensor(V).shape[:-1]
            or warm.is_complex()
            or not ((warm == 0) | (warm == 1)).all()
        ):
            raise ValueError("warm_start must be binary and match the factor rows")
    options = dict(seed=seed, maximize=maximize, budget=budget)
    failure = None
    try:
        result = _accelerate(
            Q,
            J,
            V,
            indices,
            values,
            linear,
            offset,
            dev,
            strategy,
            options,
            warm,
            start,
        )
        if result is not None:
            return result
    except (RuntimeError, ImportError, OSError, MemoryError) as exc:
        if strategy != "auto":
            raise
        failure = type(exc).__name__
        dev = torch.device("cpu")
    key, p, shape = _problem(Q, J, V, indices, values, linear, offset)
    auto = strategy == "auto"
    method, reason = (
        _select(key, p, shape, budget, dev, maximize)
        if auto
        else (strategy, "override")
    )
    if (
        auto
        and method == "baseline"
        and key == "V"
        and shape[-1] >= 8192
        and not find_spec("torchising._native")
    ):
        # Eager SA copies every bit at each proposal. Bound work without a compiler.
        method, dev = "active", torch.device("cpu")
        reason += ", native unavailable, use CPU active search"
    if (
        auto
        and key == "V"
        and method == "baseline"
        and not maximize
        and budget == "short"
        and not failure
        and _weak_field(p, V, linear)
    ):
        method, reason = "balance", "diverse weak-field factors"
    balance_info = {}
    if failure:
        reason += f", CUDA staging or solve failed ({failure})"
    actual = "cpu"
    original = p
    if not callable(method):
        p = dict(p, offset=torch.zeros_like(p["offset"]))
        if key == "J":
            p["J"], _ = _split_spin(p["J"])
    if callable(method):
        x = method(
            **{
                k: v.clone() if torch.is_tensor(v) else tuple(t.clone() for t in v)
                for k, v in p.items()
            },
            **options,
        )
        backend = getattr(method, "__name__", type(method).__name__)
        method, actual = "custom", str(torch.as_tensor(x).device)
    elif method == "enumerate" and key != "indices" and shape[-1] <= 10:
        n = shape[-1]
        bits = (torch.arange(2**n)[:, None] >> torch.arange(n)) & 1
        x = (2 * bits - 1 if key == "J" else bits).expand(*shape[:-1], -1, -1)
        backend = "torch"
    elif method == "cardinality" and key == "V":
        a = p[key]
        if not (a == a[..., :1, :]).all():
            raise ValueError("cardinality requires identical rows")
        # For size t, choose the t smallest costs. Marginal costs increase
        # monotonically, so no cumulative-score subtraction is necessary.
        w, order = p["linear"].sort(descending=maximize)
        norm = a[..., 0, :].square().sum(-1, keepdim=True)
        marginal = w + norm * torch.arange(shape[-1])
        if maximize:
            scores = torch.nn.functional.pad(marginal.cumsum(-1), (1, 0))
            take = torch.arange(shape[-1]) < scores.argmax(-1, keepdim=True)
        else:
            take = marginal < 0
        x = torch.zeros_like(w).scatter(-1, order, take.double()).unsqueeze(-2)
        backend = "torch"
    elif method == "balance":
        if key != "V" or maximize:
            raise ValueError("balance requires FM minimization")
        target = dev
        if dev.type == "cuda":
            issue = _cuda_problem(dev, max(p[key].numel(), p["linear"].numel() * 64))
            if issue:
                if not auto and str(device) != "auto":
                    raise ValueError(issue)
                target = torch.device("cpu")
                reason += ", " + issue
        try:
            r = solve_low_rank_balance(
                p[key],
                p["linear"],
                seed=seed,
                device=target,
                warm_start=warm,
                guard="auto",
            )
            x = r.solutions.cpu()
            backend, actual = "torch", r.solver_metadata["device"]
            balance_info = {
                k: r.solver_metadata[k]
                for k in (
                    "guard",
                    "clustered_rows",
                    "compact_rows",
                    "field_ratio",
                    "replicas",
                )
            }
            if auto and find_spec("torchising._native"):
                fallback, source = _baseline(key, p, **options)
                x = torch.cat((x, fallback.cpu()), dim=-2)
                balance_info["alternative"] = source
        except (RuntimeError, ImportError, OSError, MemoryError, ValueError) as exc:
            if not auto:
                raise
            method, actual = "baseline", "cpu"
            balance_info = {}
            reason += f", balance failed ({type(exc).__name__})"
    elif method in ("elite", "stream", "active", "prefix"):
        if not (
            method == "elite"
            and key == "indices"
            or method == "stream"
            and key in ("Q", "J")
            and len(shape) == 1
            or (method == "active" or (method == "prefix" and not maximize))
            and key == "V"
        ):
            raise ValueError("strategy incompatible with objective")
        if (
            not auto
            and method == "stream"
            and (dev.type == "cpu" or _cuda_problem(dev, p[key].numel()))
        ):
            raise ValueError("stream needs available CUDA memory, SM80+ and Triton")
        try:
            if method == "elite":
                with SparseElite(**p, maximize=maximize) as graph:
                    x = torch.stack(
                        [
                            graph.step(seed + i).best_solution
                            for i in range(1 if budget == "short" else 3)
                        ]
                    )
                backend = "elite"
            elif method == "stream":
                model = DenseStream(
                    p[key],
                    h=p.get("linear"),
                    offset=p["offset"],
                    maximize=maximize,
                    low_latency=True,
                    device=dev,
                )
                x = torch.stack(
                    [
                        r.best_solution
                        for r in model.run(
                            seed=seed, rounds=1 if budget == "short" else 3
                        )
                    ]
                )
                backend, actual = "triton", str(model.device)
            else:
                prefix = method == "prefix"
                target = (
                    "cpu"
                    if prefix
                    or (str(device) == "auto" and not torch.cuda.is_available())
                    else dev
                )
                r = solve_low_rank_active(
                    p[key],
                    p["linear"],
                    seed=seed,
                    device=target,
                    prefix=prefix,
                    memory_rows=2 if len(shape) == 2 and shape[0] > 2 else None,
                    dtype=torch.float64
                    if torch.device(target).type == "cpu"
                    else torch.float32,
                    rounds=64 if maximize and budget == "long" else None,
                    offset=p["offset"],
                    maximize=maximize,
                    sweeps=2 if budget == "short" else 4,
                )
                x, backend, actual = r.solutions, "hybrid", r.solver_metadata["device"]
        except (
            ImportError,
            OSError,
            MemoryError,
            RuntimeError,
            ValueError,
            AttributeError,
        ) as exc:
            if not auto:
                raise
            reason = f"{method} failed ({type(exc).__name__})"
            method = "baseline"
    elif method != "baseline":
        raise ValueError("unknown or incompatible strategy")
    if method == "baseline":
        try:
            x, backend = _baseline(key, p, **options)
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            if key != "indices" or not auto:
                raise
            reason += f", sparse CPU unavailable ({type(exc).__name__})"
            x = _greedy(p, **options)
            method, backend = "greedy", "numpy"
    if method == "prefix":
        # Include the best singleton and the empty assignment for skewed factors.
        one = torch.zeros_like(x).scatter_(
            -1, p["linear"].argmin(-1)[..., None, None], 1
        )
        x = torch.cat((x, one, torch.zeros_like(x)), dim=-2)
    x = _candidates(x).detach().cpu()
    if (
        x.ndim != len(shape) + 1
        or x.shape[:-2] != shape[:-1]
        or x.size(-1) != shape[-1]
    ):
        raise ValueError("candidate shape mismatch")
    if key == "V" and (
        method in ("active", "prefix", "baseline", "balance") or warm is not None
    ):
        extra = [torch.zeros_like(x[..., :1, :]), torch.ones_like(x[..., :1, :])]
        if warm is not None:
            extra.append(warm.cpu().unsqueeze(-2).to(x.dtype))
        x = torch.cat([x, *extra], dim=-2)
    supplement = None
    if (
        auto
        and method == "prefix"
        and budget == "short"
        and not maximize
        and shape[-1] >= 2048
        and (len(shape) == 1 or shape[0] <= 4)
        and p["V"].size(-1) <= 16
        and p["V"].numel() <= 2**20
        and find_spec("torchising._native")
        and not _extreme(p["V"], p["linear"])
    ):
        # A single longer trajectory can complement prefix cuts. Keep every
        # incumbent and compare per row, including mixed-geometry batches.
        try:
            trial = SimulatedAnnealing(
                device="cpu",
                backend="native",
                dtype=torch.float64,
                order="random",
                num_replicas=1,
                steps=8 * shape[-1],
                seed=seed,
            ).solve_low_rank(p["V"], p["linear"])
            if trial.solver_metadata.get("backend") == "native":
                supplement = trial.solutions
        except (
            RuntimeError,
            ValueError,
            ImportError,
            OSError,
            MemoryError,
            AttributeError,
        ) as exc:
            reason += f", supplemental native failed ({type(exc).__name__})"
    if supplement is not None:
        try:
            pool = torch.cat((x, supplement), dim=-2)
            rank = rerank_candidates(pool, maximize=False, _best_only=False, **original)
        except (ValueError, RuntimeError, MemoryError) as exc:
            reason += f", supplemental verification failed ({type(exc).__name__})"
            supplement = None
        else:
            x = pool
            reason += ", native 8N comparison"
    if supplement is None:
        rank = rerank_candidates(x, maximize=maximize, _best_only=maximize, **original)
    audit = dict(
        strategy=method,
        backend=backend,
        reason=reason,
        device=actual,
        objective=key,
        shape=list(shape),
        verification="cpu-fp64",
        candidates=x.size(-2),
        **options,
    )
    if supplement is not None:
        audit["alternative"] = "native"
        audit["alternative_steps"] = 8 * shape[-1]
        audit["alternative_selected"] = (
            rank.indices[..., 0] == x.size(-2) - 1
        ).tolist()
    audit.update(balance_info)
    if method in ("active", "prefix"):
        audit["memory_rows"] = r.solver_metadata.get("memory_rows")
        audit["rounds"] = r.solver_metadata["rounds"]
    return Answer(
        rank.best_solution.clone(),
        rank.best_energy.clone(),
        audit,
        perf_counter() - start,
    )
