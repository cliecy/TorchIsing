"""Sparse CPU search on unique, single-count binary interactions."""

from ctypes import CDLL, c_int, c_uint64, c_void_p
from functools import cache
from time import perf_counter
from operator import index
import numpy as np
import torch
from . import Result
from ._sparse_score import corrected
from .verification import _check_integers


@cache
def kernel():
    try:
        from . import _native
    except ImportError as exc:
        raise RuntimeError(
            "Reinstall with a C compiler for sparse CPU support"
        ) from exc
    fn = CDLL(_native.__file__).sparse_sa
    fn.argtypes = [c_int] * 6 + [c_uint64] + [c_void_p] * 7
    fn.restype = c_int
    return fn


def solve_sparse(
    indices,
    values,
    *,
    linear,
    maximize=False,
    offset=0.0,
    num_replicas=8,
    sweeps=None,
    seed=0,
    mode=None,
    device="cpu",
):
    """Minimize or maximize linear @ x + sum(values[p] * x[i[p]] * x[j[p]]) + offset.

    Every undirected edge must appear once, so (i, j) and (j, i) may not both be
    present. All modes raise ValueError for repeated edges. Sum repeated values
    first, as shown in docs/algorithms.md. Put diagonal terms in ``linear``.

    ``best_energy`` is proven optimal only when
    ``solver_metadata["parity_certificate"]`` is True. ``colored`` anneals and
    scores in FP32. The other modes use FP64.
    """
    start = perf_counter()
    dev = torch.device(device)
    if mode is None:
        mode = "hybrid" if dev.type == "cpu" else "colored"
    if sweeps is None:
        sweeps = 160 if mode == "hybrid" else 80
    if dev.type not in ("cpu", "mps", "cuda") or (
        mode != "colored" and dev.type != "cpu"
    ):
        raise ValueError("Only colored mode supports CUDA and MPS")
    r, t, seed = map(index, (num_replicas, sweeps, seed))
    if (
        min(r, t) < 1
        or max(r, t) >= 2**31
        or mode not in ("single", "pairs", "shuffle", "hybrid", "colored")
    ):
        raise ValueError(
            "expected positive replicas and sweeps and mode single, pairs, shuffle, hybrid or colored"
        )
    for a in (linear, values, offset):
        _check_integers(a)
    if not np.isfinite(float(offset)):
        raise ValueError("nonfinite offset")
    b = np.require(linear, dtype=np.float64, requirements=["C", "A"])
    v = np.require(values, dtype=np.float64, requirements=["C", "A"])
    if (
        b.ndim != 1
        or not b.size
        or v.ndim != 1
        or not np.isfinite(b).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("expected finite linear and interaction vectors")
    n, m = len(b), len(v)
    if n >= 2**31 or m >= 2**30:
        raise ValueError("index range exceeded")
    ii, jj = indices

    def endpoint(raw):
        a = np.asarray(raw)
        if a.shape != (m,) or (
            m and (a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= n)
        ):
            raise ValueError("invalid edge indices")
        return np.require(a, dtype=np.int32, requirements=["C", "A", "O"]).copy()

    i, j = endpoint(ii), endpoint(jj)
    if np.any(i == j):
        raise ValueError("put diagonal terms in linear")
    keys = np.minimum(i, j).astype(np.int64) * n + np.maximum(i, j)
    if len(np.unique(keys)) != m:
        raise ValueError("repeated undirected edges: sum the values of (i,j) and (j,i)")
    if mode == "colored":
        from .colored import colored

        return colored(i, j, v, b, r, t, seed, maximize, offset, start, dev)
    x = np.empty((r, n), dtype=np.uint8)
    e = np.empty(r, dtype=np.float64)
    stats = np.zeros(4, dtype=np.int64)
    fn = kernel()
    prep = perf_counter() - start
    if fn(
        n,
        m,
        r,
        t,
        1 if maximize else -1,
        ("single", "pairs", "shuffle", "hybrid").index(mode),
        seed,
        *(a.ctypes.data for a in (i, j, v, b, x, e, stats)),
    ):
        raise MemoryError("could not allocate CSR workspace")
    e = corrected(i, j, v, b, x, e, 0.0)
    order = np.argsort(-e if maximize else e)
    totals = corrected(i, j, v, b, x, e, float(offset)) if offset else e
    if offset and len(order) > 1 and (np.diff(e[order]) == 0).any():
        order = np.lexsort((-totals, -e) if maximize else (totals, e))
    sol = torch.from_numpy(x[order])
    scores = torch.from_numpy(totals[order])
    trials = (min(t, 4) - 1) * m * r if mode != "single" else 0
    if stats[2]:
        trials = 0
    return Result(
        sol[0],
        scores[0],
        sol,
        scores,
        perf_counter() - start,
        prep,
        int(stats[0] + stats[1] + stats[3]),
        0 if stats[2] else int(r * n * t + trials + n * stats[3]),
        seed,
        dict(
            device="cpu",
            backend="sparse",
            mode=mode,
            parity_certificate=bool(stats[2]),
            tabu_moves=int(stats[3]),
            pair_trials=trials,
            pair_moves=int(stats[1]),
            maximize=maximize,
        ),
    )
