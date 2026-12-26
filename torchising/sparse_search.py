"""Opt-in CPU breakout search for binary objectives."""

from ctypes import CDLL, c_double, c_int, c_uint64, c_void_p
from functools import cache
from operator import index
from time import perf_counter

import numpy as np
import torch

from . import Result


@cache
def _kernel():
    from . import _breakout

    fn = CDLL(_breakout.__file__).breakout
    fn.argtypes = [c_int] * 6 + [c_uint64, c_double] + [c_void_p] * 7
    fn.restype = c_int
    return fn


def solve_sparse_search(
    indices,
    values,
    *,
    linear,
    maximize=False,
    offset=0.0,
    seed=0,
    initial=None,
    moves=None,
    warm_sweeps=400,
    linear_cooling=False,
    tenure=None,
    perturb="reactive",
    restarts=True,
    relink=True,
    clusters=True,
    buckets=True,
    time_limit=None,
    trace=False,
):
    """Optimize offset + linear @ x + sum(values * x[i] * x[j]) on CPU.

    Unique undirected edges only. Returns a single incumbent in Result.
    moves counts post-thermal flips. A supplied binary initial state is scored
    before heating. Set warm_sweeps=0 for refinement alone.
    time_limit (seconds) is a soft wall cap, checked
    between blocks of moves. trace stores initial bits and (index, signed
    improvement, signed pre-flip objective without offset) for debugging.
    """
    start = perf_counter()

    def vector(a):
        if np.iscomplexobj(a):
            raise ValueError("real coefficients required")
        a = np.array(a, dtype=np.float64, order="C", copy=True)
        if a.ndim != 1 or not np.isfinite(a).all():
            raise ValueError("expected finite vectors")
        return a

    b, w = vector(linear), vector(values)
    n, m = len(b), len(w)
    offset = float(offset)
    if (
        not 0 < n < 2**30
        or m >= 2**30
        or not np.isfinite(offset)
        or abs(offset) + np.abs(b).sum() + np.abs(w).sum() > 1e305
    ):
        raise ValueError("invalid size or coefficient range")

    def endpoint(a):
        a = np.asarray(a).copy()
        if a.shape != (m,) or (
            m and (a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= n)
        ):
            raise ValueError("invalid indices")
        return np.array(a, dtype=np.int32, order="C", copy=True)

    i, j = map(endpoint, indices)
    keys = np.minimum(i, j).astype(np.int64) * n + np.maximum(i, j)
    if (i == j).any() or len(np.unique(keys)) != m:
        raise ValueError("diagonal or duplicate edge")
    moves = 3 * n if moves is None else index(moves)
    tenure = min(n - 1, max(4, int(n**0.5))) if tenure is None else index(tenure)
    seed = index(seed)
    if (
        not 0 < moves < 2**30
        or not 0 <= tenure < n
        or perturb not in ("reactive", "fixed", "off")
    ):
        raise ValueError("invalid search settings")
    if time_limit is not None and not (0 < float(time_limit) < np.inf):
        raise ValueError("invalid time limit")
    flags = (
        int(perturb == "reactive")
        + 2 * bool(restarts)
        + 4 * bool(relink)
        + 8 * (not buckets)
        + 16 * (perturb == "off")
        + 32 * bool(clusters)
        + 64 * bool(linear_cooling)
    )
    bits = np.empty(n, np.uint8)
    if initial is not None:
        x0 = vector(initial)
        if x0.shape != (n,) or not ((x0 == 0) | (x0 == 1)).all():
            raise ValueError("invalid initial assignment")
        bits[:] = x0
        flags += 128
    warm_sweeps = index(warm_sweeps)
    if not 0 <= warm_sweeps or n * warm_sweeps >= 2**30:
        raise ValueError("invalid warm sweeps")
    stats = np.zeros(8, np.int64)
    log = np.empty(n + 3 * (moves + n * warm_sweeps)) if trace else None
    if not maximize:
        w *= -1
        b *= -1
    fn = _kernel()
    prep = perf_counter() - start
    seconds = 0 if time_limit is None else max(1e-12, float(time_limit) - prep)
    rc = fn(
        n,
        m,
        moves,
        tenure,
        flags,
        warm_sweeps,
        seed,
        seconds,
        *(a.ctypes.data for a in (i, j, w, b, bits, stats)),
        log.ctypes.data if trace else None,
    )
    if rc:
        raise MemoryError("native search failed")
    count = int(stats[0])
    meta = dict(
        zip(
            (
                "moves",
                "buckets",
                "restarts",
                "path_moves",
                "kicks",
                "thermal_trials",
                "thermal_flips",
                "clusters",
            ),
            map(int, stats),
        )
    )
    meta.update(device="cpu", backend="breakout", maximize=maximize, tenure=tenure)
    if trace:
        meta.update(
            initial=log[:n],
            trace=log[n : n + 3 * (count + int(stats[6]))].reshape(-1, 3),
        )
    score = float(bits @ b + w @ (bits[i] * bits[j]))
    e = torch.tensor([offset + (score if maximize else -score)], dtype=torch.float64)
    x = torch.from_numpy(bits[None])
    return Result(
        x[0],
        e[0],
        x,
        e,
        perf_counter() - start,
        prep,
        count + int(stats[6]),
        count + int(stats[5]),
        seed,
        meta,
    )


def solve_sparse_guarded(
    indices, values, *, linear, time_limit, maximize=False, offset=0.0, seed=0
):
    """One budget-aware CPU call. time_limit is a soft goal in seconds.

    Keep the original hybrid as the first stage on lattice-like and large
    inputs. Use its elapsed time to gate a short incumbent refinement.
    The entire call must return before an external deadline to count.
    """
    from .sparse import solve_sparse

    start = perf_counter()
    seconds = float(time_limit)
    if (
        not np.isfinite(float(offset))
        or np.iscomplexobj(linear)
        or np.iscomplexobj(values)
    ):
        raise ValueError("expected real coefficients and finite offset")
    if not 0 < seconds < np.inf:
        raise ValueError("invalid time limit")
    n, m = len(linear), len(values)
    indices = tuple(indices)
    common = {"linear": linear, "maximize": maximize, "seed": seed, "offset": offset}
    work = n + m
    sparse = 3 * n < m <= 24 * n
    if n <= 1024 and sparse:
        first = solve_sparse_search(indices, values, **common, time_limit=0.8 * seconds)
        first.solver_metadata.update(policy="search", refined=False)
        first.runtime = perf_counter() - start
        return first
    reads, sweeps = (8, 40) if work <= 1000 else (1, 1000 if work <= 40000 else 2560)
    # Bound the initial work using a conservative cost per vertex visit.
    estimate = 6e-9 * n + 0.55e-9 * m
    if n > 0 and estimate * reads * sweeps > 0.8 * seconds:
        reads = 1
        sweeps = max(8, min(sweeps, int(0.75 * seconds / estimate)))
    first = solve_sparse(
        indices, values, **common, num_replicas=reads, sweeps=sweeps, mode="hybrid"
    )
    elapsed = perf_counter() - start
    reserve = 0.1 * seconds
    remaining = seconds - elapsed - reserve
    first.solver_metadata.update(
        policy="hybrid",
        reads=reads,
        sweeps=sweeps,
        stage_seconds=elapsed,
        refined=False,
    )
    # Allow 1/8 of observed per-read cost for a sparse local pass, including
    # another validation and CSR build. Dense scans can cost much more.
    projected = first.preprocessing_time + elapsed / (reads * 8)
    if (
        m <= 32 * n
        and remaining > projected
        and not first.solver_metadata["parity_certificate"]
    ):
        refine = solve_sparse_search(
            indices,
            values,
            **common,
            initial=first.best_solution.numpy(),
            warm_sweeps=0,
            moves=max(8, n // 2),
            time_limit=remaining,
            clusters=False,
            relink=False,
            restarts=False,
            perturb="off",
        )
        delta = refine.best_energy.item() - first.best_energy.item()
        if (delta if maximize else -delta) > 0:
            first.solutions[0].copy_(refine.best_solution)
            first.energies[0].copy_(refine.best_energy)
        first.accepted_moves += refine.accepted_moves
        first.attempted_moves += refine.attempted_moves
        first.preprocessing_time += refine.preprocessing_time
        first.solver_metadata.update(
            refined=True, refine_moves=refine.accepted_moves, refine_delta=delta
        )
    first.runtime = perf_counter() - start
    return first
