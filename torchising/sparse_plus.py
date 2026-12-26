"""Opt-in anytime sparse portfolio with incumbent-preserving steps."""

import ctypes as C
from functools import cache
from math import fsum
from itertools import chain
from operator import index
from threading import Lock
from time import perf_counter

import numpy as np
import torch

from . import Result
from .sparse import solve_sparse, kernel
from .verification import _check_integers
from ._sparse_score import sensitive
from .sparse_elite import SparseElite, _lib


@cache
def _kernel():
    fn = _lib().elite_forest
    fn.argtypes = [
        C.c_void_p,
        C.c_int,
        C.c_uint64,
        C.c_int,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
    ]
    return fn


def _forest(graph, x, seed, passes, selected=None):
    # Test-only selected masks are overwritten with actual induced forests.
    n = graph._n
    if (
        x.dtype != np.uint8
        or x.shape != (n,)
        or not x.flags.c_contiguous
        or not x.flags.writeable
        or (x > 1).any()
    ):
        raise ValueError("invalid bits")
    if selected is not None and (
        selected.shape != (n,)
        or selected.dtype != np.uint8
        or not selected.flags.c_contiguous
        or not selected.flags.writeable
    ):
        raise ValueError("invalid mask")
    stats = np.zeros(2, np.int64)
    with graph._lock:
        if not graph._release.alive:
            raise RuntimeError("closed graph")
        if _kernel()(
            graph._ptr,
            n,
            seed,
            passes,
            x.ctypes.data,
            None if selected is None else selected.ctypes.data,
            stats.ctypes.data,
        ):
            raise MemoryError("forest pass failed")
    return tuple(map(int, stats))


class SparsePlus:
    """Prepare once and call step(seed) repeatedly until the caller's deadline.

    Each call returns a snapshot of the best verified binary assignment.
    The first call uses a short start. Subsequent calls cycle between elite
    exploration and conditional optimization on stalls. Local exactness
    never certifies global optimality. Create fresh objects for independent runs.
    """

    def __init__(
        self,
        indices,
        values,
        *,
        linear,
        maximize=False,
        offset=0.0,
        forest=True,
        hybrid=True,
        quick=True,
    ):
        start = perf_counter()
        if any(type(flag) is not bool for flag in (maximize, forest, hybrid, quick)):
            raise ValueError("expected boolean options")
        for t in (linear, values, offset):
            _check_integers(t)
        if np.ndim(offset) or np.iscomplexobj(offset):
            raise ValueError("expected a real scalar offset")
        try:
            _kernel()
            if hybrid:
                kernel()
        except (ImportError, AttributeError, OSError) as exc:
            raise RuntimeError("rebuild SparsePlus with a C++ compiler") from exc
        i, j = (np.asarray(a).copy() for a in indices)
        b, v = np.asarray(linear).copy(), np.asarray(values).copy()
        self._graph = SparseElite((i, j), v, linear=b, maximize=maximize, offset=offset)
        self._i, self._j = i.astype(np.int32), j.astype(np.int32)
        self._b, self._v = b.astype(float), v.astype(float)
        self._offset = float(offset)
        self._mass = float(np.abs(self._b).sum() + np.abs(self._v).sum())
        self._maximize = bool(maximize)
        self._lock = Lock()
        self._best = None
        self._score = -np.inf
        self._stall = self._steps = 0
        self._forest = forest
        self._hybrid = hybrid
        self._quick = quick
        self.preparation_time = perf_counter() - start

    def __copy__(self):
        raise TypeError("create a new portfolio for independent state")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            self._graph.close()

    def _sum(self, x, offset=0.0):
        return fsum(
            chain(
                (offset,),
                self._b[x.astype(bool)],
                self._v[(x[self._i] & x[self._j]).astype(bool)],
            )
        )

    def _consider(self, x):
        value = float(self._b @ x + self._v @ (x[self._i] * x[self._j]))
        signed = value if self._maximize else -value
        # Revisit close comparisons and severe cancellation using selected terms.
        if self._best is not None and np.array_equal(x, self._best):
            return
        radius = self._mass * np.finfo(float).eps * (len(self._b) + len(self._v) + 2)
        if abs(signed) <= radius * 1024 or abs(signed - self._score) <= 2 * radius:
            sign = 1 if self._maximize else -1
            signed = sign * self._sum(x)
            if self._best is not None:
                self._score = sign * self._sum(self._best)
        improved_tie = False
        if signed == self._score and self._graph._mass:
            # Sum only changed terms so a large shared subtotal drops out.
            old = self._best
            delta = fsum(
                chain(
                    self._b * (x.astype(float) - old),
                    self._v
                    * (
                        (x[self._i] * x[self._j]).astype(float)
                        - old[self._i] * old[self._j]
                    ),
                )
            )
            improved_tie = delta > 0 if self._maximize else delta < 0
        if signed > self._score or improved_tie:
            self._best = x.copy()
            self._score = signed

    def step(self, seed):
        return self.run(seed, rounds=1)

    def run(self, seed=0, *, rounds=1):
        """Advance by a positive number of steps using consecutive seeds modulo 2**63."""
        if isinstance(seed, (bool, np.bool_)) or isinstance(rounds, (bool, np.bool_)):
            raise ValueError("invalid seed or round count")
        seed, rounds = index(seed), index(rounds)
        if seed < 0 or not 1 <= rounds < 2**30 or seed >= 2**63:
            raise ValueError("invalid seed or round count")
        with self._lock:
            start = perf_counter()
            accepted = attempted = sites = flips = 0
            routes = {}
            for i in range(rounds):
                out = self._step((seed + i) % 2**63)
                accepted += out.accepted_moves
                attempted += out.attempted_moves
                meta = out.solver_metadata
                sites += meta["forest_sites"]
                flips += meta["forest_flips"]
                route = meta["route"]
                routes[route] = routes.get(route, 0) + 1
            meta.update(
                rounds=rounds,
                steps=self._steps,
                routes=routes,
                forest_sites=sites,
                forest_flips=flips,
                verification="cpu-fp64",
                incumbent_seed=self._incumbent_seed,
            )
            out.random_seed = seed
            out.accepted_moves = accepted
            out.attempted_moves = attempted
            out.runtime = perf_counter() - start
            return out

    def _step(self, seed):
        start = perf_counter()
        if not self._graph._release.alive:
            raise RuntimeError("closed graph")
        n, m = len(self._b), len(self._v)
        stale = self._stall
        incumbent = self._best
        nominal = self._graph._sweeps
        # Bound the quadratic small-graph tabu scan against one elite pass.
        use_hybrid = (
            self._hybrid
            and stale >= 2
            and stale % 4 == 2
            and n * n + 2 * m <= 3 * n * nominal
            and n <= 512
        )
        if use_hybrid:
            route = "hybrid"
            r = solve_sparse(
                (self._i, self._j),
                self._v,
                linear=self._b,
                maximize=self._maximize,
                num_replicas=1,
                sweeps=min(nominal, 320),
                mode="hybrid",
                seed=seed,
            )
        else:
            quick = self._steps == 0 and self._quick
            route = "quick" if quick else "elite"
            sweeps = max(64, nominal * 2 // 3) if quick else nominal
            r = self._graph.step(
                seed,
                sweeps=sweeps,
                mode="merge" if stale and stale % 5 == 0 else "elite",
            )
        self._consider(r.best_solution.numpy())
        selected = flips = 0
        if (
            self._forest
            and self._steps
            and self._best is incumbent
            and (stale & (stale + 1)) == 0
        ):
            x = self._best.copy()
            selected, flips = _forest(self._graph, x, seed, min(5, 2 + stale))
            self._consider(x)
        if self._best is not incumbent:
            self._incumbent_seed = seed
        self._stall = 0 if self._best is not incumbent else stale + 1
        self._steps += 1
        x = torch.from_numpy(self._best.copy()[None])
        raw = self._score if self._maximize else -self._score
        value = self._offset + raw
        if sensitive(self._graph._mass, raw, self._offset):
            value = self._sum(self._best, self._offset)
        e = torch.tensor([value], dtype=torch.float64)
        return Result(
            x[0],
            e[0],
            x,
            e,
            perf_counter() - start,
            0.0,
            r.accepted_moves + flips,
            r.attempted_moves + selected,
            seed,
            {
                "backend": "sparse_plus",
                "device": "cpu",
                "route": route,
                "stall": self._stall,
                "forest_sites": selected,
                "forest_flips": flips,
                "maximize": self._maximize,
            },
        )
