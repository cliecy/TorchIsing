"""Opt-in bounded-width binary optimization for small integers on CPU."""

import ctypes as C
from functools import cache
from operator import index
from threading import Lock
from time import perf_counter
from weakref import finalize

import numpy as np
import torch

from . import Result


@cache
def _lib():
    try:
        from . import _structure
    except ImportError as exc:
        raise RuntimeError("rebuild SparseStructure with a C++ compiler") from exc

    lib = C.CDLL(_structure.__file__)
    p = C.c_void_p
    lib.structure_new.argtypes = [C.c_int] * 2 + [p] * 5
    lib.structure_run.argtypes = [p, C.c_uint64] + [C.c_int] * 3 + [p] * 3
    lib.structure_free.argtypes = [p]
    lib.structure_free.restype = None
    return lib


def _inputs(indices, values, linear, maximize, offset):
    cap = 2**48

    def coeff(a, limit):
        if getattr(a, "ndim", 1) != 1 or len(a) > limit:
            raise ValueError("input too large")
        a = np.array(a, copy=True)
        if (
            a.ndim != 1
            or a.dtype.kind not in "iuf"
            or (a.size and not (a.min() >= -cap and a.max() <= cap))
        ):
            raise ValueError("expected bounded real coefficients")
        y = np.array(a, dtype=np.int64, order="C", copy=True)
        if a.dtype.kind == "f" and not np.array_equal(a, y):
            raise ValueError("nonintegral coefficient")
        return y

    if not isinstance(maximize, (bool, np.bool_)):
        raise TypeError("maximize must be boolean")
    sign = 1 if maximize else -1
    b, w = coeff(linear, 200000), coeff(values, 1000000)
    off = int(coeff([offset], 1)[0])
    if (
        not len(b)
        or abs(off) + np.abs(b).sum(dtype=float) + np.abs(w).sum(dtype=float) > cap
    ):
        raise ValueError("empty graph or unsafe coefficient mass")

    def endpoint(a):
        if getattr(a, "ndim", 1) != 1 or len(a) != len(w):
            raise ValueError("endpoint length")
        a = np.array(a, copy=True)
        if a.shape != w.shape or (
            a.size and (a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= len(b))
        ):
            raise ValueError("invalid endpoint")
        return np.array(a, dtype=np.int32, order="C", copy=True)

    u, v = indices
    i, j = endpoint(u), endpoint(v)
    if sign < 0:
        b *= -1
        w *= -1
    return i, j, w, b, off, sign


def _score(i, j, w, b, x):
    return int(b @ x + w @ (x[i] * x[j]))


class SparseStructure:
    """Independent immutable coefficient snapshot and retained feasible incumbent."""

    def __init__(
        self,
        indices,
        values,
        *,
        linear,
        maximize=False,
        offset=0,
        width=None,
        sweeps=None,
        tabu=True,
    ):
        start = perf_counter()
        self._width = 10 if width is None else index(width)
        if not -1 <= self._width <= 14:
            raise ValueError("invalid width")
        self._tabu = int(bool(tabu))
        self._data = _inputs(indices, values, linear, maximize, offset)
        i, j, w, b, _off, _sign = self._data
        n, m = len(b), len(w)
        if width is None and n > 64 and m > 3 * n:
            self._width = -1
        cap = min(2048, 20000000 // (n + 2 * m))
        self._rounds = (
            min(cap, max(2, min(200, (630000 if n > 512 else 210000) // (n + m // 5))))
            if sweeps is None
            else index(sweeps)
        )
        self._ceiling = min(cap, 1000) if sweeps is None else self._rounds
        if not 1 <= self._rounds <= cap:
            raise ValueError("unsafe sweep count")
        self._bound = int(b.clip(min=0).sum() + w.clip(min=0).sum())
        self._best = 0
        self._bits = np.zeros(n, np.uint8)
        self._lock = Lock()
        self._ptr = C.c_void_p()
        lib = _lib()
        rc = lib.structure_new(
            n, m, *(a.ctypes.data for a in (i, j, w, b)), C.byref(self._ptr)
        )
        if rc == 1:
            raise ValueError("self-loop or duplicate unordered edge")
        if rc:
            raise MemoryError("graph allocation")
        self._release = finalize(self, lib.structure_free, self._ptr)
        self.preparation_time = perf_counter() - start

    def close(self):
        with self._lock:
            self._release()

    def __copy__(self):
        raise TypeError("create another graph")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def step(self, seed, *, time_limit=None):
        """Run one bounded proposal. time_limit in seconds is soft, not preemption."""
        start = perf_counter()
        seed = index(seed)
        if not 0 <= seed < 2**64:
            raise ValueError("invalid seed")
        if time_limit is not None and not 0 <= time_limit < float("inf"):
            raise ValueError("invalid time")
        deadline = float("inf") if time_limit is None else start + time_limit
        with self._lock:
            if not self._release.alive:
                raise RuntimeError("closed")
            i, j, w, b, off, sign = self._data
            stats = np.zeros(5, np.int64)
            order = np.empty(len(b), np.int32)
            x = np.empty(len(b), np.uint8)
            rc = 0
            rounds = self._rounds
            if perf_counter() < deadline:
                rc = _lib().structure_run(
                    self._ptr,
                    seed,
                    self._width,
                    self._rounds,
                    self._tabu,
                    order.ctypes.data,
                    x.ctypes.data,
                    stats.ctypes.data,
                )
                if rc < 0:
                    raise MemoryError("proposal failed")
                if x.max() > 1 or _score(i, j, w, b, x) != stats[0]:
                    raise ArithmeticError("invalid native result")
                if not rc:
                    self._width = -1
                    self._rounds = min(
                        self._ceiling,
                        max(rounds, min(4 * rounds, 200 if len(b) <= 512 else 1000)),
                    )
                if rc and stats[0] < self._best:
                    raise ArithmeticError("contradictory bound")
                if stats[0] > self._best or rc:
                    self._bits = x
                    self._best = int(stats[0])
            sol = torch.from_numpy(self._bits.copy()[None])
            score = off + sign * self._best
            e = torch.tensor([score], dtype=torch.float64)
            cert = order.tolist() if rc else None
            elapsed = perf_counter() - start
            late = start + elapsed >= deadline
            exact = bool(rc and not late)
            bounds = sorted([score, score if exact else off + sign * self._bound])
            return Result(
                sol[0],
                e[0],
                sol,
                e,
                elapsed,
                0.0,
                int(stats[3]),
                int(stats[4]),
                seed,
                {
                    "backend": "structure",
                    "device": "cpu",
                    "maximize": sign > 0,
                    "optimal": exact,
                    "timed_out": late,
                    "order": cert if exact else None,
                    "lower": bounds[0],
                    "upper": bounds[1],
                    "width": int(stats[1]),
                    "entries": int(stats[2]),
                    "sweeps": 0 if rc or not stats[4] else rounds,
                },
            )


def solve_sparse_structure(
    indices, values, *, linear, seed=0, time_limit=None, **options
):
    start = perf_counter()
    if time_limit is not None and not 0 <= time_limit < float("inf"):
        raise ValueError("invalid time")
    with SparseStructure(indices, values, linear=linear, **options) as p:
        r = p.step(
            seed,
            time_limit=None
            if time_limit is None
            else max(0.0, time_limit - (perf_counter() - start)),
        )
        r.preprocessing_time = p.preparation_time
        return r


def verify_structure(result, indices, values, *, linear, maximize=False, offset=0):
    """Replay the permutation with independent dense factors. Raise on any mismatch."""
    if len(linear) > 2048 or len(values) > 10 * len(linear):
        raise ValueError("certificate too large")
    i, j, w, b, off, sign = _inputs(indices, values, linear, maximize, offset)
    meta = result.solver_metadata
    if (
        meta["optimal"] is not True
        or meta["timed_out"] is not False
        or meta["maximize"] is not bool(maximize)
    ):
        raise ValueError("no proof")
    n = len(b)
    if (
        not isinstance(meta["order"], list)
        or len(meta["order"]) != n
        or any(type(a) is not int for a in meta["order"])
    ):
        raise ValueError("order size")
    order = list(map(index, meta["order"]))
    if sorted(order) != list(range(n)):
        raise ValueError("invalid permutation")
    rank = {v: t for t, v in enumerate(order)}
    buckets = [[] for _ in order]
    seen = set()
    for a, z, c in zip(i, j, w):
        pair = tuple(sorted((int(a), int(z)), key=rank.get))
        if a == z or pair in seen:
            raise ValueError("invalid edge")
        seen.add(pair)
        if c:
            buckets[pair[0]].append((pair, np.array([[0, 0], [0, c]], dtype=np.int64)))
    trace = []
    total = work = width = entries = 0
    for a in order:
        factors = buckets[a]
        scope = sorted({a}.union(*(f[0] for f in factors)), key=rank.get)
        d = len(scope) - 1
        if d > 14:
            raise ValueError("unsafe width")
        width = max(width, d)
        entries += 1 << d
        work += (1 << d) * (1 + sum(len(ids) for ids, _ in factors))
        if work > 4000000:
            raise ValueError("unsafe replay")
        table = np.zeros((2,) * (d + 1), np.int64)
        table[1] = b[a]
        for ids, arr in factors:
            table += arr.reshape(tuple(2 if v in ids else 1 for v in scope))
        trace.append((a, scope[1:], table[1] > table[0]))
        if d:
            buckets[scope[1]].append((scope[1:], table.max(axis=0)))
        else:
            total += int(table.max())
    if (meta["width"], meta["entries"]) != (width, entries):
        raise ValueError("inconsistent proof size")
    if (
        result.solutions.shape != (1, n)
        or result.energies.shape != (1,)
        or result.best_energy.ndim
        or not torch.equal(result.best_solution, result.solutions[0])
        or not torch.equal(result.best_energy, result.energies[0])
    ):
        raise ValueError("inconsistent result")
    x = result.best_solution.numpy()
    if x.shape != (n,) or not ((x == 0) | (x == 1)).all():
        raise ValueError("bad bits")
    for a, rest, take in reversed(trace):
        if x[a] != take[tuple(int(x[v]) for v in rest)]:
            raise ValueError("bad traceback")
    if not (
        _score(i, j, w, b, x) == total
        and off + sign * total
        == meta["upper"]
        == meta["lower"]
        == result.best_energy.item()
    ):
        raise ValueError("score mismatch")
    return off + sign * total
