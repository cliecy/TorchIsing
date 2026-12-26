"""Single-thread CPU elite search with a reusable immutable graph."""

import ctypes as C
from functools import cache
from operator import index
from threading import Lock
from time import perf_counter
from weakref import finalize

import numpy as np
import torch

from . import Result
from .verification import _check_integers
from ._sparse_score import needs_snapshot, selected_sum, sensitive


@cache
def _lib():
    from . import _breakout

    lib = C.CDLL(_breakout.__file__)
    lib.elite_new.argtypes = [C.c_int] * 2 + [C.c_void_p] * 5
    lib.elite_run.argtypes = [C.c_void_p, C.c_uint64, C.c_int, C.c_int] + [
        C.c_void_p
    ] * 3
    lib.elite_delete.argtypes = [C.c_void_p]
    lib.elite_delete.restype = None
    return lib


class SparseElite:
    """Prepared graph with up to four retained solutions. Create anew for independent trials.

    step() adds one proposal and returns the best assignment across this
    object's lifetime. No implicit caching across objects. Costs of graph
    preparation are exposed separately as preparation_time (seconds).
    """

    def __init__(self, indices, values, *, linear, maximize=False, offset=0.0):
        start = perf_counter()

        def coeff(a):
            if np.iscomplexobj(a):
                raise ValueError("expected real coefficients")
            a = np.asarray(a, dtype=np.float64, order="C").copy()
            if a.ndim != 1 or not np.isfinite(a).all():
                raise ValueError("invalid coefficients")
            return a

        for t in (linear, values, offset):
            _check_integers(t)
        b, w = coeff(linear), coeff(values)
        n, m = len(b), len(w)
        self._offset = float(offset)
        if (
            not 0 < n < 2**30
            or m >= 2**30
            or not np.isfinite(self._offset)
            or np.abs(b).sum() + np.abs(w).sum() + abs(self._offset) > 1e300
        ):
            raise ValueError("invalid size or magnitude")

        def endpoint(a):
            a = np.asarray(a).copy()
            if a.shape != (m,) or (
                m and (a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= n)
            ):
                raise ValueError("invalid endpoints")
            return np.array(a, dtype=np.int32, order="C", copy=True)

        i, j = map(endpoint, indices)
        if (i == j).any():
            raise ValueError("diagonal entries belong in linear")
        self._mass = needs_snapshot(b, w)
        self._terms = (i, j, w, b) if self._mass else None
        self._sign = 1 if maximize else -1
        if not maximize:
            w *= -1
            b *= -1
        self._n = n
        self._lock = Lock()
        self._ptr = C.c_void_p()
        lib = _lib()
        rc = lib.elite_new(
            n, m, *(a.ctypes.data for a in (i, j, w, b)), C.byref(self._ptr)
        )
        if rc == 1:
            raise ValueError("duplicate edge")
        if rc:
            raise MemoryError("elite graph allocation failed")
        self._release = finalize(self, lib.elite_delete, self._ptr)
        self._sweeps = 240 if n <= 512 else (1400 if m > 3 * n and n <= 5000 else 1000)
        self.preparation_time = perf_counter() - start

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __copy__(self):
        raise TypeError("create another graph for independent state")

    def close(self):
        with self._lock:
            self._release()

    def step(self, seed, *, sweeps=None, mode="elite"):
        """Sample a fresh start, merge components, or alternate with focused search.

        restart skips recombination. merge crosses each fresh start with the
        pool. elite also reheats disputed and low-field sites on selected
        calls. sweeps is the full-pass count, halved in a focused call.
        """
        start = perf_counter()
        seed = index(seed)
        rounds = self._sweeps if sweeps is None else index(sweeps)
        if not 0 < rounds < 2**30:
            raise ValueError("invalid sweep count")
        mode_id = ("restart", "merge", "elite").index(mode)
        bits = np.empty(self._n, np.uint8)
        stats = np.zeros(4, np.int64)
        y = C.c_double()
        with self._lock:
            if not self._release.alive:
                raise RuntimeError("closed graph")
            if _lib().elite_run(
                self._ptr,
                seed,
                rounds,
                mode_id,
                bits.ctypes.data,
                stats.ctypes.data,
                C.byref(y),
            ):
                self._release()
                raise MemoryError("elite step failed")
        x = torch.from_numpy(bits[None])
        raw = self._sign * y.value
        value = raw + self._offset
        if sensitive(self._mass, raw, self._offset):
            value = self._sign * selected_sum(
                *self._terms, bits, self._sign * self._offset
            )
        e = torch.tensor([value], dtype=torch.float64)
        flips, visits, merges, size = map(int, stats)
        return Result(
            x[0],
            e[0],
            x,
            e,
            perf_counter() - start,
            0.0,
            flips,
            visits,
            seed,
            {
                "backend": "elite",
                "device": "cpu",
                "mode": mode,
                "merges": merges,
                "pool": size,
                "sweeps": rounds,
                "maximize": self._sign == 1,
            },
        )
