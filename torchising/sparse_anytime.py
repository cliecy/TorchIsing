"""Opt-in single-thread sparse search with a bounded opening and persistent elite."""

import ctypes as C
from functools import cache
from itertools import chain
from math import fsum
from operator import index
from threading import Lock
from time import perf_counter

import numpy as np
import torch

from . import Result
from .sparse_plus import SparsePlus
from .verification import _check_integers


@cache
def _opening():
    from . import _opening as native

    fn = C.CDLL(native.__file__).sparse_open
    fn.argtypes = [C.c_int] * 2 + [C.c_void_p] * 4 + [C.c_int, C.c_void_p]
    fn.restype = C.c_int
    return fn


def _compact(i, j, w):
    # Only used after the native CSR validator identifies parallel edges.
    terms = {}
    for a, z, c in zip(i, j, w):
        terms.setdefault((min(a, z), max(a, z)), []).append(c)
    u, v = zip(*terms)
    return (u, v), [fsum(t) for t in terms.values()]


class _Continuation(SparsePlus):
    def _consider(self, x):
        i, j, w, b = self.original
        if self.exact_int:
            super()._consider(x)
            return
        if self._best is not None:
            old = self._best
            dx = x.astype(float) - old
            changed = (x[i] * x[j]).astype(float) - old[i] * old[j]
            delta = fsum(chain(b * dx, w * changed))
            if (delta if self._maximize else -delta) <= 0:
                return
        self._best = x.copy()
        self._score = (1 if self._maximize else -1) * self._sum(x)


class SparseAnytime:
    """Prepare once, then step(seed) until the caller stops. No hard deadline."""

    def __init__(self, indices, values, *, linear, maximize=False, offset=0.0):
        start = perf_counter()
        if type(maximize) is not bool or np.ndim(offset) or np.iscomplexobj(offset):
            raise ValueError("expected boolean direction and scalar offset")
        for a in (linear, values, offset):
            _check_integers(a)
            if np.iscomplexobj(a):
                raise ValueError("real coefficients required")
        b, w = [
            np.array(a, dtype=np.float64, order="C", copy=True)
            for a in (linear, values)
        ]
        if b.ndim != 1 or w.ndim != 1 or len(b) > 200000 or len(w) > 1000000:
            raise ValueError("invalid sparse size")
        n, m = len(b), len(w)

        def endpoint(raw):
            a = np.asarray(raw)
            if a.shape != (m,) or (
                m and (a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= n)
            ):
                raise ValueError("invalid indices")
            return np.array(a, dtype=np.int32, order="C", copy=True)

        u, v = indices
        i, j = endpoint(u), endpoint(v)
        self._off = float(offset)
        mass = float(np.abs(w).sum() + np.abs(b).sum())
        if not mass + abs(self._off) <= 1e300 or (i == j).any():
            raise ValueError("invalid magnitude or diagonal edge")
        self._data = i, j, w, b
        self._sign = 1 if maximize else -1
        self._integer = (
            mass <= 2**52 and (b == np.trunc(b)).all() and (w == np.trunc(w)).all()
        )
        self._lock = Lock()
        self._closed = False
        self._plus = None
        self._best = None
        self._steps = 0
        self._defer = m >= 100000
        self._quota = 900000
        self.preparation_time = perf_counter() - start

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __copy__(self):
        raise TypeError("create a new search")

    def close(self):
        with self._lock:
            if self._plus is not None:
                self._plus.close()
            self._closed = True

    def _prepare(self):
        i, j, w, b = self._data
        opts = {
            "linear": b,
            "maximize": self._sign > 0,
            "offset": self._off,
            "quick": False,
        }
        try:
            p = _Continuation((i, j), w, **opts)
        except ValueError as exc:
            if str(exc) != "duplicate edge":
                raise
            p = _Continuation(*_compact(i, j, w), **opts)
        p.original = self._data
        p.exact_int = self._integer
        if self._best is not None:
            p._consider(self._best)
            p._incumbent_seed = self._seed
        self._plus = p

    def step(self, seed):
        if isinstance(seed, (bool, np.bool_)) or not 0 <= index(seed) < 2**63:
            raise ValueError("invalid seed")
        seed = index(seed)
        with self._lock:
            if self._closed:
                raise RuntimeError("closed search")
            start = perf_counter()
            i, j, w, b = self._data
            n, m = len(b), len(w)
            prep = accepted = attempted = 0
            meta = {}
            if not m:
                if self._best is None:
                    self._best = (self._sign * b > 0).astype(np.uint8)
                    self._seed = seed
                route = "linear"
            elif self._steps == 0 and self._defer:
                x = np.empty(n, np.uint8)
                rc = _opening()(
                    n,
                    m,
                    *(a.ctypes.data for a in self._data),
                    self._sign,
                    x.ctypes.data,
                )
                if rc:
                    raise RuntimeError("opening failed")
                self._best = x
                self._seed = seed
                route = "conditional"
            else:
                if self._plus is None:
                    self._prepare()
                    prep = perf_counter() - start
                p = self._plus
                nominal = p._graph._sweeps
                if not self._steps:
                    p._graph._sweeps = max(
                        1, min(nominal * 2 // 3, self._quota // (n + m // 5))
                    )
                elif self._steps == 1:
                    p._graph._sweeps = max(
                        1, min(nominal * 2 // 3, 4400000 // (n + m // 32))
                    )
                try:
                    r = p.step(seed)
                    meta = r.solver_metadata.copy()
                    meta["sweep_limit"] = p._graph._sweeps
                finally:
                    p._graph._sweeps = nominal
                self._best = p._best
                self._seed = p._incumbent_seed
                accepted, attempted = r.accepted_moves, r.attempted_moves
                route = meta["route"] if self._steps else "opening"
            self._steps += 1
            x = self._best
            if self._integer:
                y = self._off + float(b @ x + w @ (x[i] * x[j]))
            else:
                y = fsum(
                    chain(
                        (self._off,), b[x.astype(bool)], w[(x[i] & x[j]).astype(bool)]
                    )
                )
            bits = torch.from_numpy(x.copy()[None])
            e = torch.tensor([y], dtype=torch.float64)
            meta.update(
                backend="sparse_anytime",
                device="cpu",
                maximize=self._sign > 0,
                route=route,
                steps=self._steps,
                incumbent_seed=self._seed,
            )
            meta.pop("routes", None)
            return Result(
                bits[0],
                e[0],
                bits,
                e,
                perf_counter() - start,
                prep,
                accepted,
                attempted,
                seed,
                meta,
            )
