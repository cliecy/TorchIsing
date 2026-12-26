"""Opt-in signed cut recombination. Build envelope.so beside this file."""

import ctypes as C
from functools import cache
from pathlib import Path
from threading import Lock

import numpy as np

from .search import Chain


@cache
def _flow():
    fn = C.CDLL(str(Path(__file__).resolve().with_name("envelope.so"))).combine
    i, p = C.c_int, C.c_void_p
    fn.argtypes = [i, i, p, p, p, i, p, p, p, p, p]
    fn.restype = i
    return fn


class CutChain(Chain):
    def __init__(self, n, indices, weights, *, seed=0, maximize=True):
        super().__init__(n, indices, weights, seed=seed, maximize=maximize)
        self._gate = Lock()
        self._seed = seed
        self._round = 0
        self._inc = None
        self._third = None
        self._route = None

    def step(self):
        return self._batch(False)

    def poll(self):
        return self._batch(True)

    def _batch(self, notify):
        with self._gate:
            if self._route is False:
                return super().poll() if notify else super().step()
            if self._inc is None:
                first = super().step()
                self._inc = first[0], first[1].copy()
                return first
            if self._route is None:
                w = np.abs(self._data[2])
                self._route = bool(
                    0 < len(w) <= 4 * self._n
                    and self._n + len(w) <= 24000
                    and w.max() >= 8
                    and np.count_nonzero(w * 4 <= w.max()) >= len(w) / 5
                )
                if not self._route:
                    return super().poll() if notify else super().step()
            k = self._round + 1
            old, x = self._inc
            seed = (self._seed + 1000003 * k) % (2**64)
            warm = k % 4 == 0
            _, z = _explore(self, seed, 64 if warm else 160, x if warm else None)
            if np.count_nonzero(x != z) > self._n // 2:
                z = 1 - z
            score, bits, _ = self.combine(x, z, self._third if k % 2 else None)
            self._round = k
            self._third = z
            if self._sign * (score - old) > 0:
                self._inc = score, bits
            elif notify:
                return None
            return self._inc[0], self._inc[1].copy()

    def combine(self, x, y, guide=None):
        """Return (raw score, bits, lower bound on signed improvement from x).
        Does not mutate parents or the annealer.
        """

        def checked(x):
            a = np.asarray(x)
            if a.shape != (self._n,) or (
                a.size and (a.dtype.kind not in "iub" or a.min() < 0 or a.max() > 1)
            ):
                raise ValueError("binary vector required")
            return np.array(a, dtype=np.uint8, order="C", copy=True)

        x, y = checked(x), checked(y)
        if guide is not None:
            guide = checked(guide)
        out = np.empty_like(x)
        info = np.empty(2, np.int64)
        with self._lock:
            if not self._ptr:
                raise RuntimeError("closed")
            status = _flow()(
                self._n,
                len(self._data[0]),
                *(a.ctypes.data for a in self._data),
                self._sign,
                x.ctypes.data,
                y.ctypes.data,
                None if guide is None else guide.ctypes.data,
                out.ctypes.data,
                info.ctypes.data,
            )
        if status == -2:
            raise MemoryError
        if status:
            raise ArithmeticError
        return int(info[0]), out, int(info[1])


@cache
def _kernel():
    fn = C.CDLL(str(Path(__file__).resolve().with_name("envelope.so"))).propose
    i, p = C.c_int, C.c_void_p
    fn.argtypes = [i, i, p, p, p, i, C.c_uint64, p, i, i]
    fn.restype = i
    return fn


def _explore(obj, seed, count, start=None):
    if start is not None and (
        not isinstance(start, np.ndarray)
        or start.dtype != np.uint8
        or start.shape != (obj._n,)
        or (start > 1).any()
    ):
        raise ValueError("invalid restart")
    if type(count) is not int or not 1 <= count <= 8192:
        raise ValueError("round count")
    x = np.empty(obj._n, np.uint8) if start is None else start.copy()
    score = _kernel()(
        obj._n,
        len(obj._data[0]),
        *(a.ctypes.data for a in obj._data),
        obj._sign,
        seed,
        x.ctypes.data,
        count,
        int(start is not None),
    )
    if score == -2147483648:
        raise MemoryError
    return score, x
