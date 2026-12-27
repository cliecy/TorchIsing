"""Opt-in continuation of CutChain with longer parents on stalls."""

import ctypes as C
from functools import cache
from pathlib import Path
from threading import Lock

import numpy as np

from .cut import CutChain


@cache
def _parents():
    dll = C.CDLL(str(Path(__file__).resolve().with_name("envelope.so")))
    if not hasattr(dll, "stall_parent_abi") or dll.stall_parent_abi() != 1:
        raise RuntimeError("Rebuild forest/envelope.so and restart Python")
    i, p = C.c_int, C.c_void_p
    dll.new_parent.argtypes = [i, i, p, p, p, i, C.c_uint64]
    dll.new_parent.restype = p
    dll.advance_parent.argtypes = [p, i, i, p]
    dll.advance_parent.restype = i
    dll.drop_parent.argtypes = [p]
    dll.drop_parent.restype = None
    return dll


class StallChain(CutChain):
    """Spend more sweeps per cut after two unsuccessful recombinations."""

    def __init__(self, n, indices, weights, *, seed=0, maximize=True):
        super().__init__(n, indices, weights, seed=seed, maximize=maximize)
        self._dll = _parents()
        self._stale = 0
        self._serial = Lock()
        self._parent = None
        self._depth = 1400
        self._quota = max(1, 1_200_000 // max(1, n + len(self._data[0]) // 6))

    def close(self):
        with self._lock:
            if getattr(self, "_parent", None):
                self._dll.drop_parent(self._parent)
                self._parent = None
            if self._ptr:
                from .search import _lib

                _lib().destroy(self._ptr)
                self._ptr = None

    def _batch(self, notify):
        with self._serial:
            before = self._inc
            if self._round < 4 or self._stale < 2:
                result = super()._batch(notify)
            else:
                result = self._challenge(notify)
            if self._route and not self._parent:
                self._stale = self._stale + 1 if self._inc is before else 0
            return result

    def _challenge(self, notify):
        # One new independent start instead of reheating a stalled parent.
        k = self._round + 1
        seed = (self._seed + 1000003 * k) % (2**64)
        old, x = self._inc
        with self._lock:
            if not self._ptr:
                raise RuntimeError("closed")
            dll = self._dll
            if not (type(self._depth) is int and 1 <= self._depth <= 8192
                    and type(self._quota) is int and 1 <= self._quota < 2**31):
                raise ValueError("invalid sweep budget")
            if not self._parent:
                self._parent = dll.new_parent(
                    self._n,
                    len(self._data[0]),
                    *(a.ctypes.data for a in self._data),
                    self._sign,
                    seed,
                )
                if not self._parent:
                    raise MemoryError
            y = np.empty_like(x)
            status = dll.advance_parent(
                self._parent, self._depth, self._quota, y.ctypes.data
            )
            if status < 0:
                raise ValueError("invalid sweep budget")
            if not status:
                return None if notify else (old, x.copy())
            dll.drop_parent(self._parent)
            self._parent = None
        if np.count_nonzero(x != y) > self._n // 2:
            y = 1 - y
        score, z, _ = self.combine(x, y, self._third if k % 2 else None)
        self._round, self._third = k, y
        if self._sign * (score - old) > 0:
            self._inc = score, z
        elif notify:
            return None
        return self._inc[0], self._inc[1].copy()
