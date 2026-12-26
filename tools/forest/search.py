"""Independent single-thread signed integer cut optimizer."""

import ctypes as C
from functools import cache
from pathlib import Path
from threading import Lock

import numpy as np


@cache
def _lib():
    p, i, u = C.c_void_p, C.c_int, C.c_uint64
    lib = C.CDLL(str(Path(__file__).resolve().with_name("chain.so")))
    for name, kind, args in [
        ("create", p, [i, i, p, p, p, i, u]),
        ("destroy", None, [p]),
        ("counters", None, [p, p]),
        ("probe", i, [p, p, p, p, i]),
        ("check", i, [i, p, p, p, p]),
        ("run", i, [p, i, i, p, p]),
    ]:
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = kind
    return lib


class Chain:
    _ptr = None

    def __init__(self, n, indices, weights, *, seed=0, maximize=True):
        if hasattr(self, "_lock"):
            raise RuntimeError("already initialized")
        if type(n) != int or not 0 <= n <= 200000 or type(maximize) != bool:
            raise ValueError("size/direction")
        if type(seed) != int or not 0 <= seed < 2**64:
            raise ValueError("seed")
        i, j = indices

        def array(x, lo, hi):
            a = np.asarray(x)
            if (
                a.ndim != 1
                or a.size > 1000000
                or (
                    a.size
                    and (
                        a.dtype.kind not in "iu"
                        or int(a.min()) < lo
                        or int(a.max()) > hi
                    )
                )
            ):
                raise ValueError("invalid vector")
            return np.array(a, dtype=np.int32, order="C", copy=True)

        self._data = (array(i, 0, n - 1), array(j, 0, n - 1), array(weights, -127, 127))
        if len(set(map(len, self._data))) != 1:
            raise ValueError("length mismatch")
        self._n = n
        self._sign = 1 if maximize else -1
        self._lock = Lock()
        self._ptr = _lib().create(
            n,
            len(self._data[0]),
            *(a.ctypes.data for a in self._data),
            self._sign,
            seed,
        )
        if not self._ptr:
            raise MemoryError

    def __reduce__(self):
        raise TypeError("rebuild graph")

    def __copy__(self):
        raise TypeError("rebuild graph")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        if self._ptr:
            self.close()

    def close(self):
        with self._lock:
            if self._ptr:
                _lib().destroy(self._ptr)
                self._ptr = None

    def step(self):
        """Advance a bounded batch of sweeps and return the best verified (score, bits)."""
        return self._advance(1, True, False, 6)[:2]

    def poll(self):
        """Advance like step(), returning None if no new best is available."""
        result = self._advance(1, True, False, 13)
        return None if result is None else result[:2]

    def _stats(self):
        with self._lock:
            if not self._ptr:
                raise RuntimeError("closed")
            out = np.empty(7, np.int64)
            _lib().counters(self._ptr, out.ctypes.data)
            return out.tolist()

    def _advance(self, sweeps, full, debug, mode=None):
        if type(sweeps) != int or not 1 <= sweeps <= 8192 or type(full) != bool:
            raise ValueError("sweeps/mode")
        if debug and mode is not None:
            raise ValueError("trace only for baseline")
        if debug and self._n * sweeps > 100000:
            raise ValueError("trace too large")
        with self._lock:
            if not self._ptr:
                raise RuntimeError("closed")
            x = np.empty(self._n, np.uint8)
            trace = np.empty((sweeps, self._n, 4), np.int32) if debug else None
            y = self._sign * _lib().run(
                self._ptr,
                sweeps,
                int(not full) if mode is None else mode,
                x.ctypes.data,
                trace.ctypes.data if debug else None,
            )
            if mode == 13 and abs(y) == 2147483647:
                return None
            i, j, w = self._data
            if y != _lib().check(
                len(w), i.ctypes.data, j.ctypes.data, w.ctypes.data, x.ctypes.data
            ):
                raise ArithmeticError
            return y, x, trace
