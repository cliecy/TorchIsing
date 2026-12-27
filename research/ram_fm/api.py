"""Single-row CPU FM minimization. Rebuild the shared object on this host."""

import ctypes as C
import math
from functools import cache
from pathlib import Path

import numpy as np


@cache
def _kernel():
    f = C.CDLL(str(Path(__file__).with_name("kernel.so"))).ram_solve
    p, i = C.c_void_p, C.c_int
    f.argtypes = [p, p, i, i, C.c_uint, i, p, p]
    f.restype = i
    return f


def _run(v, w, seed, offset, mode):
    if (
        type(seed) != int
        or not 0 <= seed < 2**32
        or type(offset) not in (int, float)
        or not abs(offset) <= 1e12
    ):
        raise ValueError("seed or offset")
    if (
        type(v) != np.ndarray
        or type(w) != np.ndarray
        or v.dtype != np.float32
        or w.dtype != np.float32
        or v.ndim != 2
    ):
        raise ValueError("expected FP32 arrays")
    n, k = v.shape
    if not 1 <= n <= 1048576 or not 1 <= k <= 64 or w.shape != (n,):
        raise ValueError("shape")
    v, w = (np.require(a, requirements=["C", "A"]) for a in (v, w))
    x = np.empty(n, np.uint8)
    stats = np.empty(3, np.float64)
    rc = _kernel()(
        v.ctypes.data, w.ctypes.data, n, k, seed, mode, x.ctypes.data, stats.ctypes.data
    )
    if rc == 2:
        raise MemoryError
    if rc or not math.isfinite(stats[2]):
        raise ValueError("invalid coefficients or numerical failure")
    return float(stats[2]) + offset, x, stats[:2].tolist()


def solve(v, w, *, seed=0, offset=0.0):
    """Return (FP64 objective, owned uint8 bits). Do not mutate inputs during solve."""
    return _run(v, w, seed, offset, 1)[:2]
