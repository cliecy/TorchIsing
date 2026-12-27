"""Opt-in single-core search. Private C ABI assumes the checked buffers below."""

import ctypes as C
from dataclasses import dataclass
from pathlib import Path
from functools import cache
from weakref import finalize
import numpy as np


@cache
def _native():
    path = Path(__file__).resolve().with_name("kernel.so")
    if path.is_symlink() or not path.is_file():
        raise OSError("build a regular kernel.so next to field.py in a trusted checkout")
    dll = C.CDLL(str(path))
    p, i = C.c_void_p, C.c_int
    dll.make_field.argtypes = [i, i, p, p, p, p, i]
    dll.make_field.restype = p
    dll.walk_field.argtypes = [p, C.c_uint64, i, i, p]
    dll.walk_field.restype = i
    dll.drop_field.argtypes = [p]
    dll.drop_field.restype = None
    return dll


def _array(x, cap, low, high):
    if (
        type(x) is not np.ndarray
        or x.ndim != 1
        or x.size > cap
        or x.dtype.kind not in "iu"
    ):
        raise ValueError("expected bounded 1D integer ndarray")
    if x.size and (int(x.min()) < low or int(x.max()) > high):
        raise ValueError("out of range")
    return np.array(x, dtype=np.int32, order="C", copy=True)


@dataclass(frozen=True, init=False, eq=False, repr=False)
class Field:
    """Immutable model. Each step returns one independent chain's best value and bits."""

    def __init__(self, indices, values, *, linear, offset=0, maximize=False):
        if (
            hasattr(self, "_ptr")
            or type(maximize) is not bool
            or type(offset) is not int
            or abs(offset) > 2**62
        ):
            raise ValueError("initialization, direction or offset")
        limit = 2**28
        b = _array(linear, 1024, -limit, limit)
        n = len(b)
        u, v = indices
        i, j = (_array(x, 524288, 0, n - 1) for x in (u, v))
        w = _array(values, 524288, -limit, limit)
        if (
            not n
            or len(i) != len(j)
            or len(i) != len(w)
            or np.abs(w).sum(dtype=np.int64) + np.abs(b).sum(dtype=np.int64) > limit
        ):
            raise ValueError("size or coefficient mass")
        sign = 1 if maximize else -1
        lib = _native()
        ptr = lib.make_field(
            n, len(i), *(x.ctypes.data for x in (i, j, w, b)), sign
        )
        if not ptr:
            raise MemoryError
        finalize(self, lib.drop_field, ptr)
        # Keep the ABI, output length and native model together for its lifetime.
        object.__setattr__(self, "_lib", lib)
        object.__setattr__(self, "_ptr", ptr)
        object.__setattr__(self, "_n", n)
        object.__setattr__(self, "_sign", sign)
        object.__setattr__(self, "_offset", offset)

    def __copy__(self):
        raise TypeError("build a fresh model")

    def __reduce__(self):
        raise TypeError("native pointer")

    def step(self, seed, *, steps=None, pairs=4):
        if steps is None:
            steps = self._n * 16
        if (
            type(seed) is not int
            or not 0 <= seed < 2**64
            or type(steps) is not int
            or not 0 <= steps <= 16384
            or type(pairs) is not int
            or not 0 <= pairs <= 16
        ):
            raise ValueError("invalid seed or work limit")
        x = np.empty(self._n, np.uint8)
        score = self._lib.walk_field(self._ptr, seed, steps, pairs, x.ctypes.data)
        if score < 0:
            raise MemoryError
        return self._offset + self._sign * score, x
