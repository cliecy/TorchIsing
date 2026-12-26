"""Optional FP64 audit for real CPU matrices. No library required."""

from pathlib import Path
import ctypes as ct
import numpy as np


def _load():
    try:
        lib = ct.CDLL(str(Path(__file__).resolve().with_name("audit.so")))
        if not lib.audit_available():
            return None
        fn = lib.audit
        fn.argtypes = [
            np.ctypeslib.ndpointer(t, ndim=d, flags="C_CONTIGUOUS,ALIGNED")
            for t, d in ((np.float32, 2), (np.float64, 1))
        ] + [ct.c_size_t]
        fn.restype = ct.c_double
        return fn
    except (OSError, AttributeError):
        return None


_native = _load()


def simd(a, x):
    a, x = np.asarray(a), np.asarray(x)
    if (
        x.ndim != 1
        or a.shape != (x.size, x.size)
        or not all(v.dtype.kind in "biuf" for v in (a, x))
    ):
        raise ValueError("expected a real square matrix and matching vector")
    if (
        _native is not None
        and a.dtype == np.float32
        and x.dtype == np.float64
        and a.flags.c_contiguous
        and a.flags.aligned
        and x.flags.c_contiguous
        and x.flags.aligned
    ):
        return _native(a, x, len(x))
    y = x.astype(np.float64, copy=False)
    return y @ np.einsum("ij,j->i", a, y, dtype=np.float64, casting="unsafe")
