"""Standalone CPU audit of dense spin energies. No solver dependency."""

import ctypes as ct
from fractions import Fraction
import math
from pathlib import Path

import numpy as np


class SpinAudit:
    """Load a trusted, prebuilt AVX2/FMA library. Unsupported hosts fail closed."""

    def __init__(self, library):
        lib = ct.CDLL(str(Path(library).resolve(strict=True)))
        self._available = lib.tide_available
        if not self._available():
            raise RuntimeError("AVX2/FMA, nearest rounding and gradual underflow required")
        self._quad = lib.tide_quadratic
        self._quad.argtypes = [
            np.ctypeslib.ndpointer(t, ndim=d, flags="C_CONTIGUOUS,ALIGNED")
            for t, d in ((np.float32, 2), (np.float64, 1))
        ] + [ct.c_size_t, ct.POINTER(ct.c_double)]
        self._quad.restype = ct.c_double

    def __call__(self, a, x, h=None, offset=0.0, *, exact=False):
        """Use exact=True on both sides of a close comparison."""
        if not self._available():
            raise RuntimeError("unsupported hardware or floating-point mode")
        if any(np.ma.isMaskedArray(v) for v in (a, x, h, offset)):
            raise ValueError("masked inputs are unsupported")
        a, x = np.asarray(a), np.asarray(x)
        if (x.ndim != 1 or not x.size or x.dtype.kind not in "if"
                or not ((x == 1) | (x == -1)).all()
                or a.shape != (x.size, x.size) or a.dtype != np.float32):
            raise ValueError("expected a nonempty FP32 square matrix and matching spins")
        a = np.require(a, requirements=["C", "A"])
        s = np.require(x, dtype=np.float64, requirements=["C", "A"])
        h = np.zeros(s.size, np.float32) if h is None else np.asarray(h)
        o = np.asarray(offset)
        if (h.shape != s.shape or h.dtype != np.float32 or o.ndim
                or o.dtype.kind not in "iuf" or o.item() != float(o)
                or not np.isfinite(h).all() or not math.isfinite(float(o))):
            raise ValueError("expected finite FP32 field and exact FP64 scalar offset")
        mass = ct.c_double()
        q = self._quad(a, s, len(s), ct.byref(mass))
        if not math.isfinite(q) or not math.isfinite(mass.value):
            raise ValueError("nonfinite matrix")
        field = h * s
        total = math.fsum((q, float(field.sum()), float(o)))
        scale = max(mass.value, np.abs(field).sum(), abs(float(o)))
        # If many leading digits cancel, accumulate exact dyadic integers.
        # Every finite FP32 coefficient is an integer multiple of 2**-149.
        if exact or (scale and abs(total) <= 1e-6 * scale):
            units = sum(int(v) for row, sign in zip(a, s)
                        for v in np.ldexp(row * s * sign, 149))
            units += sum(map(int, np.ldexp(field, 149)))
            return float(Fraction(units, 1 << 149) + Fraction(float(o)))
        return total
