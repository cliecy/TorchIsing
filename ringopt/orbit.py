"""Explicit spin-only refinement for reflection-symmetric rings."""

from . import PreparedRing, _array
import numpy as np
import ctypes as ct
from pathlib import Path
from fractions import Fraction

_path = Path(__file__).with_name("_orbit.so")
_native = None
if _path.is_file() and not _path.is_symlink():
    _native = ct.CDLL(str(_path))
    _native.traverse.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 4
    _native.correlate.argtypes = [ct.c_void_p] * 2 + [ct.c_int]


def correlation(x):
    if np.ma.isMaskedArray(x) or np.iscomplexobj(x):
        raise ValueError("real spins required")
    x = np.require(x, dtype=np.float64, requirements=["C", "A"])
    if x.ndim != 1 or not 1 <= len(x) <= 65536 or not (abs(x) == 1).all():
        raise ValueError("spin vector")
    n = len(x)
    c = np.empty(n, float)
    if _native:
        if _native.correlate(x.ctypes.data, c.ctypes.data, n):
            raise RuntimeError("correlation")
        return c
    a = int.from_bytes(np.packbits(x > 0, bitorder="little"), "little")
    mask = (1 << n) - 1
    for d in range(n):
        c[d] = n - 2 * ((a ^ ((a >> d) | (a << (n - d)))) & mask).bit_count()
    return c


class Orbit(PreparedRing):
    """Exact-ring Ising heuristic with arbitrary linear fields and checked incumbents."""

    def __init__(self, row, *, model, field=0.0, **kw):
        row = _array(row, 1)
        if model != "ising" or len(row) > 65536:
            raise ValueError("requires Ising with n <= 65536")
        if np.ma.isMaskedArray(field):
            raise ValueError("masked field")
        h = _array(field, 1) if isinstance(field, (tuple, list)) else np.asarray(field)
        if h.ndim:
            h = _array(h, 1).astype(float)
            if (
                len(h) != len(row)
                or not np.isfinite(h).all()
                or max(abs(h)) > 1e300 / len(h) ** 2
            ):
                raise ValueError("invalid field")
            field = float(h[0]) if (h == h[0]).all() else 0.0
        super().__init__(row, model=model, field=field, **kw)
        self._external = h if h.ndim and not (h == h[0]).all() else None
        if self._external is not None:
            self._hf = np.fft.rfft(h)
            self._safe = bool(
                np.max(abs(h)) * self.n * 2**32 < 2**52
                and np.array_equal(h * 2**32, np.rint(h * 2**32))
            )

    def _score(self, x):
        c = correlation(x)
        if self._grid is not None:
            pair = Fraction(float(c @ self._a)) / (1 if self.full else 2)
        else:
            pair = Fraction(
                sum(v * k for v, k in zip(self._ints, c.astype(int).tolist())),
                self._den * (1 if self.full else 2),
            )
        return (
            pair
            + Fraction(self.diag) * self.n
            + Fraction(self.h) * int(x.sum())
            + Fraction(self.offset)
        )

    def _linear(self, x):
        if self._safe:
            return Fraction(float(self._external @ x))
        return sum(
            (Fraction(float(h)) * int(s) for h, s in zip(self._external, x)), Fraction()
        )

    def _orient(self, x):
        # Shifts of both directions and the global sign. Always retain identity.
        if self._external is None:
            return x, 0
        winner = x
        cost = self._linear(x)
        for z in (x, x[::-1]):
            dots = np.fft.irfft(self._hf * np.fft.rfft(z).conj(), n=self.n)
            j = int(abs(dots).argmax())
            candidate = np.roll(z, j)
            val = self._linear(candidate)
            if self.sign * val > 0:
                val, candidate = -val, -candidate
            if self.sign * (val - cost) < 0:
                winner, cost = candidate, val
        return winner, cost

    def _repair(self, x, size, steps, tenure):
        # Outside spins remain fixed. Initial full fields include their influence.
        f = np.fft.irfft(np.fft.rfft(x) * self._eig, n=self.n) + self._bias
        if self._external is not None:
            f += self.sign * self._external
        size = min(self.n, size)
        idx = np.argpartition(-x * f, size - 1)[:size]
        a = x[idx].astype(float)
        b = f[idx]
        J = self._j[self.n + idx[:, None] - idx]
        tenure = min(size - 1, tenure)
        if _native:
            if (
                _native.traverse(
                    a.ctypes.data, b.ctypes.data, J.ctypes.data, size, steps, tenure, 1
                )
                < 0
            ):
                raise RuntimeError("phase repair")
        else:
            unlock = np.zeros(size, int)
            cost = best = 0.0
            keep = a.copy()
            for t in range(steps):
                gain = -2 * a * b
                gain[unlock > t] = np.inf
                j = int(gain.argmin())
                cost += gain[j]
                a[j] *= -1
                b += 2 * a[j] * J[j]
                unlock[j] = t + tenure + 1
                if cost < best:
                    best, keep = cost, a.copy()
            a = keep
        out = x.copy()
        out[idx] = a
        return out

    def _mixed(self):
        # Modulate a leading mode by a competitor or its closest sidebands.
        phase = self._idx * (2 * np.pi / self.n)
        modes = self._order
        pool = []
        for i, k in enumerate(modes[:3]):
            base = np.cos(k * phase + 0.37)
            for q in (modes[(1 - i) % len(modes)], k + 1, 2 * k, k - 1):
                perturb = np.cos(q * phase + 0.67)
                for a in (0.035, 0.1, 0.27, 0.68):
                    pool.append(np.where(base + a * perturb >= 0, 1.0, -1.0))
        X = np.stack(pool)
        f = np.fft.irfft(np.fft.rfft(X) * self._eig, n=self.n)
        scores = 0.5 * np.einsum("ij,ij->i", X, f) + self._bias * X.sum(axis=1)
        for i in np.argsort(scores, kind="stable")[:3]:
            z, _ = self._orient(self._polish(X[i], 80))
            yield self._repair(z, 256, min(self.n * 8, 2048), 9)

    def run(self, *, warm_start=None, rounds=4, mix=True):
        """Yield independent copies in order, from spectral seed through repairs."""
        if type(mix) != bool:
            raise ValueError("expected boolean mix")
        if type(rounds) != int or not 0 <= rounds <= 4:
            raise ValueError("rounds 0..4")
        source = super().run(warm_start=warm_start)
        first, _ = next(source)
        best = None

        def offer(x):
            nonlocal best
            z, h = self._orient(x)
            value = self._score(z) + h
            if best is None or self.sign * (value - best[0]) < 0:
                best = value, z.copy()

        def result():
            return best[1].astype(np.int8), float(best[0])

        offer(first.astype(float))
        if warm_start is not None:
            offer(np.asarray(warm_start, dtype=float).copy())
        yield result()
        for x, _ in source:
            offer(x.astype(float))
        yield result()
        schedule = [(192, 2048, 5), (384, 4096, 16), (384, 4096, 5), (640, 4096, 29)]
        for size, steps, tenure in schedule[:rounds]:
            offer(self._repair(best[1], size, min(steps, self.n * 8), tenure))
            yield result()

        if mix and self.n >= 3:
            for x in self._mixed():
                offer(x)
            yield result()
