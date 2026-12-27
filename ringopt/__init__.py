"""Optional CPU search on a real symmetric cycle. No Torch dependency."""

import ctypes as ct
from fractions import Fraction
from pathlib import Path
import math
import numpy as np

_lib = None
_so = Path(__file__).with_name("core.so")
if _so.is_file() and not _so.is_symlink():
    _lib = ct.CDLL(str(_so))
    P, I = ct.c_void_p, ct.c_int
    _lib.check_ring.argtypes = [P, I, I, I]
    _lib.check_ring.restype = I
    _lib.descend.argtypes = [P, P, P, I, I, I]
    _lib.descend.restype = None


def _validate_input(x):
    # Check before NumPy can drop a mask or round mixed integer/float lists.
    if np.ma.isMaskedArray(x):
        raise ValueError("masked input")
    if isinstance(x, (tuple, list)):
        for item in x:
            _validate_input(item)
    elif isinstance(x, (int, np.integer)):
        _scalar(int(x))
    elif isinstance(x, np.ndarray) and x.dtype.kind in "iu":
        for item in x.flat:
            _scalar(int(item))


def _array(x, ndim):
    if isinstance(x, (list, tuple)) or np.ma.isMaskedArray(x):
        _validate_input(x)
    a = np.asarray(x)
    if (
        a.ndim != ndim
        or a.dtype not in (np.float32, np.float64)
        or not 1 <= len(a) <= 1000000
    ):
        raise ValueError("expected nonempty FP32/64 input, n <= 10**6")
    return a


def _scalar(v):
    if (
        type(v) not in (float, int, np.float32, np.float64)
        or (type(v) == int and abs(v) > 1e300)
        or not math.isfinite(v)
        or (type(v) == int and int(float(v)) != v)
    ):
        raise ValueError("expected a finite binary64 scalar")
    return float(v)


class PreparedRing:
    """First row of an upper-triangle or full circulant, including diagonal."""

    @classmethod
    def from_matrix(cls, Q, *, layout="upper", **kw):
        a = _array(Q, 2)
        n = len(a)
        if a.shape != (n, n) or layout not in ("upper", "full"):
            raise ValueError("expected square matrix and upper/full layout")
        full = layout == "full"
        if not (
            _lib
            and a.flags.c_contiguous
            and _lib.check_ring(a.ctypes.data, n, a.itemsize, full)
        ):
            prefix = a[0, 1:] if full else np.zeros(n - 1, dtype=a.dtype)
            rows = np.lib.stride_tricks.sliding_window_view(np.r_[prefix, a[0]], n)[
                ::-1
            ]
            for i in range(0, n, 128):
                if not np.array_equal(rows[i : i + 128], a[i : i + 128]):
                    raise ValueError("not an exact ring")
        return cls(a[0], layout=layout, **kw)

    def __init__(
        self, row, *, model, layout="upper", field=0.0, offset=0.0, maximize=False
    ):
        if (
            model not in ("ising", "qubo")
            or layout not in ("upper", "full")
            or type(maximize) != bool
        ):
            raise ValueError("invalid model, layout or direction")
        a = _array(row, 1).astype(np.float64)
        if not np.isfinite(a).all() or not np.array_equal(a[1:], a[:0:-1]):
            raise ValueError("need finite reflection-symmetric first row")
        self.n = n = len(a)
        self.spin = model == "ising"
        self.sign = -1 if maximize else 1
        self.h = _scalar(field)
        self.offset = _scalar(offset)
        self.diag = float(a[0])
        self.full = layout == "full"
        if max(abs(a).max(), abs(self.h), abs(self.offset)) > 1e300 / (n * n):
            raise ValueError("unsafe magnitude")
        a[0] = 0
        self._a = a
        j = a * (2 if self.full else 1) * self.sign
        self._j = np.tile(j, 2)
        self._eig = np.fft.rfft(j).real
        self._bias = (self.h + (0 if self.spin else self.diag)) * self.sign
        self._order = np.argsort(self._eig, kind="stable")
        self._idx = np.arange(n, dtype=np.int64)
        # Exact integer sums for common dyadic grids. Otherwise use dyadic units.
        self._grid = None
        for e in (26, 32, 16, 0):
            v = a * (1 << e)
            if abs(v).max() * n * n < 2**52 and np.array_equal(v, np.rint(v)):
                self._grid = e
                break

        if self._grid is None:
            ratios = [float(v).as_integer_ratio() for v in a]
            self._den = max(d for _, d in ratios)
            self._ints = [v * (self._den // d) for v, d in ratios]

    def _score(self, x):
        # Circular autocorrelations of discrete vectors are integers.
        z = np.fft.rfft(x)
        r = np.fft.irfft(z.real**2 + z.imag**2, n=self.n)
        c = np.rint(r)
        if np.max(abs(r - c)) > 0.125:
            raise ArithmeticError("ambiguous autocorrelation")
        mult = 1 if self.full else 0.5
        if self._grid is not None:
            pair = Fraction(float(c @ self._a) * mult)
        else:
            pair = Fraction(
                sum(v * k for v, k in zip(self._ints, c.astype(np.int64).tolist())),
                self._den * (1 if self.full else 2),
            )
        return (
            pair
            + Fraction(self.diag) * int(c[0])
            + Fraction(self.h) * int(x.sum())
            + Fraction(self.offset)
        )

    def _polish(self, x, steps):
        s = x.copy()
        f = np.fft.irfft(np.fft.rfft(s) * self._eig, n=self.n) + self._bias
        if _lib:
            _lib.descend(
                s.ctypes.data,
                f.ctypes.data,
                self._j.ctypes.data,
                self.n,
                steps,
                self.spin,
            )
        else:
            for _ in range(steps):
                gain = (2 * s - int(not self.spin)) * f
                j = int(gain.argmax())
                if gain[j] <= 0:
                    break
                delta = int(not self.spin) - 2 * s[j]
                s[j] += delta
                f += delta * self._j[self.n - j : 2 * self.n - j]
        return s

    def _pairs(self, x, rounds):
        # Search pairs among the least costly single moves. Their joint
        # change includes the interaction counted at the original spin.
        s = x.copy()
        m = min(96, self.n)
        for _ in range(rounds):
            f = np.fft.irfft(np.fft.rfft(s) * self._eig, n=self.n) + self._bias
            d = int(not self.spin) - 2 * s
            cost = f * d
            i = np.argpartition(cost, m - 1)[:m]
            block = (
                cost[i, None]
                + cost[i]
                + d[i, None] * d[i] * self._j[self.n + i[:, None] - i]
            )
            np.fill_diagonal(block, np.inf)
            u, v = divmod(int(block.argmin()), m)
            if block[u, v] >= 0:
                break
            j = i[[u, v]]
            s[j] += d[j]
        return s

    def _width(self, residues, g):
        # Each period has w ones. A shift by r loses min(w,m-w,r,m-r)
        # overlapping ones. Integrate the tail histogram once for all widths.
        n = self.n
        m = n // g
        dist = np.minimum(residues, n - residues) // g
        hist = np.bincount(dist, weights=self._j[:n], minlength=m // 2 + 1)
        lost = np.cumsum(np.r_[0.0, np.cumsum(hist[:0:-1])[::-1]])
        widths = self._idx[:m]
        curve = lost[np.minimum(widths, m - widths)]
        if self.spin:
            energy = 2 * (self._bias * widths - curve)
        else:
            energy = (self._bias + 0.5 * self._eig[0]) * widths - 0.5 * curve
        return int(energy.argmin())

    def run(self, *, warm_start=None, modes=12, steps=128, pairs=8):
        """Yield copied (x, value) for spectral, pooled and polished stages."""
        if (
            type(pairs) != int
            or not 0 <= pairs <= 256
            or type(modes) != int
            or not 1 <= modes <= 256
            or type(steps) != int
            or not 0 <= steps <= 1000000
        ):
            raise ValueError("bad search budget")
        n = self.n
        lo = -1 if self.spin else 0
        best = None

        def offer(x):
            nonlocal best
            value = self._score(x)
            if best is None or self.sign * (value - best[0]) < 0:
                best = value, x.copy()

        def result():
            return best[1].astype(np.int8), float(best[0])

        if warm_start is not None:
            if np.ma.isMaskedArray(warm_start):
                raise ValueError("masked warm start")
            x = np.asarray(warm_start)
            if (
                x.shape != (n,)
                or x.dtype.kind not in "iuf"
                or not ((x == 1) | (x == lo)).all()
            ):
                raise ValueError("invalid warm start")
            offer(x.astype(float))
        seen = set()

        def waves(freqs, duties):
            for k in freqs:
                k = int(k)
                g = math.gcd(n, k)
                period = n // g
                residues = self._idx * k % n
                for duty in duties:
                    width = (
                        self._width(residues, g)
                        if duty is None
                        else round(period * duty)
                    )
                    # Equal gcd and reduced frequency up to reflection give
                    # the same phase orbit. Zero-field spin complements tie.
                    key = (k, width)
                    if width in (0, period):
                        key = (0, int(width > 0))
                    if key in seen:
                        continue
                    seen.add(key)
                    yield np.where(residues < width * g, 1.0, float(lo))

        for x in waves(self._order[: min(modes, 3)], (0.5,)):
            offer(x)
        for x in waves([0], (0.0, 1.0)):
            offer(x)
        yield result()
        duties = (0.5, None)
        import itertools

        stream = waves(self._order[:modes], duties)
        batch = max(1, 262144 // n)
        pool = list(itertools.islice(stream, batch))
        while pool:
            X = np.stack(pool)
            z = np.fft.rfft(X)
            fields = np.fft.irfft(z * self._eig, n=n)
            vals = np.einsum("ij,ij->i", X, fields) * 0.5 + self._bias * X.sum(axis=1)
            for i in np.argsort(vals, kind="stable")[:3]:
                offer(X[i])
            pool = list(itertools.islice(stream, batch))
        yield result()
        if steps:
            offer(self._polish(best[1], steps))
            yield result()
        if pairs:
            offer(self._pairs(best[1], pairs))
            yield result()
