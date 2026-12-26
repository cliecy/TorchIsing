"""Exact, CPU-only maximum of ||c+t*d+V.T@x||²/2 + offset, V of shape [N,2].

An opt-in parametric solver. No free linear term or general FM is accepted.
See docs/low_rank_geometry.md for conventions and proof.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from hashlib import sha256
from fractions import Fraction
from functools import cmp_to_key
from heapq import merge
from math import lcm

import numpy as np
import torch


def _reject_mask(value):
    masked = getattr(getattr(torch, "masked", None), "MaskedTensor", ())
    if isinstance(value, np.ma.MaskedArray) or isinstance(value, masked):
        raise ValueError("masked arrays and tensors are unsupported")


def _sequence(a):
    _reject_mask(a)
    if isinstance(a, torch.Tensor):
        if a.device.type != "cpu" or a.layout != torch.strided or a.is_quantized:
            raise ValueError("expected a dense CPU tensor")
        a = a.detach().tolist()
    if isinstance(a, np.ndarray):
        if a.dtype.kind not in "biufO" or (a.dtype.kind == "f" and a.itemsize > 8):
            raise ValueError("expected real inputs up to binary64")
        a = a.tolist()
    if not isinstance(a, (tuple, list)):
        raise TypeError("expected a sequence")
    return a


def _number(t):
    _reject_mask(t)
    if type(t) is int:
        return t
    if type(t) is Fraction:
        return Fraction(int(t.numerator), int(t.denominator))
    if (
        isinstance(t, torch.Tensor)
        and not t.ndim
        and t.device.type == "cpu"
        and not t.is_quantized
    ):
        return _number(t.item())
    if (
        isinstance(t, np.ndarray)
        and not t.ndim
        and t.dtype.kind in "biufO"
        and not isinstance(t, np.ma.MaskedArray)
    ):
        return _number(t.item())
    if (
        type(t) is bool
        or isinstance(t, (np.bool_, np.integer))
        and t.dtype.kind in "iub"
    ):
        return int(t)
    if (
        type(t) is float or isinstance(t, np.floating) and t.itemsize <= 8
    ) and np.isfinite(t):
        return Fraction(float(t))
    raise ValueError("expected finite real scalar up to binary64 or Fraction")


def _pair(a):
    a = _sequence(a)
    if len(a) != 2:
        raise ValueError("expected exactly two coordinates")
    return _number(a[0]), _number(a[1])


def _gradual():
    if np.array([1], dtype=np.uint32).view(np.float32).astype(np.float64)[0] == 0:
        raise ValueError("requires gradual underflow")


def _lift(V, c, d, offset):
    # Never infer a common dtype from a mixed sequence. Only exact power-of-two
    # denominators are permitted in the geometry, keeping the common scale bounded.
    _gradual()
    v = [_pair(a) for a in _sequence(V)]
    if not v:
        raise ValueError("expected nonempty V")
    p, q, h = _pair(c), _pair(d), _number(offset)
    s = 1
    for x, y in [*v, p, q, (h, 0)]:
        for a in (x, y):
            den = a.denominator
            if den & (den - 1):
                raise ValueError("geometry must be dyadic")
            s = max(s, den)
    if s == 1:
        return (
            [(int(x), int(y)) for x, y in v],
            tuple(map(int, p)),
            tuple(map(int, q)),
            int(h),
            s,
        )

    def lift(x):
        return x.numerator * (s // x.denominator)

    return (
        [(lift(x), lift(y)) for x, y in v],
        tuple(map(lift, p)),
        tuple(map(lift, q)),
        lift(h),
        s,
    )


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _vertices(v, c, d, h, s):
    # Orient into [0,pi). Start at the sum of originally reversed rows.
    a, b = c
    initial = bytearray(len(v))
    events = []
    for i, (x, y) in enumerate(v):
        if y < 0 or (y == 0 and x < 0):
            initial[i] = 1
            a += x
            b += y
            x, y = -x, -y
        if x or y:
            events.append((x, y, i))
    events.sort(key=cmp_to_key(lambda u, w: _cross(w, u)))
    ranks = [0] * len(v)
    edges = []
    for x, y, i in events:
        if edges and not _cross(edges[-1], (x, y)):
            px, py = edges[-1]
            edges[-1] = px + x, py + y
        else:
            edges.append((x, y))
        ranks[i] = len(edges)
    lines = []
    for sign in (1, -1):
        for x, y in edges:
            lines.append(
                (2 * (a * d[0] + b * d[1]), a * a + b * b + 2 * h * s, len(lines))
            )
            a += sign * x
            b += sign * y
    if not lines:
        lines = [(2 * (a * d[0] + b * d[1]), a * a + b * b + 2 * h * s, 0)]
    return bytes(initial), tuple(ranks), lines


def _integer_polygon(V, c, d, h):
    """Vectorized integral specialization, with a proved range before arithmetic."""
    if (
        type(V) is not np.ndarray
        or V.dtype.kind not in "iu"
        or V.ndim != 2
        or V.shape[1] != 2
        or not len(V)
    ):
        return None
    c, d, h = _pair(c), _pair(d), _number(h)
    if not all(type(a) is int for a in (*c, *d, h)):
        return None
    peak = max(abs(int(V.min())), abs(int(V.max())))
    size = max(peak, abs(c[0]), abs(c[1]), abs(d[0]), abs(d[1])) + peak * len(V)
    if 8 * size * size + 2 * abs(h) >= 2**63:
        return None
    x, y = V.astype(np.int64, copy=False).T
    initial = (y < 0) | ((y == 0) & (x < 0))
    ids = np.flatnonzero((x != 0) | (y != 0))
    if not len(ids):
        return None
    a, b = np.where(initial, -x, x)[ids], np.where(initial, -y, y)[ids]
    # atan2 proposes an order only. An inversion forces exact sorting.
    order = np.argsort(np.arctan2(b, a), kind="stable")
    a, b = a[order], b[order]
    cross = a[:-1] * b[1:] - b[:-1] * a[1:]
    if np.any(cross < 0):
        return None
    starts = np.r_[True, cross != 0]
    ranks = np.zeros(len(x), dtype=np.intp)
    ranks[ids[order]] = np.cumsum(starts)

    def coordinates(v, u, center):
        base = center + int(v[initial].sum())
        partial = np.cumsum(u)
        prior = np.r_[0, partial[:-1][cross != 0]]
        return np.r_[base + prior, base + partial[-1] - prior]

    u = coordinates(x, a, c[0])
    v = coordinates(y, b, c[1])
    m = 2 * (u * d[0] + v * d[1])
    z = u * u + v * v + 2 * h
    # Within each monotone chain discard points beaten in both directions.
    # Keep equality to preserve the canonical ID of identical lines.
    lo, hi = int(m.argmin()), int(m.argmax())
    if m[lo] == m[hi]:
        kept = [int(z.argmax())]
    else:
        chain = (np.arange(len(m)) + lo) % len(m)
        split = (hi - lo) % len(m)

        def screen(index):
            b = z[index]
            return index[
                (b == np.maximum.accumulate(b))
                | (b == np.maximum.accumulate(b[::-1])[::-1])
            ]

        kept = np.r_[screen(chain[: split + 1]), screen(chain[split + 1 :])]
    lines = [(int(m[i]), int(z[i]), int(i)) for i in kept]
    return initial.astype(np.uint8).tobytes(), tuple(ranks.tolist()), lines, d, 1


def _slopes(lines):
    # On the convex boundary the projection onto d is bitonic. Walk both
    # chains from a minimum to a maximum. Tie order within a slope is immaterial.
    n = len(lines)
    lo = min(range(n), key=lambda j: lines[j][0])
    hi = max(range(n), key=lambda j: lines[j][0])

    def chain(first, step, count):
        for j in range(count):
            yield lines[(first + j * step) % n]

    k = (hi - lo) % n
    ordered = merge(
        chain(lo, 1, k + 1), chain(lo - 1, -1, n - k - 1), key=lambda x: x[0]
    )
    best = None
    for m, b, j in ordered:
        if best is None or m != best[0]:
            if best is not None:
                yield best
            best = (m, b, j)
        elif (b, -j) > (best[1], -best[2]):
            best = (m, b, j)
    yield best


def _grid(ts, den):
    _reject_mask(ts)
    if getattr(ts, "ndim", 1) != 1:
        raise ValueError("expected one-dimensional grid")
    if type(den) is not int or den <= 0:
        raise ValueError("expected positive integer denominator")
    if (
        type(ts) is np.ndarray
        and ts.ndim == 1
        and ts.dtype.kind in "iu"
        and (
            ts.dtype.kind == "i"
            or ts.itemsize < 8
            or not ts.size
            or int(ts.max()) < 2**63
        )
    ):
        return ts.astype(np.int64, copy=False), den
    _gradual()
    values = [_number(t) for t in _sequence(ts)]
    scale = 1
    for t in values:
        scale = lcm(scale, t.denominator)
        if scale.bit_length() > 4096:
            raise ValueError("query grid too fine, use value(t) separately")
    nums = [t.numerator * (scale // t.denominator) for t in values]
    fits = all(-(2**63) <= a < 2**63 for a in nums)
    return np.asarray(nums, dtype=np.int64 if fits else object), den * scale


def _feed_int(digest, value):
    raw = value.to_bytes((value.bit_length() + 8) // 8, "little", signed=True)
    digest.update(len(raw).to_bytes(8, "little"))
    digest.update(raw)


def _source(v, p, q, offset, scale):
    digest = sha256(b"planar-v1")
    for value in (len(v), *p, *q, offset, scale):
        _feed_int(digest, value)
    # Integral fast path is already range checked. Never cast huge Python ints.
    if type(v) is np.ndarray or all(-2**63 <= a < 2**63 for row in v for a in row):
        digest.update(b"i" + np.asarray(v, dtype="<i8").tobytes())
    else:
        digest.update(b"z")
        for row in v:
            for value in row:
                _feed_int(digest, value)
    return digest.digest()


def _request(source, ticks, h, denominator):
    digest = sha256(b"grid-v1" + source)
    for value in (denominator, h, len(ticks)):
        _feed_int(digest, value)
    if ticks.dtype == np.int64:
        digest.update(b"i")
        digest.update(ticks.astype("<i8", copy=False).tobytes())
    else:
        digest.update(b"z")
        for value in ticks:
            _feed_int(digest, value)
    return digest.digest()


def _is_integer(x):
    return type(x) is int or isinstance(x, np.integer) and x.dtype.kind in "iu"


def _vertex_ids(ids):
    _reject_mask(ids)
    # Validate before conversion: asarray can discard masks or promote bool to int.
    if isinstance(ids, torch.Tensor):
        if ids.dtype == torch.bool or ids.is_floating_point() or ids.is_complex():
            raise ValueError("expected integer IDs")
        ids = _sequence(ids) if ids.ndim else _number(ids)
    if isinstance(ids, (tuple, list)):
        if not all(_is_integer(x) for x in ids):
            raise ValueError("expected a vector of integer IDs")
        try:
            return np.asarray([int(x) for x in ids], dtype=np.intp)
        except OverflowError as exc:
            raise ValueError("ID out of range") from exc
    if type(ids) is not np.ndarray and not _is_integer(ids):
        raise ValueError("expected unmasked integer IDs")
    return np.asarray(ids)


@dataclass(frozen=True)
class GeometryBatch:
    """Exact scores = numerators / denominator. IDs are polygon vertices."""

    ids: np.ndarray
    numerators: np.ndarray
    denominator: int
    request_digest: bytes = b""


@dataclass(frozen=True)
class GeometryPath:
    """Right-continuous envelope. Each line is (slope, intercept, vertex ID)."""

    initial: bytes
    ranks: tuple[int, ...]
    scale: int
    quadratic: int
    lines: tuple[tuple[int, int, int], ...]
    breaks: tuple[Fraction, ...]
    source_digest: bytes = field(default=b"", compare=False)

    def value(self, t):
        """Return an exact Fraction and a compact vertex ID."""
        _gradual()
        t = _number(t)
        m, b, j = self.lines[bisect_right(self.breaks, t)]
        return Fraction((self.quadratic * t + m) * t + b, 2 * self.scale**2), j

    def query(self, ts, *, denominator=1):
        """Answer a 1D sequence of t/denominator. Integer grids enable SIMD lookup."""
        u, h = _grid(ts, denominator)
        if u.dtype == np.int64:
            # Exact first integer at or to the right of each intersection.
            cuts = [-((-t.numerator * h) // t.denominator) for t in self.breaks]
            start = bisect_right(cuts, -(2**63))
            stop = bisect_left(cuts, 2**63)
            ids = (
                np.searchsorted(
                    np.array(cuts[start:stop], dtype=np.int64), u, side="right"
                )
                + start
            )
        else:
            ids = np.fromiter(
                (bisect_right(self.breaks, Fraction(x, h)) for x in u),
                np.intp,
                count=len(u),
            )
        slopes, intercepts, vertices = zip(*self.lines)
        # A bound for each intermediate, including zero query grids.
        r = max(1, abs(int(u.min())), abs(int(u.max()))) if len(u) else 1
        bound = (self.quadratic * r + max(map(abs, slopes)) * h) * r + max(
            map(abs, intercepts)
        ) * h * h
        if bound < 2**63 and u.dtype == np.int64 and h < 2**63:
            m = np.asarray(slopes, dtype=np.int64)[ids]
            b = np.asarray(intercepts, dtype=np.int64)[ids]
            scores = (self.quadratic * u + m * h) * u + b * h * h
        else:
            scores = np.fromiter(
                (
                    (self.quadratic * int(x) + slopes[i] * h) * int(x)
                    + intercepts[i] * h * h
                    for i, x in zip(ids, u)
                ),
                object,
                count=len(u),
            )
        return GeometryBatch(
            np.asarray(vertices, dtype=np.intp)[ids], scores, 2 * (self.scale * h) ** 2,
            _request(self.source_digest, u, h, denominator),
        )

    def decode(self, ids):
        """Recover [Q,N] uint8 bits or [N] for one ID. Use bounded blocks for large Q."""
        ids = _vertex_ids(ids)
        m = max(self.ranks)
        if (
            ids.ndim > 1
            or ids.dtype.kind not in "iu"
            or (ids.size and (int(ids.min()) < 0 or int(ids.max()) >= max(1, 2 * m)))
        ):
            raise ValueError("invalid vertex IDs")
        j = ids.astype(np.intp, copy=False).reshape(-1, 1)
        r = np.asarray(self.ranks, dtype=np.intp)
        base = np.frombuffer(self.initial, dtype=np.uint8)
        result = np.empty((len(j), len(r)), dtype=np.uint8)
        for start in range(0, len(j), 256):
            block = j[start : start + 256]
            mask = (r > 0) & (r <= block) & (block < r + m)
            np.bitwise_xor(mask, base, out=result[start : start + 256])
        return result if ids.ndim else result[0]


def prepare_geometry(V, c, d, *, offset=0):
    """Solve the structured planar maximization simultaneously for all real t."""
    fast = _integer_polygon(V, c, d, offset)
    if fast is None:
        v, p, q, h, s = _lift(V, c, d, offset)
        source = _source(v, p, q, h, s)
        initial, ranks, lines = _vertices(v, p, q, h, s)
    else:
        initial, ranks, lines, q, s = fast
        source = _source(V, _pair(c), q, _number(offset), s)
    hull = []
    cuts = []
    for m, b, j in _slopes(lines):
        while hull:
            a, y, _ = hull[-1]
            if (
                not cuts
                or (y - b) * cuts[-1].denominator > (m - a) * cuts[-1].numerator
            ):
                cuts.append(Fraction(y - b, m - a))
                break
            hull.pop()
            cuts.pop()
        hull.append((m, b, j))
    return GeometryPath(
        initial, ranks, s, q[0] ** 2 + q[1] ** 2, tuple(hull), tuple(cuts), source
    )


def verify_geometry(V, c, d, path, *, offset=0):
    """Replay the certificate independently of the polygon and envelope builders."""
    try:
        return _verify(V, c, d, path, offset)
    except (ValueError, TypeError, OverflowError, IndexError, ZeroDivisionError):
        return False


def _verify(V, c, d, path, offset):
    if type(path) is not GeometryPath:
        return False
    v, (cx, cy), (dx, dy), h, s = _lift(V, c, d, offset)
    n = len(v)
    if (
        type(path.initial) is not bytes
        or len(path.initial) != n
        or type(path.ranks) is not tuple
        or len(path.ranks) != n
        or type(path.scale) is not int
        or path.scale != s
        or type(path.quadratic) is not int
        or path.quadratic != dx * dx + dy * dy
        or type(path.lines) is not tuple
        or not 1 <= len(path.lines) <= 2 * n
        or type(path.breaks) is not tuple
        or len(path.breaks) + 1 != len(path.lines)
    ):
        return False
    if any(
        type(a) is not Fraction
        or type(a.numerator) is not int
        or type(a.denominator) is not int
        for a in path.breaks
    ):
        return False
    groups = [[] for _ in range(n + 1)]
    for i, ((x, y), bit, r) in enumerate(zip(v, path.initial, path.ranks)):
        if type(r) is not int or not 0 <= r <= n or (r == 0) != (x == 0 and y == 0):
            return False
        if bit != int((y, x) < (0, 0)):
            return False
        groups[r].append(i)
    # Check completeness and strict angular order directly in certificate order.
    prev = None
    g = max(path.ranks)
    for group in groups[1 : g + 1]:
        if not group:
            return False
        axis = None
        for i in group:
            a, b = v[i]
            if path.initial[i]:
                a, b = -a, -b
            if axis is not None and axis[0] * b != axis[1] * a:
                return False
            axis = (a, b)
        if prev is not None and prev[0] * axis[1] <= prev[1] * axis[0]:
            return False
        prev = axis

    # Reconstruct original FM linear terms and pair increments one bit at a
    # time, without forming the squared distance of a generated vertex.
    x = y = 0
    intercept = cx * cx + cy * cy + 2 * h * s
    slope = 2 * (cx * dx + cy * dy)

    def toggle(i, sign):
        nonlocal x, y, intercept, slope
        a, b = v[i]
        intercept += a * a + b * b + 2 * sign * (a * (cx + x) + b * (cy + y))
        slope += 2 * sign * (a * dx + b * dy)
        x += sign * a
        y += sign * b

    for i, bit in enumerate(path.initial):
        if bit:
            toggle(i, 1)
    records = [(slope, intercept)]
    for j in range(1, 2 * g):
        for i in groups[(j - 1) % g + 1]:
            toggle(i, (1 - 2 * path.initial[i]) * (1 if j <= g else -1))
        records.append((slope, intercept))
    slopes = []
    for i, line in enumerate(path.lines):
        if (
            type(line) is not tuple
            or len(line) != 3
            or any(type(a) is not int for a in line)
        ):
            return False
        m, b, j = line
        if not 0 <= j < len(records) or records[j] != (m, b):
            return False
        if i:
            u, w, _ = path.lines[i - 1]
            t = path.breaks[i - 1]
            if m <= u or (i >= 2 and t <= path.breaks[i - 2]) or (m - u) * t != w - b:
                return False
        slopes.append(m)
    # The maximum excess of any omitted line occurs at its bracketing
    # breakpoint. Parallel lines need only the intercept and tie rule.
    for j, (m, b) in enumerate(records):
        i = bisect_left(slopes, m)
        if i == len(slopes):
            return False
        u, w, k = path.lines[i]
        if m == u:
            if (b, -j) > (w, -k):
                return False
        elif i == 0 or (m - u) * path.breaks[i - 1] > w - b:
            return False
    return True


def verify_geometry_batch(V, c, d, path, ts, batch, *, offset=0, denominator=1, bits=None):
    """Check the path, original geometry, ordered request, exact scores and IDs.

    Optional bits must be the canonical uint8 decoding. Public digests detect
    accidental mix-ups, not authorship. Supply trusted original inputs.
    """
    try:
        if type(batch) is not GeometryBatch or not verify_geometry(V, c, d, path, offset=offset):
            return False
        source = _source(*_lift(V, c, d, offset))
        ticks, h = _grid(ts, denominator)
        size = len(ticks)
        if (
            type(path.source_digest) is not bytes or path.source_digest != source
            or type(batch.request_digest) is not bytes
            or batch.request_digest != _request(source, ticks, h, denominator)
            or type(batch.denominator) is not int
            or batch.denominator != 2 * (path.scale * h) ** 2
            or type(batch.ids) is not np.ndarray or batch.ids.shape != (size,)
            or batch.ids.dtype.kind not in "iu"
            or type(batch.numerators) is not np.ndarray or batch.numerators.shape != (size,)
            or batch.numerators.dtype.kind not in "iuO"
        ):
            return False
        # Independently replay rational intersections rather than query's integer cuts.
        for tick, vertex, score in zip(ticks, batch.ids, batch.numerators):
            t = int(tick)
            m, b, expected = path.lines[bisect_right(path.breaks, Fraction(t, h))]
            if int(vertex) != expected or not _is_integer(score):
                return False
            if int(score) != (path.quadratic * t + m * h) * t + b * h * h:
                return False
        if bits is not None:
            if (type(bits) is not np.ndarray or bits.dtype != np.uint8
                    or bits.shape != (size, len(path.ranks))):
                return False
            for start in range(0, size, 256):
                block = slice(start, start + 256)
                if not np.array_equal(bits[block], path.decode(batch.ids[block])):
                    return False
        return True
    except (ValueError, TypeError, OverflowError, IndexError, ZeroDivisionError):
        return False
