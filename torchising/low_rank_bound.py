"""Opt-in, CPU, exact dyadic certificates for binary FM minimization."""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch


@dataclass(frozen=True)
class Bound:
    """One problem. -1 in fixed denotes undecided. root precedes tree search."""

    bits: tuple[int, ...]
    y: tuple[float, ...]
    dual: Fraction
    lower: Fraction
    upper: Fraction
    fixed: tuple[int, ...]
    root: tuple[int, ...]
    screen: bool
    nodes: int

    @property
    def optimal(self):
        return self.lower == self.upper

    @property
    def gap(self):
        return self.upper - self.lower


def _array(value):
    # Converting a subnormal float32 with flush-to-zero enabled could
    # silently change a coefficient. Decline this process mode.
    if np.array([1], dtype=np.uint32).view(np.float32).astype(np.float64)[0] == 0:
        raise ValueError("proof requires IEEE gradual underflow")
    return _checked_array(value)


def _checked_array(value):
    # No array inference across mixed types until every leaf has passed
    # its own lossless conversion, including scalar arrays and tensors.
    if isinstance(value, (tuple, list)):
        return np.asarray([_checked_array(t) for t in value], dtype=np.float64)
    if isinstance(value, torch.Tensor):
        if value.is_complex() or value.is_quantized or value.layout != torch.strided:
            raise ValueError("expected dense real tensor")
        value = value.detach().cpu().resolve_neg()
        if value.is_floating_point():
            value = value.double()
        value = value.numpy()
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError("masked inputs are unsupported")
    if isinstance(value, np.ndarray) and value.dtype.kind == "O":
        if value.ndim == 0:
            return _checked_array(value.item())
        return np.asarray([_checked_array(t) for t in value], dtype=np.float64)
    if type(value) not in (int, float, bool) and not isinstance(
        value, (np.generic, np.ndarray)
    ):
        raise ValueError("unsupported proof input")
    if type(value) is int and abs(value) > 2**53:
        raise ValueError("integer outside the exact input range")
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or a.dtype.itemsize > 8 or not np.isfinite(a).all():
        raise ValueError("finite real coefficients up to binary64 required")
    if (
        a.dtype.kind in "ui"
        and a.size
        and (int(a.min()) < -(2**53) or int(a.max()) > 2**53)
    ):
        raise ValueError("integer outside the exact input range")
    return a.astype(np.float64, copy=False)


def _rows(V, w, offset, bits, y):
    v, c, bias = map(_array, (V, w, offset))
    if v.ndim not in (2, 3) or not v.size or c.shape != v.shape[:-1]:
        raise ValueError("expected V [...,N,K], w [...,N] with at most one batch axis")
    batch = v.shape[:-2]
    if bias.shape not in ((), batch):
        raise ValueError("expected scalar or one offset per row")
    x = None if bits is None else _array(bits)
    if x is not None and (x.shape != c.shape or not np.isin(x, [0, 1]).all()):
        raise ValueError("expected binary bits matching w")
    d = None if y is None else _array(y)
    if d is not None and d.shape != (*batch, v.shape[-1]):
        raise ValueError("expected y [...,K]")
    data = []
    for index in np.ndindex(batch):
        data.append(
            (
                v[index],
                c[index],
                Fraction(float(bias[index] if bias.ndim else bias)),
                None if x is None else x[index].astype(bool),
                None if d is None else d[index],
            )
        )
    return batch, data


def _exponents(a):
    return ((a.view(np.uint64) >> 52) & 2047).astype(np.int32)


def _power(a):
    # Normal significands carry 52 fraction bits. Subnormals use 2**-1074.
    e = _exponents(a)
    return max(
        0,
        1075
        - int(np.maximum(1, e).min(where=a.view(np.uint64) << 1 != 0, initial=1075)),
    )


def _integers(a, power):
    raw = a.view(np.uint64)
    e = _exponents(a)
    m = ((raw & ((1 << 52) - 1)) | ((e != 0).astype(np.uint64) << 52)).astype(np.int64)
    m[raw >> 63 != 0] *= -1
    shifts = np.maximum(1, e) + power - 1075
    shifts[m == 0] = 0
    # Object arithmetic from this point uses unbounded Python integers.
    return m.astype(object) << shifts.astype(object)


def _blocks(n, size):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


class _Exact:
    def __init__(self, v, w, y, offset, block):
        self.v, self.y, self.offset, self.block = v, y, offset, block
        self.p = max(
            _power(y),
            (_power(w) + 1) // 2,
            max(_power(v[s]) for s in _blocks(len(w), block)),
        )
        self.unit = 1 << (2 * self.p + 1)
        self.t = _integers(y, self.p)
        self.m = np.empty(len(w), object)
        for s in _blocks(len(w), block):
            a = _integers(v[s], self.p)
            self.m[s] = _integers(w[s], 2 * self.p + 1) + (a * (2 * self.t - a)).sum(1)
        self.preferred = self.m < 0
        self._gaps = {}
        self.dual = offset + Fraction(
            sum(self.m[self.preferred]) - self.t @ self.t, self.unit
        )

    def residual(self, x):
        z = -self.t
        for s in _blocks(len(x), self.block):
            if x[s].any():
                z = z + _integers(self.v[s][x[s]], self.p).sum(0)
        return z

    def gap(self, x):
        # Only a constant number of retained proposals per instance.
        key = np.packbits(x).tobytes()
        if key not in self._gaps:
            z = self.residual(x)
            self._gaps[key] = sum(abs(self.m[x != self.preferred])) + z @ z
        return self._gaps[key]

    def free(self, gap, screen):
        return abs(self.m) <= gap if screen else np.ones(len(self.m), bool)


def _tree(model, x, budget, screen, limit):
    """Reverse-cost and affordable projection box lower bounds in integer units."""
    best = x.copy()
    gap = model.gap(x)
    free = model.free(gap, screen)
    ids = np.flatnonzero(free)
    nodes = 0
    complete = not gap or not len(ids)
    if not complete and budget and len(ids) <= limit:
        # Enumerate deviations from preferred bits in increasing cost order.
        ids = ids[np.argsort(abs(model.m[ids]), kind="stable")]
        price = abs(model.m[ids]).tolist()
        steps = _integers(model.v[ids], model.p)
        steps[model.preferred[ids]] *= -1
        lo = np.zeros((len(ids) + 1, steps.shape[1]), object)
        hi = lo.copy()
        lo[1:] = np.minimum(steps, 0).cumsum(0)
        hi[1:] = np.maximum(steps, 0).cumsum(0)
        work = model.preferred.copy()

        def visit(i, cost, z):
            nonlocal best, gap, nodes
            if nodes >= budget:
                return False
            nodes += 1
            value = cost + z @ z
            if value < gap:
                gap, best = value, work.copy()
            stop = bisect_left(price, gap - cost, i)
            if stop <= i:
                return True
            # No improvement can involve even one more expensive deviation.
            dist = np.maximum(np.maximum(z + lo[stop] - lo[i], hi[i] - hi[stop] - z), 0)
            if cost + price[i] + dist @ dist >= gap:
                return True
            for j in range(i, stop):
                if cost + price[j] >= gap:
                    break
                work[ids[j]] ^= True
                if not visit(j + 1, cost + price[j], z + steps[j]):
                    return False
                work[ids[j]] ^= True
            return True

        complete = visit(0, 0, model.residual(work))
    free = model.free(gap, screen)
    upper = model.dual + Fraction(gap, model.unit)
    fixed = np.where(free, -1, model.preferred).tolist()
    return Bound(
        tuple(best.astype(int).tolist()),
        tuple(model.y.tolist()),
        model.dual,
        upper if complete or not free.any() else model.dual,
        upper,
        tuple(fixed),
        tuple(x.astype(int).tolist()),
        screen,
        nodes,
    )


def _limits(block, nodes, width, screen):
    if (
        any(type(z) is not int for z in (block, nodes, width))
        or block <= 0
        or not 0 <= nodes <= 10**7
        or not 0 <= width <= 128
        or type(screen) is not bool
    ):
        raise ValueError("invalid block, node, residual or screening setting")


def bound_low_rank(V, w, bits, *, offset=0, y=None, block_size=2048):
    """Exact bounds for specified bits. Defaults to y=0. No search."""
    _limits(block_size, 0, 0, True)
    if bits is None:
        raise ValueError("bits required")
    batch, rows = _rows(V, w, offset, bits, y)
    out = []
    for v, c, b, x, d in rows:
        if d is None:
            d = np.zeros(v.shape[-1])
        out.append(_tree(_Exact(v, c, d, b, block_size), x, 0, True, 0))
    return tuple(out) if batch else out[0]


def verify_low_rank_bound(
    V, w, certificate, *, offset=0, block_size=2048, node_limit=100000
):
    """Replay the integer certificate including tree work, under a local cap."""
    _limits(block_size, node_limit, 0, True)
    batch, rows = _rows(V, w, offset, None, None)
    certs = certificate if batch else (certificate,)
    if type(certs) is not tuple or len(certs) != len(rows):
        return False
    for (v, c, b, _, _), r in zip(rows, certs):
        if (
            type(r) is not Bound
            or type(r.nodes) is not int
            or not 0 <= r.nodes <= node_limit
            or type(r.screen) is not bool
            or any(type(z) is not Fraction for z in (r.lower, r.upper, r.dual))
            or type(r.y) is not tuple
            or len(r.y) != v.shape[1]
            or any(type(z) is not float or not np.isfinite(z) for z in r.y)
            or any(
                type(z) is not tuple
                or len(z) != len(c)
                or any(type(t) is not int or t not in (0, 1) for t in z)
                for z in (r.bits, r.root)
            )
            or type(r.fixed) is not tuple
            or len(r.fixed) != len(c)
            or any(type(t) is not int or t not in (-1, 0, 1) for t in r.fixed)
        ):
            return False
        model = _Exact(v, c, np.asarray(r.y), b, block_size)
        if r != _tree(model, np.array(r.root, bool), r.nodes, r.screen, 128):
            return False
    return True


def _dual(v, c, initial, rounds):
    # Huber smoothing of the negative part. A small Newton system only
    # uses fractional rows. Backtrack against the smoothed dual.
    y = initial.copy()
    best = y
    value = -np.inf
    scale = max(np.mean(abs(c)), np.mean(np.einsum("ij,ij->i", v, v)), 1.0e-100)
    for t in range(rounds + 1):
        temp = scale * 0.5 ** (1 + t // 3)
        m = c + v @ y
        d = np.minimum(0, m).sum() - 0.5 * (y @ y)
        if d > value:
            value, best = d, y
        if t == rounds:
            break
        p = np.clip(0.5 - m / temp, 0.0, 1.0)
        grad = p @ v - y
        a = v[(p > 0) & (p < 1)]
        if v.shape[1] < min(len(v), 65):
            step = np.linalg.solve(np.eye(v.shape[1]) + (a.T @ a) / temp, grad)
        else:
            step = grad / (1 + np.einsum("ij,ij->", a, a) / temp)
        old = p @ (m + 0.5 * temp * (p - 1)) - 0.5 * (y @ y)
        delta = v @ step
        for i in range(12):
            alpha = 2.0 ** (-i)
            z = y + alpha * step
            h = m + alpha * delta
            q = np.clip(0.5 - h / temp, 0.0, 1.0)
            if q @ (h + 0.5 * temp * (q - 1)) - 0.5 * (z @ z) >= old:
                y = z
                break
    if not np.isfinite(best).all():
        raise FloatingPointError
    return best


def _prefix(v, w, margin, block):
    order = margin.argsort(kind="stable")
    z = np.zeros(v.shape[1])
    costs = w[order].copy()
    for s in _blocks(len(w), block):
        a = v[order[s]]
        sums = a.cumsum(0)
        costs[s] += a @ z
        costs[s][1:] += np.einsum("ij,ij->i", a[1:], sums[:-1])
        z += sums[-1]
    last = costs.cumsum().argmin()
    x = np.zeros(len(w), bool)
    x[order[: last + 1]] = True
    return x


def _polish(v, c, x, free, rounds, joint):
    # Score each anchor against every residual partner in one matrix-vector
    # product. A pair may improve even when neither endpoint can move alone.
    ids = np.flatnonzero(free)
    if not len(ids):
        return x
    a = v[ids]
    norm = 0.5 * np.einsum("ij,ij->i", a, a)
    x = x.copy()
    for _ in range(rounds):
        sign = 1.0 - 2.0 * x[ids]
        single = sign * (c[ids] + a @ (x @ v)) + norm
        i = int(single.argmin())
        delta, move = single[i], [i]
        if joint and len(ids) > 1:
            count = min(8, len(ids))
            for h in np.argpartition(single, count - 1)[:count]:
                pair = single + single[h] + sign[h] * sign * (a @ a[h])
                pair[h] = np.inf
                j = int(pair.argmin())
                if pair[j] < delta:
                    delta, move = pair[j], [h, j]
        if delta >= 0:
            break
        x[ids[move]] ^= True
    return x


def _solve(v, w, b, x, y, block, rounds, polish, joint, screen, nodes, width):
    initial = np.zeros(v.shape[1]) if y is None else y
    d = initial
    proposals = [np.zeros(len(w), bool)]
    if x is not None:
        proposals.insert(0, x)
    # Numerical failure only removes optional proposals.
    c = None
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        try:
            c = w - 0.5 * np.einsum("ij,ij->i", v, v)
            if not np.isfinite(c).all():
                raise FloatingPointError
            d = _dual(v, c, initial, rounds)
            proposals.append(_prefix(v, w, c + v @ d, block))
        except (FloatingPointError, np.linalg.LinAlgError):
            c = None
        model = _Exact(v, w, d, b, block)
        proposals.append(model.preferred)
        root = min(proposals, key=model.gap)
        if polish and c is not None:
            free = model.free(model.gap(root), screen)
            try:
                candidate = _polish(v, c, root, free, polish, joint)
                if model.gap(candidate) < model.gap(root):
                    root = candidate
            except FloatingPointError:
                pass
    return _tree(model, root, nodes, screen, width)


def solve_low_rank_bound(
    V,
    w,
    *,
    offset=0,
    warm_start=None,
    y=None,
    rounds=30,
    polish=12,
    joint=True,
    screen=True,
    block_size=2048,
    node_limit=100000,
    residual_limit=64,
):
    """Minimize a binary FM on CPU with exact bounds and optional residual proof.

    Returns Bound or a tuple for batched factors. Set rounds=0 to use the
    supplied dual unchanged, polish=0 to skip local search, node_limit=0
    to disable branching. A positive gap is inconclusive.
    """
    _limits(block_size, node_limit, residual_limit, screen)
    if (
        type(rounds) is not int
        or not 0 <= rounds <= 256
        or type(polish) is not int
        or not 0 <= polish <= 10000
        or type(joint) is not bool
    ):
        raise ValueError("invalid dual or refinement settings")
    batch, rows = _rows(V, w, offset, warm_start, y)
    out = [
        _solve(
            *row, block_size, rounds, polish, joint, screen, node_limit, residual_limit
        )
        for row in rows
    ]
    return tuple(out) if batch else out[0]
