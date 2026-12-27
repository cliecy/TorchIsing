"""Screen FP64 dense finalists and stream ambiguous scores in binary64 units."""

import math
from fractions import Fraction

import numpy as np
import torch

try:
    from ._dense_bins import bins as _native_bins
except ImportError:
    _native_bins = None

_UNIT = 1 << 1074
_BLOCK = 1 << 18


def _units(values):
    """Sum at most 2**18 doubles as an integer multiple of 2**-1074."""
    if values.dtype != np.float64 or values.size > _BLOCK:
        raise ValueError("invalid exact block")
    if _native_bins is not None and values.size >= 1024 and values.flags.aligned:
        return sum(
            ((hi << 27) + lo) << max(0, e - 1)
            for e, hi, lo in _native_bins(values.ravel())
        )
    words = values.ravel().view(np.uint64)
    exp = ((words >> 52) & 2047).astype(np.intp)
    if (exp == 2047).any():
        raise ValueError("nonfinite objective")
    mant = (words & ((1 << 52) - 1)) | ((exp != 0).astype(np.uint64) << 52)
    sign = 1.0 - 2.0 * (words >> 63)
    # Each signed bin adds at most 2**18 integers smaller than 2**27.
    # Even the absolute sum fits exactly in binary64. No floating carry.
    hi = np.bincount(exp, weights=sign * (mant >> 27))
    lo = np.bincount(exp, weights=sign * (mant & ((1 << 27) - 1)))
    return sum(
        ((int(hi[e]) << 27) + int(lo[e])) << max(0, int(e) - 1)
        for e in np.flatnonzero((hi != 0) | (lo != 0))
    )


class ExactDense:
    """Only retain references to the prepared coefficients."""

    unit = _UNIT

    def __init__(self, matrix, field, offset):
        self.n = n = len(matrix)
        if not 1 <= n <= 8192 or matrix.shape != (n, n):
            raise ValueError("expected square 1..8192 matrix")
        self.matrix = matrix
        self.field = field
        self.offset = int(Fraction(offset.item()) * _UNIT)

    def _score(self, candidates, active=None):
        if candidates.ndim != 2 or candidates.shape[1] != self.n or not len(candidates):
            raise ValueError("invalid candidate shape")
        x = candidates.cpu()
        if (
            x.is_complex()
            or not ((x == 1) | (x == (-1 if self.field is not None else 0))).all()
        ):
            raise ValueError("invalid candidate")
        x = x.to(torch.int8)
        bits = x.numpy()
        totals = [0] * len(x)
        if self.field is not None:
            h = self.field.detach().cpu().numpy()
            totals = [_units(h * s) for s in bits]
        step = _BLOCK // self.n
        rows = self.n if active is None else len(active)
        for start in range(0, rows, step):
            section = slice(start, start + step)
            if active is None:
                block = self.matrix[section]
            else:
                section = active[section]
                idx = torch.as_tensor(section, device=self.matrix.device)
                block = self.matrix.index_select(0, idx)
            a = block.detach().cpu().numpy()
            # Sparse padding need not be expanded into exponent buckets.
            if np.count_nonzero(a) * 8 < a.size:
                i, j = a.nonzero()
                if not i.size:
                    continue
                v = a[i, j]
                for k, s in enumerate(bits):
                    totals[k] += _units(v * s[section][i] * s[j])
            else:
                for k, s in enumerate(bits):
                    totals[k] += _units(a * s[section, None] * s)
        return x, totals

    def best(self, candidates, maximize):
        x, totals = self._score(candidates)
        idx = (max if maximize else min)(range(len(x)), key=totals.__getitem__)
        return x[idx].clone(), totals[idx]

    def value(self, key):
        try:
            return (key + self.offset) / _UNIT
        except OverflowError as exc:
            raise ValueError("nonfinite objective") from exc


class ScreenedDense:
    """Compare the current pool and the incumbent in one unbiased scale."""

    def __init__(self, matrix, field, offset, mass, diagonal=None, row_mass=None):
        if not math.isfinite(mass) or not math.isfinite(offset.item()):
            raise ValueError("nonfinite coefficient mass or offset")
        self.matrix = matrix
        self.field = field
        self.symmetric = field is not None and not field.any().item()
        self.offset = offset
        self.constant = Fraction(offset.item())
        if diagonal is not None:
            self.constant += Fraction(_units(diagonal.detach().cpu().numpy()), _UNIT)
        self.bias = float(self.constant)
        # A non-representable trace + offset must not round before adding
        # the finalist. With an exact bias the ordinary FP64 add suffices.
        self._rounded_bias = diagonal is not None and self.constant != self.bias
        self.exact = None
        self.promotions = 0
        self.certifications = 0
        self.residuals = 0
        self.selective = False
        self.isolated = 0
        self._last = {}
        self.owned = False
        self._snapshot_keys = None
        n = len(matrix)
        self.row_mass = row_mass
        self.relative = 16 * n * math.ulp(1.0)
        self.floor = n * n * math.ulp(0.0)
        self.radius = self.relative * mass + self.floor
        self.small = max(self.radius, 2**-26 * mass)
        self.force = n <= 8 or mass >= 2**45
        self.zero = mass == 0

    def best(self, candidates, maximize, prior=None):
        spin = self.field is not None
        y = candidates.double()
        scores = ((y @ self.matrix) * y).sum(1)
        if spin:
            scores.add_((y * self.field).sum(1))
        valid = ((y == 1) | (y == (-1 if spin else 0))).all()
        scores = scores.masked_fill(~valid, float("nan")).tolist()
        if self.selective and not self.force and all(map(math.isfinite, scores)):
            # Only discard rows when one score interval is isolated. Equal
            # strings (including zero-field reversals) cannot be isolated
            # from each other within the screen's error envelope.
            choose = max if maximize else min
            values = scores.copy() if prior is None else [float(prior[1]), *scores]
            key = choose(values)
            idx = values.index(key)
            values.pop(idx)
            if (not values or abs(key - choose(values)) > 4 * self.radius) and min(
                abs(key), abs(key + self.bias)
            ) > self.small:
                if prior is not None and idx == 0:
                    bits, key = prior[0].clone(), prior[1]
                else:
                    bits = candidates[idx - int(prior is not None)].to(
                        device="cpu", dtype=torch.int8, copy=True
                    )
                if candidates.is_cuda:
                    torch.cuda.synchronize(candidates.device)
                self.isolated += 1
                return bits, key
        x = candidates.to(device="cpu", dtype=torch.int8)
        if candidates.is_cuda:
            torch.cuda.synchronize(candidates.device)
        if not all(map(math.isfinite, scores)):
            raise ValueError("invalid candidate or nonfinite objective")

        def identity(s):
            return (-s if self.symmetric and s[0] < 0 else s).tobytes()

        rows = {}
        if prior is not None:
            rows[identity(prior[0].numpy())] = prior
        for i, s in enumerate(x.numpy()):
            rows.setdefault(identity(s), (x[i], scores[i]))
        choose = max if maximize else min
        winner, key = choose(rows.values(), key=lambda pair: pair[1])
        near = [
            bits
            for bits, score in rows.values()
            if abs(float(score) - float(key)) <= 2 * self.radius
        ]
        if self.zero or (
            len(near) == 1
            and (
                isinstance(key, Fraction)
                or (not self.force and min(abs(key), abs(key + self.bias)) > self.small)
            )
        ):
            return winner.clone(), key
        # QUBO zero bits remove whole rows. Tighten the conservative
        # interval only for a would-be promotion, without reading Q again.
        active = None
        if self.row_mass is not None and len(self.matrix) > 8:
            masses = self.row_mass.cpu().numpy()
            # An exactly zero absolute row sum certifies an empty row.
            if np.count_nonzero(masses) * 8 < len(masses):
                active = np.flatnonzero(masses)
            selected = winner.numpy() @ masses
            radius = self.relative * selected + self.floor
            near = [
                bits
                for bits, score in rows.values()
                if abs(float(score) - float(key))
                <= radius + self.relative * (bits.numpy() @ masses) + self.floor
            ]
            if len(near) == 1 and (
                selected == 0
                or (
                    selected < 2**45
                    and min(abs(key), abs(key + self.bias))
                    > max(radius, 2**-26 * selected)
                )
            ):
                return winner.clone(), key
        if self.exact is None:
            self.exact = ExactDense(self.matrix, self.field, self.offset)
        # Only cache promoted keys, never approximate scores or incumbents.
        # Keep at most one shortlist. Re-evaluate ties in current order.
        ids = [identity(bits.numpy()) for bits in near]
        stamp = None
        if self.owned:
            stamp = self._stamp()
            saved = self._snapshot_keys
            values = (
                saved[1].copy()
                if stamp is not None and saved and stamp == saved[0]
                else {}
            )
        else:
            values = self._last.copy()
        missing = [i for i, name in enumerate(ids) if name not in values]
        on_grid = False
        if missing:
            self.promotions += 1
            from ._dense_grid import certified

            on_grid = active is None and certified(self.matrix, self.field)
            if on_grid:
                # Preserve exact key units, shortlist order, and the separate
                # Fraction constant. No comparison of biased rounded values.
                self.certifications += 1
                integers = [int(Fraction(rows[ids[i]][1]) * _UNIT) for i in missing]
            else:
                pool = torch.stack([near[i] for i in missing])
                integers = None
                # Native CPU bins avoid an extra pass for small pools.
                small_native = (
                    self.matrix.device.type == "cpu"
                    and _native_bins is not None
                    and len(pool) < 4
                )
                if active is None and len(self.matrix) >= 256 and not small_native:
                    from ._dense_residual import score

                    integers = score(self.matrix, self.field, pool, split_terms=True)
                    if integers is None:
                        from ._dense_layers import layered

                        integers = layered(self.matrix, self.field, pool)
                if integers is None:
                    _, integers = self.exact._score(pool, active)
                else:
                    self.residuals += 1
                    on_grid = True
            values.update((ids[i], v) for i, v in zip(missing, integers))
        if self.owned:
            if stamp is not None and stamp == self._stamp():
                self._snapshot_keys = (
                    stamp,
                    {name: values[name] for name in ids[:128]},
                )
        else:
            self._last = {} if on_grid else {name: values[name] for name in ids[:128]}
        idx = choose(range(len(ids)), key=lambda i: values[ids[i]])
        return near[idx].clone(), Fraction(values[ids[idx]], _UNIT)

    def _stamp(self):
        import threading

        tensors = (self.matrix,) if self.field is None else (self.matrix, self.field)
        if any(t.is_inference() for t in tensors):
            return None
        device = self.matrix.device
        stream = (
            torch.cuda.current_stream(device).cuda_stream
            if device.type == "cuda"
            else None
        )
        return (
            threading.get_ident(),
            device,
            stream,
            tuple((id(t), t.data_ptr(), t._version) for t in tensors),
        )

    def value(self, key):
        try:
            value = (
                float(self.constant + Fraction(key))
                if self._rounded_bias or isinstance(key, Fraction)
                else key + self.bias
            )
        except OverflowError as exc:
            raise ValueError("nonfinite objective") from exc
        if not math.isfinite(value):
            raise ValueError("nonfinite objective")
        return value
