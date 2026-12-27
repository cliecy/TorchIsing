"""Exact grid plus sparse exceptions for promoted dense candidates."""

import math
import numpy as np
import torch

_LIMIT = 64


def _integer(word):
    """Return the exact signed binary64 word in units of 2**-1074."""
    exp = (word >> 52) & 2047
    if exp == 2047:
        raise ValueError("nonfinite objective")
    mant = (word & ((1 << 52) - 1)) | (int(exp != 0) << 52)
    return (-mant if word < 0 else mant) << max(0, exp - 1)


@torch.no_grad()
def score(matrix, field, bits, *, split_terms=False):
    """Return integer keys or None. Input bits are validated CPU finalists."""
    n = len(matrix)
    if (
        not 1 <= n <= 8192
        or matrix.shape != (n, n)
        or bits.ndim != 2
        or bits.shape[1] != n
        or not 1 <= len(bits) <= 128
    ):
        return None
    if field is not None and field.shape != (n,):
        return None
    if matrix.device.type not in ("cpu", "cuda") or any(
        a.dtype != torch.float64
        or a.device != matrix.device
        or not a.is_contiguous()
        or a.is_neg()
        for a in (matrix, field)
        if a is not None
    ):
        return None
    if (
        bits.device.type != "cpu"
        or bits.is_complex()
        or not ((bits == 1) | (bits == (-1 if field is not None else 0))).all()
    ):
        raise ValueError("invalid candidate")
    if split_terms:
        from ._dense_grid import certified

        if field is not None and certified(matrix, None):
            # Recompute without the field. Its rounded addition cannot
            # be undone by subtraction from the preliminary score.
            x = bits.to(matrix.device, torch.float64)
            main = ((x @ matrix) * x).sum(1)
            out = [_integer(v) for v in main.view(torch.int64).tolist()]
            return _finish(out, bits, field, [])
    # Scale is only a proposal. Check every word, including outliers.
    sample = matrix[:: max(1, n // 128), :: max(1, n // 128)].abs()
    peak = sample.cpu().amax(1).median().item()
    power = max(-800, min(800, math.frexp(peak)[1] + 1))
    if split_terms:
        top = torch.linalg.vector_norm(matrix, ord=math.inf).item()
        if not math.isfinite(top):
            raise ValueError("nonfinite objective")
        if peak == 0 or top <= 8 * peak:
            power = max(-800, min(800, math.frexp(top)[1]))
    budget = 53 - (n * n + (0 if split_terms else n) - 1).bit_length()
    shift = power - budget
    unit = 2.0**shift
    bound_bits = (1023 + power) << 52
    exceptions = []
    remaining = 4096 if split_terms else _LIMIT

    def split(block, start, linear):
        nonlocal remaining
        words = block.view(torch.int64)
        outside = (words & ((1 << 63) - 1)) > bound_bits
        back = block.masked_fill(outside, 0.0)
        if block.is_cuda and n >= 4:
            magic = 1.5 * 2.0**52 * unit
            back.add_(magic).sub_(magic)
        else:
            back.mul_(1.0 / unit).round_().mul_(unit)
        bad = (words != back.view(torch.int64)) & (words != -(1 << 63))
        count = bad.sum().item()
        if count > remaining:
            return None
        remaining -= count
        if not count:
            return block
        ids = np.flatnonzero(bad.cpu().numpy())
        index = torch.from_numpy(ids.astype(np.int64, copy=False)).to(block.device)
        values = words.flatten().index_select(0, index).cpu().numpy()
        exceptions.append((None if linear else start + ids // n, ids % n, values))
        return block.masked_fill(bad, 0.0)

    x = bits.to(matrix.device, torch.float64)
    totals = x.new_zeros(len(x))
    step = (1 << 20) // n
    for start in range(0, n, step):
        a = split(matrix[start : start + step], start, False)
        if a is None:
            return None
        totals += ((x[:, start : start + len(a)] @ a) * x).sum(1)
    if field is not None and not split_terms:
        h = split(field.view(1, n), 0, True)
        if h is None:
            return None
        totals += (x * h).sum(1)
    out = [int(v) << (1074 + shift) for v in (totals / unit).tolist()]
    return _finish(out, bits, field if split_terms else None, exceptions)


def _finish(out, bits, field, exceptions):
    from ._dense_exact import _units

    # Use sign bits, not floating multiplication, even for subnormals.
    if field is not None:
        words = field.view(torch.int64).cpu().numpy()
        ids = np.flatnonzero(words & ((1 << 63) - 1))
        if len(ids):
            exceptions.append((None, ids, words[ids]))
    rows = bits.to(torch.int8).numpy()
    for i, j, words in exceptions:
        for k, row in enumerate(rows):
            signs = row[j] if i is None else row[i] * row[j]
            signed = np.where(
                signs == 0, 0, words ^ ((signs < 0).astype(np.int64) << 63)
            )
            out[k] += _units(signed.view(np.float64))
    return out
