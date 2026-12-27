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
def score(matrix, field, bits):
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
    # Only a proposal: each entry is checked below. Use a robust scale
    # so isolated large coefficients cannot dictate the common grid.
    sample = matrix[:: max(1, n // 128), :: max(1, n // 128)].abs()
    peak = sample.cpu().amax(1).median().item()
    power = max(-800, min(800, math.frexp(peak)[1] + 1))
    budget = 53 - (n * n + n - 1).bit_length()
    shift = power - budget
    unit = 2.0**shift
    bound_bits = (1023 + power) << 52
    exceptions = []

    def split(block, start, linear):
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
        if count + len(exceptions) > _LIMIT:
            return None
        if not count:
            return block
        # Avoid the first-use CUDA nonzero path. Copy at most one MiB.
        for index in np.flatnonzero(bad.cpu().numpy()):
            i, j = divmod(int(index), n)
            word = words[i, j].item()
            exceptions.append((None if linear else i + start, j, _integer(word)))
        return block.masked_fill(bad, 0.0)

    x = bits.to(matrix.device, torch.float64)
    totals = x.new_zeros(len(x))
    step = (1 << 20) // n
    for start in range(0, n, step):
        a = split(matrix[start : start + step], start, False)
        if a is None:
            return None
        totals += ((x[:, start : start + len(a)] @ a) * x).sum(1)
    if field is not None:
        h = split(field.view(1, n), 0, True)
        if h is None:
            return None
        totals += (x * h).sum(1)
    out = [int(v) << (1074 + shift) for v in (totals / unit).tolist()]
    rows = bits.to(torch.int8).numpy()
    for k, row in enumerate(rows):
        for i, j, value in exceptions:
            out[k] += value * int(row[j]) * (1 if i is None else int(row[i]))
    return out
