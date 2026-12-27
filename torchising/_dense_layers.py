"""Bounded two-band fallback after sparse residual rejection."""

import math
import torch

from ._dense_residual import _finish


@torch.no_grad()
def layered(matrix, field, bits):
    """Internal only. Finalists are validated CPU spin/bit rows."""
    n = len(matrix)
    if not (
        256 <= n <= 8192
        and matrix.shape == (n, n)
        and bits.ndim == 2
        and bits.shape[1] == n
        and 1 <= len(bits) <= 128
    ):
        return None
    if field is not None and field.shape != (n,):
        return None
    if matrix.device.type not in ("cpu", "cuda") or any(
        a.device != matrix.device
        or a.dtype != torch.float64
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
    top = torch.linalg.vector_norm(matrix, ord=math.inf).item()
    if not math.isfinite(top):
        raise ValueError("nonfinite objective")
    power = math.frexp(top)[1]
    if not -800 <= power <= 800:
        return None
    budget = 53 - (n * n - 1).bit_length()
    high = power - budget
    low = high - budget
    x = bits.to(matrix.device, torch.float64)
    totals = x.new_zeros((2, len(x)))
    step = (1 << 19) // n
    for start in range(0, n, step):
        a = matrix[start : start + step]
        # Exact splitting on a normal binary lattice, including halfway cases.
        magic = 1.5 * 2.0 ** (52 + high)
        hi = (a + magic).sub_(magic)
        lo = a - hi
        fine = 1.5 * 2.0 ** (52 + low)
        back = (lo + fine).sub_(fine).add_(hi)
        # Reject any loss, even if a subnormal was flushed on the device.
        words = a.view(torch.int64)
        if not ((words == back.view(torch.int64)) | (words == -(1 << 63))).all().item():
            return None
        for j, block in enumerate((hi, lo)):
            totals[j] += ((x[:, start : start + len(a)] @ block) * x).sum(1)
    coarse, fine = (totals / totals.new_tensor([[2.0**high], [2.0**low]])).tolist()
    out = [((int(u) << budget) + int(v)) << (1074 + low) for u, v in zip(coarse, fine)]
    return _finish(out, bits, field, [])
