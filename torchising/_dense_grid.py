"""Sufficient certificate for exact binary64 signed subset sums."""

import math

import torch

try:
    from ._dense_bins import span as _span
except ImportError:
    _span = None


@torch.no_grad()
def certified(matrix, field):
    """Check the stored coefficients lazily, excluding all constant terms."""
    n = len(matrix)
    if (
        matrix.device.type not in ("cpu", "cuda")
        or matrix.shape != (n, n)
        or not 1 <= n <= 8192
        or (field is not None and field.shape != (n,))
    ):
        return False
    parts = (matrix,) if field is None else (matrix, field)
    if any(
        x.dtype != torch.float64
        or x.device != matrix.device
        or not x.is_contiguous()
        or x.is_neg()
        for x in parts
    ):
        return False

    # Each signed partial sum contains at most count terms, each bounded
    # by 2**power. Every multiple of 2**(power-budget) up to count times
    # that bound has at most 53 significant bits. Keep all nonzeros normal.
    count = n * n + (n if field is not None else 0)
    budget = 53 - (count - 1).bit_length()
    if _span is not None and matrix.device.type == "cpu":
        ranges = [_span(x.detach().numpy()) for x in parts]
        if None in ranges:
            return False
        if field is not None and ranges[1][0] == -2048:
            budget = 53 - (n * n - 1).bit_length()
        top = max(r[0] for r in ranges)
        bottom = min(r[1] for r in ranges)
        return top != -2048 and top + 1 - bottom <= budget
    if matrix.is_cuda and n >= 4:
        limits = [torch.linalg.vector_norm(x, ord=math.inf).item() for x in parts]
    else:
        limits = torch.stack([y for x in parts for y in torch.aminmax(x)]).tolist()
    if not all(map(math.isfinite, limits)):
        return False
    if field is not None and not any(limits[1:] if len(limits) == 2 else limits[2:]):
        # The per-word bit check below still rejects a flushed tiny field.
        budget = 53 - (n * n - 1).bit_length()
    largest = max(map(abs, limits))
    if not 2.0**-850 <= largest <= 2.0**900:
        return False
    power = math.frexp(largest)[1]
    unit = 2.0 ** (power - budget)
    scale = 1.0 / unit
    ok = torch.ones((), device=matrix.device, dtype=torch.bool)
    for x in parts:
        for block in x.view(-1).split(1 << 21):
            # Compare *bits* so flushing a subnormal cannot certify it.
            if matrix.is_cuda and n >= 4:
                magic = 1.5 * 2.0**52 * unit
                back = block.add(magic).sub_(magic)
                words = block.view(torch.int64)
                ok = (
                    ok
                    & ((back.view(torch.int64) == words) | (words == -(1 << 63))).all()
                )
            else:
                back = block.mul(scale).round_().mul_(unit)
                ok.logical_and_(
                    (back.view(torch.int64) == block.view(torch.int64)).all()
                )
    return bool(ok)
