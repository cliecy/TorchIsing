"""Steepest single-bit descent on dense replica incumbents.

The returned move count is work done over all replicas. It includes flips of
replicas whose rescored endpoint was not strictly better and was discarded.
"""

import torch


def improve(x, a, w, sign, limit, backend):
    b, r, n = x.shape
    z = x @ a
    before = (x * z).sum(-1)
    y = x.clone()
    moves = torch.zeros((b, r), device=x.device, dtype=torch.int32)
    if backend == "triton":
        from .fused import descend

        with torch.cuda.device(x.device):
            descend[(b * r,)](
                y,
                z,
                a,
                w,
                moves,
                n,
                r,
                sign,
                1 << (n - 1).bit_length(),
                limit,
                num_warps=4 if n <= 4096 else 8,
            )
    else:
        rows = torch.arange(b, device=x.device)[:, None]
        for _ in range(limit):
            d = 1 - 2 * y
            gains = sign * (2 * d * z + w[:, None, :])
            value, i = gains.max(-1)
            active = value > 0
            if not active.any():
                break
            moves += active
            change = d.gather(2, i[..., None]) * active[..., None]
            z += change * a[rows, i]
            y.scatter_add_(2, i[..., None], change)
    after = (y * (y @ a)).sum(-1)
    better = sign * (after - before) > 0
    return (
        torch.where(better[..., None], y, x),
        torch.where(better, after, before),
        int(moves.sum()),
    )
