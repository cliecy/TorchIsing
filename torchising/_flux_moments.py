"""Tiled pricing proposals and FP64 factor summaries for Ridge."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n", "g"])
def moments(
    V, D, C, Y, S, U, T, n, g, k: tl.constexpr, h: tl.constexpr, L: tl.constexpr
):
    p = tl.program_id(0)
    b = p // g
    i = (p % g) * L + tl.arange(0, L)
    j = tl.arange(0, h)
    v = tl.load(
        V + (b * n + i[:, None]) * k + j[None, :],
        (i[:, None] < n) & (j[None, :] < k),
        0.0,
    )
    y = tl.load(Y + b * k + j, j < k, 0.0)
    c = tl.load(C + b * n + i, i < n, 0.0)
    d = tl.load(D + b * n + i, i < n, 0.0)
    t = tl.load(T + b)
    x = tl.sigmoid(-(c + tl.sum(v * y[None, :], 1)) / t)
    tl.store(S + p * k + j, tl.sum(x[:, None] * v, 0), j < k)
    tl.store(U + p, tl.sum(x * (1.0 - x) * d, 0))


@triton.jit(do_not_specialize=["n", "g"])
def diag_mass(V, D, M, n, g, k: tl.constexpr, h: tl.constexpr, L: tl.constexpr):
    p = tl.program_id(0)
    b = p // g
    i = (p % g) * L + tl.arange(0, L)
    j = tl.arange(0, h)
    v = tl.load(
        V + (b * n + i[:, None]) * k + j[None, :],
        (i[:, None] < n) & (j[None, :] < k),
        0.0,
    ).to(tl.float64)
    tl.store(D + b * n + i, tl.sum(v * v, 1) * 0.5, i < n)
    tl.store(M + p * k + j, tl.sum(tl.abs(v), 0), j < k)
