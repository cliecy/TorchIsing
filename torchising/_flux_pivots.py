"""Restricted gain maintenance. One independent trajectory per CTA."""

import triton
import triton.language as tl


@triton.jit
def pivot(X, H, G, Best, R: tl.constexpr, M: tl.constexpr, Steps: tl.constexpr):
    p = tl.program_id(0)
    j = tl.arange(0, M)
    row = p * M + j
    gram = G + (p // R) * M * M
    d = tl.load(gram + j * M + j)
    x = tl.load(X + row)
    h = tl.load(H + row)
    when = tl.full((M,), 0, tl.int32)
    sol = x
    high = 0.0
    gain = 0.0
    for t in range(Steps):
        score = (2.0 * x - 1.0) * h - 0.5 * d
        best, i = tl.max(
            tl.where(when <= t, score, -float("inf")), 0, return_indices=True
        )
        delta = tl.sum(tl.where(j == i, 1.0 - 2.0 * x, 0.0), 0)
        h += delta * tl.load(gram + i * M + j)
        x = tl.where(i == j, 1.0 - x, x)
        when = tl.where(i == j, t + 5, when)
        gain += best
        sol = tl.where(gain > high, x, sol)
        high = tl.maximum(high, gain)
    tl.store(X + row, sol)
    tl.store(Best + p, high)


@triton.jit
def partial(
    V,
    X,
    Out,
    N: tl.constexpr,
    K: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
):
    # Read a tile of factors once, across all short-listed solutions.
    p = tl.program_id(0)
    b = p // G
    i = (p % G) * T + tl.arange(0, T)
    j = tl.arange(0, H)
    v = tl.load(
        V + (b * N + i[:, None]) * K + j[None, :],
        (i[:, None] < N) & (j[None, :] < K),
        0.0,
    ).to(tl.float64)
    for r in tl.static_range(R):
        x = tl.load(X + (b * R + r) * N + i, i < N, 0.0).to(tl.float64)
        z = tl.sum(v * x[:, None], 0)
        tl.store(Out + ((b * R + r) * G + p % G) * K + j, z, j < K)
