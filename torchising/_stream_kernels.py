"""CUDA updates for prepared spin problems."""

import triton
import triton.language as tl


@triton.jit
def advance(X, P, F, H, count, n, spring):
    j = tl.program_id(0) * 256 + tl.arange(0, 256)
    mask = j < count
    x = tl.load(X + j, mask, 0.0).to(tl.float32)
    p = tl.load(P + j, mask, 0.0)
    p += (
        tl.load(F + j, mask, 0.0).to(tl.float32)
        + tl.load(H + j % n, mask, 0.0)
        - spring * x
    )
    x += p
    tl.store(P + j, tl.where(tl.abs(x) > 1.0, 0.0, p), mask)
    tl.store(X + j, tl.maximum(-1.0, tl.minimum(1.0, x)), mask)


@triton.jit
def relax(X, Z, A, H, n: tl.constexpr, width: tl.constexpr, limit: tl.constexpr):
    row = tl.program_id(0) * n
    i = tl.arange(0, width)
    mask = i < n
    s = tl.load(X + row + i, mask, 0.0).to(tl.float32)
    z = tl.load(Z + row + i, mask, 0.0).to(tl.float32) + tl.load(H + i, mask, 0.0)
    active = tl.full((), 1, tl.int1)
    moves = 0
    while active & (moves < limit):
        gain, j = tl.max(tl.where(mask, -s * z, -float("inf")), 0, return_indices=True)
        active = gain > 0.0
        if active:
            change = tl.sum(tl.where(i == j, -2.0 * s, 0.0), 0)
            z += change * tl.load(A + j * n + i, mask, 0.0).to(tl.float32)
            s = tl.where(i == j, -s, s)
            moves += 1
    tl.store(X + row + i, s, mask)
